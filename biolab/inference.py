"""Muestreo de replicas: dos modos EXCLUYENTES y una regla que no se negocia.

    Modo Cientifico      INFERENCE_BACKEND="cellgemma"
                         M replicas estocasticas reales, T=0.7, NF4 4-bit,
                         N genes del Source + contexto STRING.
                         -> snr_median EMPIRICO, admits_clean = True

    Modo Prueba          SYNTHETIC_SMOKE_TEST=1
                         surrogate determinista con perturbacion minima de
                         semilla, solo para comprobar que el parquet escribe y
                         lee.
                         -> admits_clean = False SIEMPRE

REGLA QUE NO SE NEGOCIA: el modo cientifico NO cae al surrogate si faltan los
pesos, la GPU o las dependencias. Falla ruidoso. Un respaldo silencioso meteria
ruido de nuestras propias formulas en el dataset con is_clean=True, que es
exactamente lo que no se quiere: entrenar sobre la salida de un modelo de juguete
etiquetada como medicion. Si el backend cientifico no puede arrancar, no hay
dataset, y eso es preferible a un dataset falso.

Los dos modos son excluyentes y se valida al construir el sampler, no al usarlo:
un error de configuracion tiene que aparecer al arrancar el servidor, no en la
fila 40.000 del parquet.
"""

from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from biolab.config import Settings, load_settings

SNRProvenance = Literal["empirical", "synthetic_smoke", "approximated"]


class InferenceUnavailable(RuntimeError):
    """El backend cientifico no puede arrancar. NUNCA se captura para caer al
    surrogate: se propaga."""


class InferenceConfigError(ValueError):
    """Configuracion de inferencia invalida (modos excluyentes, backend
    desconocido). Es un fallo del SERVIDOR (503), no de la peticion: por eso
    tiene clase propia y no viaja como ValueError generico."""


@dataclass(frozen=True)
class ReplicateSet:
    """M vectores de expresion delta para un mismo brazo experimental."""

    deltas: tuple[Mapping[str, float], ...]
    backend: str
    snr_provenance: SNRProvenance

    @property
    def n(self) -> int:
        return len(self.deltas)

    def mean(self) -> dict[str, float]:
        genes = list(self.deltas[0])
        return {g: float(np.mean([d[g] for d in self.deltas])) for g in genes}


# ------------------------------------------------------------------- interfaz
class ReplicateSampler(ABC):
    """Contrato minimo que el adapter consume."""

    backend: str
    snr_provenance: SNRProvenance
    #: si las replicas de este sampler pueden sostener is_clean=True
    admits_clean: bool

    @abstractmethod
    def sample_delta(
        self,
        cell_line: str,
        parts: Sequence[tuple[str, str, float]],
        *,
        n_samples: int,
        rng_seed: int,
    ) -> ReplicateSet:
        """M replicas del delta de expresion para la composicion `parts`.

        `parts` es la lista (action_type, target, dosage) ya traducida: una sola
        entrada = efecto simple, varias = combo. El sampler no sabe de epistasis;
        solo entrega replicas.
        """

    def describe(self) -> dict:
        return {
            "backend": self.backend,
            "snr_provenance": self.snr_provenance,
            "admits_clean": self.admits_clean,
        }


# ------------------------------------------------- modo prueba de tuberia
class SyntheticSmokeSampler(ReplicateSampler):
    """Surrogate determinista con perturbacion minima de semilla.

    Para que sirve: comprobar que el esquema Parquet escribe, particiona y
    relee sin errores, que las columnas tipadas aceptan nulos y que la tuberia
    completa corre de punta a punta en CI sin GPU.

    Para que NO sirve: nada numerico. `admits_clean` es False y no hay forma de
    ponerlo a True desde la configuracion. La desviacion entre replicas es la de
    una semilla movida un epsilon sobre una funcion determinista, o sea la
    curvatura local de nuestra propia formula; llamar a eso SNR seria medir el
    ruido de nuestras suposiciones y entrenar con ello.
    """

    backend = "surrogate-smoke"
    snr_provenance: SNRProvenance = "synthetic_smoke"
    admits_clean = False
    #: amplitud de la perturbacion de semilla, en unidades de dosis
    JITTER = 1e-3

    def __init__(self, delta_fn):
        #: delta_fn(cell_line, parts) -> Dict[gene, float], el motor determinista
        self._delta_fn = delta_fn

    def sample_delta(self, cell_line, parts, *, n_samples, rng_seed) -> ReplicateSet:
        if n_samples < 1:
            raise ValueError("n_samples debe ser >= 1")
        rng = np.random.default_rng(rng_seed)
        out: list[Mapping[str, float]] = []
        for _ in range(n_samples):
            jitter = rng.normal(0.0, self.JITTER, size=len(parts))
            nudged = [(a, t, max(0.0, d + float(j))) for (a, t, d), j in zip(parts, jitter, strict=True)]
            out.append(self._delta_fn(cell_line, nudged))
        return ReplicateSet(tuple(out), self.backend, self.snr_provenance)


# ---------------------------------------------------------- modo cientifico
def device_map_from_names(names: Sequence[str], cpu_patterns: Sequence[str]) -> dict[str, int | str]:
    """Mapa de dispositivos por MODULOS (accelerate no acepta claves de tensor:
    avisa "device_map keys do not match any submodules"). Cada tensor va a "cpu"
    si su nombre contiene un patron y a la GPU 0 si no; luego cada subarbol con un
    solo dispositivo se colapsa en la clave de su modulo. Un modulo con tensores
    propios (p. ej. layer_scalar) queda cubierto por la clave del padre.

    Falla si un patron no coincide con nada (un typo no debe cargar todo en GPU en
    silencio) o si un modulo con tensores propios tendria que partirse entre
    dispositivos (accelerate no puede expresarlo)."""
    hits = dict.fromkeys(cpu_patterns, 0)
    dev: dict[str, int | str] = {}
    for n in names:
        matched = [p for p in cpu_patterns if p in n]
        for p in matched:
            hits[p] += 1
        dev[n] = "cpu" if matched else 0
    missing = [p for p, k in hits.items() if k == 0]
    if missing:
        raise InferenceConfigError(f"CELLGEMMA_CPU_OFFLOAD: ningun modulo contiene {missing}")

    def collapse(prefix: str, tensors: list[str]) -> dict[str, int | str]:
        devices = {dev[n] for n in tensors}
        if len(devices) == 1:
            return {prefix: devices.pop()}
        children: dict[str, list[str]] = {}
        for n in tensors:
            rest = n[len(prefix) + 1 :] if prefix else n
            head, _, tail = rest.partition(".")
            if not tail:
                raise InferenceConfigError(
                    f"el modulo {prefix or '<raiz>'!r} tiene el tensor propio {n!r} y sus hijos van a "
                    "dispositivos distintos: accelerate no puede mapearlo; ajusta CELLGEMMA_CPU_OFFLOAD"
                )
            children.setdefault(f"{prefix}.{head}" if prefix else head, []).append(n)
        out: dict[str, int | str] = {}
        for child, sub in children.items():
            out.update(collapse(child, sub))
        return out

    return collapse("", list(names))


def _string_context_path(settings: Settings, genes: Sequence[str]) -> Path:
    key = hashlib.sha256("|".join(sorted(genes)).encode()).hexdigest()[:16]
    return settings.string_cache_dir / f"ppi_{key}.json"


def load_string_context(genes: Sequence[str], settings: Settings | None = None) -> dict:
    """Contexto PPI para el prompt del modelo, con cache en disco.

    Se cachea en disco y no en memoria porque en la nube el proceso es efimero y
    STRING limita la tasa: un reinicio no debe costar otra ronda de peticiones.
    Si no hay red se devuelve un contexto vacio y se marca: el modelo puede
    inferir sin PPI, solo peor, y eso queda en la procedencia.
    """
    st = settings or load_settings()
    cache = _string_context_path(st, genes)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    ctx: dict = {"edges": [], "source": "unavailable"}
    try:
        import httpx

        resp = httpx.get(
            st.string_api_url,
            params={"identifiers": "\r".join(genes), "species": 9606, "caller_identity": "BioLab_InSilico"},
            timeout=20.0,
        )
        resp.raise_for_status()
        ctx = {
            "edges": [
                {
                    "a": e.get("preferredName_A", ""),
                    "b": e.get("preferredName_B", ""),
                    "score": float(e.get("score", 0.0)),
                }
                for e in resp.json()
            ],
            "source": "string-db",
        }
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(ctx), encoding="utf-8")
    except Exception as exc:  # red caida, rate limit, DNS
        ctx["error"] = f"{type(exc).__name__}: {exc}"
    return ctx


class CellGemmaSampler(ReplicateSampler):
    """M replicas estocasticas reales con el checkpoint configurado.

    Carga perezosa: importar este modulo no debe traerse torch ni ocupar VRAM.
    Cuantizacion NF4 con doble cuantizacion y computo en bfloat16, que es la
    combinacion que cabe en 12 GB para un modelo de esta clase; el presupuesto
    real se comprueba al cargar y, si no entra, falla con el numero en el mensaje
    en vez de con un OOM opaco de CUDA.

    SIN VERIFICAR EN ESTA MAQUINA. No hay pesos locales ni GPU disponible en el
    entorno donde se escribio, asi que la ruta de carga e inferencia esta
    implementada pero no ejecutada. Los tests cubren la resolucion de modo, la
    construccion del prompt y que el fallo sea ruidoso; NO cubren una generacion
    real. El id por defecto (google/cellgemma-e4b) viene de la configuracion y no
    esta comprobado contra el Hub: si no existe o requiere aceptar licencia, la
    carga fallara con el error del Hub, que es la informacion util.
    """

    backend = "cellgemma"
    snr_provenance: SNRProvenance = "empirical"
    admits_clean = True

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self._model = None
        self._tokenizer = None
        self._genes: tuple[str, ...] | None = None

    # ------------------------------------------------------------- carga
    def _device_map(self, device: str, auto_cls):
        """Sin CELLGEMMA_CPU_OFFLOAD: TODO en la GPU 0 ({"": 0}); si no cabe, OOM
        ruidoso. No se usa "auto": accelerate reserva en GPU el tamano del modulo
        mas grande cuando hay CPU en el plan (aqui el embedding por capa, 5.65 GiB
        medidos) y con eso un modelo de 8.85 GiB "no cabe" en 10.78 GiB libres; y
        sin cuantizar, "auto" descargaria a CPU/disco en silencio.
        Con offload: mapa explicito, cada modulo hoja a la GPU 0 salvo los que
        contienen alguno de los patrones, que van a CPU. Nunca a disco."""
        if device != "cuda":
            return None
        if not self.settings.cpu_offload:
            return {"": 0}
        from accelerate import init_empty_weights
        from transformers import AutoConfig

        with init_empty_weights():
            empty = auto_cls.from_config(AutoConfig.from_pretrained(self.settings.model_id))
        names = [n for n, _ in empty.named_parameters()] + [n for n, _ in empty.named_buffers()]
        return device_map_from_names(names, self.settings.cpu_offload)

    def _resolve_device(self) -> str:
        if self.settings.device != "auto":
            return self.settings.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load(self):
        if self._model is not None:
            return
        # HF_HOME debe estar puesto ANTES de importar transformers: la libreria
        # lo lee al importar y luego ignora el cambio
        os.environ.setdefault("HF_HOME", str(self.settings.hf_home))
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise InferenceUnavailable(
                f"backend cellgemma pedido pero falta una dependencia: {exc}. "
                "Instala el extra: pip install -r requirements-gpu.txt. "
                "NO se cae al surrogate: eso contaminaria el dataset."
            ) from exc

        quant = None
        if self.settings.load_4bit:
            try:
                from transformers import BitsAndBytesConfig

                quant = BitsAndBytesConfig(
                    load_in_4bit=True,
                    # solo con offload pedido: los modulos en CPU quedan en fp32
                    llm_int8_enable_fp32_cpu_offload=bool(self.settings.cpu_offload),
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            except ImportError as exc:
                raise InferenceUnavailable(
                    f"CELLGEMMA_LOAD_4BIT=1 pero bitsandbytes no esta disponible: {exc}"
                ) from exc

        device = self._resolve_device()
        if device == "cuda":
            free, total = torch.cuda.mem_get_info()
            if free < 6 * 1024**3:
                raise InferenceUnavailable(
                    f"VRAM libre insuficiente: {free / 1024**3:.1f} GiB de "
                    f"{total / 1024**3:.1f} GiB. NF4 de este modelo necesita ~6 GiB "
                    "mas activaciones; cierra lo que ocupe la GPU o usa CELLGEMMA_DEVICE=cpu."
                )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.settings.model_id)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.settings.model_id,
                quantization_config=quant,
                dtype=torch.bfloat16,
                device_map=self._device_map(device, AutoModelForCausalLM),
            )
            self._model.eval()
        except Exception as exc:
            raise InferenceUnavailable(
                f"no se pudo cargar {self.settings.model_id!r}: {type(exc).__name__}: {exc}"
            ) from exc

    # ------------------------------------------------------------- prompt
    def gene_panel(self, cell_line: str, basal: Mapping[str, float]) -> tuple[str, ...]:
        """Los N genes del Source que se modelan.

        Se ordenan por expresion basal descendente y se corta a n_genes, de forma
        determinista: el panel tiene que ser el MISMO entre replicas y entre
        brazos, porque si cambia, los vectores no son restables y el residual
        deja de significar nada.
        """
        ordered = sorted(basal, key=lambda g: (-basal[g], g))
        return tuple(ordered[: self.settings.n_genes])

    def build_prompt(
        self,
        cell_line: str,
        parts: Sequence[tuple[str, str, float]],
        genes: Sequence[str],
        ppi_context: dict,
    ) -> str:
        """Prompt determinista. Mismo texto para todas las replicas: la variacion
        entre replicas debe venir SOLO del muestreo a T=0.7, no del prompt. Si el
        prompt cambiara entre replicas, la desviacion mediria dos cosas a la vez."""
        interventions = "; ".join(f"{t} ({a}, dose={d:.3f})" for a, t, d in parts)
        edges = ppi_context.get("edges", [])[:200]
        ppi = "; ".join(f"{e['a']}-{e['b']}:{e['score']:.2f}" for e in edges)
        return (
            f"cell_line: {cell_line}\n"
            f"interventions: {interventions}\n"
            f"ppi_context[{ppi_context.get('source', 'none')}]: {ppi}\n"
            f"task: predict log-fold change for each gene, in order, "
            f"as {len(genes)} comma-separated floats.\n"
            f"genes: {','.join(genes)}\n"
            f"deltas:"
        )

    # --------------------------------------------------------- muestreo
    def sample_delta(self, cell_line, parts, *, n_samples, rng_seed) -> ReplicateSet:
        if n_samples < 2:
            raise ValueError(
                "el modo cientifico necesita n_samples >= 2: con una sola replica "
                "no hay desviacion que medir y el SNR no es estimable"
            )
        self._load()
        import torch

        from game_backend.server import load_basal_profile  # perezoso: evita ciclo

        basal = load_basal_profile(cell_line)
        genes = self.gene_panel(cell_line, basal)
        ppi = load_string_context(genes, self.settings)
        prompt = self.build_prompt(cell_line, parts, genes, ppi)
        ids = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        deltas: list[Mapping[str, float]] = []
        for m in range(n_samples):
            # una semilla por replica, derivada de rng_seed: reproducible y
            # distinta en cada replica, que es lo que hace el muestreo util
            torch.manual_seed((rng_seed + m) % (2**63 - 1))
            with torch.no_grad():
                out = self._model.generate(
                    **ids,
                    do_sample=True,
                    temperature=self.settings.temperature,
                    max_new_tokens=8 * len(genes),
                )
            text = self._tokenizer.decode(out[0][ids["input_ids"].shape[-1] :], skip_special_tokens=True)
            deltas.append(self._parse(text, genes))
        return ReplicateSet(tuple(deltas), self.backend, self.snr_provenance)

    @staticmethod
    def _parse(text: str, genes: Sequence[str]) -> dict[str, float]:
        """Parseo estricto: una replica mal formada se descarta con error, no se
        rellena con ceros. Rellenar introduciria un sesgo hacia 'sin efecto' que
        bajaria la varianza y subiria el SNR de forma artificial."""
        vals: list[float] = []
        for tok in text.replace("\n", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                vals.append(float(tok))
            except ValueError:
                continue
            if len(vals) == len(genes):
                break
        if len(vals) != len(genes):
            raise InferenceUnavailable(
                f"replica mal formada: {len(vals)} valores para {len(genes)} genes. "
                "No se rellena con ceros: sesgaria la varianza a la baja."
            )
        return dict(zip(genes, vals, strict=True))


# ------------------------------------------------------------------ fabrica
def get_sampler(delta_fn, settings: Settings | None = None) -> ReplicateSampler:
    """Resuelve el modo desde la configuracion. Los dos modos son excluyentes y
    se comprueba AQUI, al arrancar, no al escribir la fila 40.000."""
    st = settings or load_settings()
    problems = st.validate()
    blocking = [p for p in problems if "excluyentes" in p or "no reconocido" in p]
    if blocking:
        raise InferenceConfigError("configuracion invalida: " + "; ".join(blocking))

    if st.synthetic_smoke_test:
        return SyntheticSmokeSampler(delta_fn)
    if st.backend == "cellgemma":
        return CellGemmaSampler(st)
    # surrogate sin smoke test: el camino historico, SNR aproximado por |z|
    sampler = SyntheticSmokeSampler(delta_fn)
    sampler.backend = "surrogate"  # type: ignore[misc]
    sampler.snr_provenance = "approximated"  # type: ignore[misc]
    sampler.admits_clean = False  # type: ignore[misc]
    return sampler


def replicate_snr(residuals: np.ndarray) -> np.ndarray:
    """SNR empirico por gen a partir de M replicas del residual.

        residuals: matriz [M, G]
        snr_g = |mean_m r| / sd_m r

    sd con ddof=1 (estimador no sesgado): con M pequeno, usar ddof=0 infla el SNR
    justo donde menos margen hay. Si la desviacion es ~0 el SNR se acota en vez de
    irse a infinito, que es lo que pasa en el modo smoke con la perturbacion de
    semilla minima.
    """
    r = np.atleast_2d(np.asarray(residuals, dtype=float))
    if r.shape[0] < 2:
        return np.zeros(r.shape[1])
    mean = np.mean(r, axis=0)
    sd = np.std(r, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.abs(mean) / sd
    return np.clip(np.nan_to_num(snr, nan=0.0, posinf=100.0), 0.0, 100.0)
