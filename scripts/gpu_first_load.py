"""Primera carga real de CellGemma en la GPU local y una inferencia minima.

Que hace, en orden, y donde se para:

  1. Entorno: versiones de Python, torch (+CUDA, arquitecturas compiladas),
     transformers, bitsandbytes, accelerate, huggingface_hub; GPU, capability y
     VRAM libre; HF_HOME y CELLGEMMA_MODEL_ID efectivos.
  2. Hub: que el id existe y que tu sesion tiene acceso (repo gated -> 401).
     Lee config.json del repo: model_type y la version de transformers con que
     se guardo, y comprueba que tu transformers reconoce la arquitectura.
  3. Carga con la ruta real del proyecto (CellGemmaSampler, NF4 si
     CELLGEMMA_LOAD_4BIT=1). VRAM usada y tiempo.
  4. Inferencia minima con la ruta real del juego (resolve_turn_v2 + build_row):
     M replicas (>= 5) a la temperatura configurada (0.7 por defecto) sobre un
     linaje de shared_data/basal_profiles.json. Reporta snr_median y lo que diria
     la puerta de admision.

NUNCA cae al surrogate: fuerza INFERENCE_BACKEND=cellgemma, rechaza
SYNTHETIC_SMOKE_TEST=1 y comprueba que el sampler resuelto es cellgemma. Ante un
fallo imprime el error exacto y una causa probable, y sale con codigo != 0:

  2 entorno (falta torch, sin CUDA, torch sin sm_120)
  3 Hub (id inexistente, gated/401, transformers no reconoce la arquitectura)
  4 carga (OOM, VRAM insuficiente, bitsandbytes)
  5 inferencia (replica mal formada: casi siempre formato de prompt, ver R0)

En Windows torch avisa "triton not found; flop counting will not work": es
inocuo (triton no tiene rueda oficial para Windows y el proyecto no lo usa).

No escribe en el Parquet. El informe JSON va a data/reports/ (ignorado por Git).
Sin rutas absolutas: HF_HOME y el resto salen del entorno (biolab/config.py).

Uso (desde la raiz del repo):
    uv run python scripts/gpu_first_load.py --dry-run     # pasos 1-2, sin cargar
    uv run python scripts/gpu_first_load.py               # todo
    uv run python scripts/gpu_first_load.py --cell-line K562 --samples 6
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# transformers acepta `dtype=` en from_pretrained desde 4.56.0 (antes era
# `torch_dtype`). Con una version anterior el kwarg no hace lo esperado y las capas
# no cuantizadas pueden quedar en fp32. Fuente: notas de la version v4.56.0
# ("Use `dtype` instead of `torch_dtype` everywhere!", huggingface/transformers#39782).
TRANSFORMERS_MIN_DTYPE_KWARG = "4.56.0"
EXIT_ENV, EXIT_HUB, EXIT_LOAD, EXIT_INFER = 2, 3, 4, 5

# Patrones -> causa probable. Se buscan en "Tipo: mensaje" del error.
DIAGNOSES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("No module named 'torch'", "torch no ve CUDA"),
        "falta torch con CUDA: uv pip install torch --index-url https://download.pytorch.org/whl/cu128 "
        "y despues uv pip install -r requirements-gpu.txt (ver su cabecera)",
    ),
    (
        ("GatedRepoError", "401", "gated", "Access to model", "restricted"),
        "repo con acceso restringido: acepta la licencia en la pagina del modelo en el Hub y "
        "comprueba la sesion con `uv run hf auth whoami`",
    ),
    (
        ("RepositoryNotFoundError", "404", "is not a local folder and is not a valid model identifier"),
        "el id no existe en el Hub (o es privado y tu cuenta no tiene acceso): revisa CELLGEMMA_MODEL_ID",
    ),
    (
        ("does not recognize this architecture", "model type", "KeyError: '"),
        "transformers no conoce esta arquitectura: actualiza transformers a la version que indica "
        "config.json (transformers_version) o superior",
    ),
    (
        ("OutOfMemoryError", "out of memory", "CUDA out of memory"),
        "sin memoria de GPU: cierra procesos que usen la GPU, confirma CELLGEMMA_LOAD_4BIT=1, "
        "o reduce CELLGEMMA_N_GENES",
    ),
    (("VRAM libre insuficiente",), "VRAM libre por debajo del minimo del cargador (6 GiB)"),
    (
        ("no kernel image is available",),
        "torch compilado sin sm_120: reinstala torch desde el indice cu128/cu130 (ver requirements-gpu.txt)",
    ),
    (
        ("bitsandbytes",),
        "bitsandbytes ausente o sin la biblioteca CUDA de tu version: uv pip install -r requirements-gpu.txt",
    ),
    (
        ("replica mal formada",),
        "el modelo no devolvio N floats: el formato de prompt de build_prompt no es el de la model card "
        "(riesgo R0). No se ajusta el parseo: hay que adaptar el prompt en un PR",
    ),
)


def diagnose(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    cause = exc.__cause__
    if cause is not None:
        text += f" | causa: {type(cause).__name__}: {cause}"
    for needles, why in DIAGNOSES:
        if any(n in text for n in needles):
            return why
    return "sin diagnostico automatico: lee el error completo arriba"


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _older(a: str | None, b: str) -> bool | None:
    if a is None:
        return None
    from packaging.version import Version

    return Version(a) < Version(b)


class Report:
    def __init__(self) -> None:
        self.data: dict = {"steps": {}}

    def step(self, name: str, **kw) -> None:
        self.data["steps"].setdefault(name, {}).update(kw)
        for k, v in kw.items():
            print(f"  {k:<28} {v}")

    def fail(self, name: str, exc: BaseException, code: int) -> int:
        why = diagnose(exc)
        print("\n" + "".join(traceback.format_exception(exc)).rstrip())
        print(f"\nFALLO en '{name}': {type(exc).__name__}: {exc}")
        print(f"Causa probable: {why}")
        self.step(name, error=f"{type(exc).__name__}: {exc}", diagnosis=why, exit_code=code)
        return code

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\nInforme: {path}")


# ---------------------------------------------------------------- paso 1
def check_env(rep: Report) -> int:
    print("[1] Entorno")
    from biolab.config import load_settings

    st = load_settings()
    rep.step(
        "env",
        python=platform.python_version(),
        platform=platform.platform(),
        transformers=_ver("transformers"),
        bitsandbytes=_ver("bitsandbytes"),
        accelerate=_ver("accelerate"),
        huggingface_hub=_ver("huggingface-hub"),
        safetensors=_ver("safetensors"),
        hf_home=str(st.hf_home),
        hf_home_from_env=bool(os.environ.get("HF_HOME")),
        model_id=st.model_id,
        load_4bit=st.load_4bit,
        temperature=st.temperature,
        n_genes_cap=st.n_genes,
    )
    try:
        import torch
    except ImportError as exc:
        return rep.fail("env", exc, EXIT_ENV)
    rep.step("env", torch=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
    if not torch.cuda.is_available():
        return rep.fail(
            "env", RuntimeError("torch no ve CUDA (rueda CPU de PyPI o driver): ver requirements-gpu.txt"), EXIT_ENV
        )
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    free, total = torch.cuda.mem_get_info()
    rep.step(
        "env",
        gpu=torch.cuda.get_device_name(0),
        capability=f"{cap[0]}.{cap[1]}",
        torch_arch_list=" ".join(torch.cuda.get_arch_list()),
        vram_free_gib=round(free / 1024**3, 2),
        vram_total_gib=round(total / 1024**3, 2),
    )
    if arch not in torch.cuda.get_arch_list():
        return rep.fail("env", RuntimeError(f"no kernel image is available: torch no incluye {arch}"), EXIT_ENV)
    old = _older(_ver("transformers"), TRANSFORMERS_MIN_DTYPE_KWARG)
    if old:
        print(
            f"  AVISO: transformers < {TRANSFORMERS_MIN_DTYPE_KWARG}: biolab/inference.py pasa `dtype=` a "
            "from_pretrained, que esta version no interpreta igual. Actualiza antes de cargar."
        )
        rep.step("env", transformers_dtype_kwarg_ok=False)
        return rep.fail(
            "env",
            RuntimeError(f"transformers {_ver('transformers')} < {TRANSFORMERS_MIN_DTYPE_KWARG}"),
            EXIT_ENV,
        )
    rep.step("env", transformers_dtype_kwarg_ok=old is False)
    return 0


# ---------------------------------------------------------------- paso 2
def check_hub(rep: Report) -> int:
    print("\n[2] Hub")
    from biolab.config import load_settings

    model_id = load_settings().model_id
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        try:
            rep.step("hub", whoami=api.whoami().get("name"))
        except Exception as exc:  # sin sesion no siempre es fatal (repo publico)
            rep.step("hub", whoami=f"sin sesion ({type(exc).__name__})")
        info = api.model_info(model_id)
        rep.step("hub", model_exists=True, gated=getattr(info, "gated", None), sha=getattr(info, "sha", None))
        cfg_path = hf_hub_download(model_id, "config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        saved_with = cfg.get("transformers_version")
        rep.step(
            "hub",
            model_type=cfg.get("model_type"),
            architectures=cfg.get("architectures"),
            saved_with_transformers=saved_with,
        )
        if saved_with and _older(_ver("transformers"), saved_with):
            print(
                f"  AVISO: el checkpoint se guardo con transformers {saved_with} y tienes {_ver('transformers')}. "
                "Si la carga falla por arquitectura desconocida, actualiza a esa version o superior."
            )
        from transformers import AutoConfig

        AutoConfig.from_pretrained(model_id)
        rep.step("hub", architecture_supported=True)
    except Exception as exc:
        return rep.fail("hub", exc, EXIT_HUB)
    return 0


# ---------------------------------------------------------------- paso 3
def load_model(rep: Report):
    print("\n[3] Carga")
    import torch

    from game_backend.adapter_v2 import build_sampler

    sampler = build_sampler()
    if sampler.backend != "cellgemma" or not sampler.admits_clean:
        raise RuntimeError(f"el sampler resuelto es {sampler.backend!r}: se esperaba cellgemma (sin surrogate)")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sampler._load()
    model = sampler._model
    rep.step(
        "load",
        seconds=round(time.perf_counter() - t0, 1),
        vram_allocated_gib=round(torch.cuda.memory_allocated() / 1024**3, 2),
        vram_peak_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        model_dtype=str(getattr(model, "dtype", None)),
        quantized_4bit=bool(getattr(model, "is_loaded_in_4bit", False)),
        device=str(getattr(model, "device", None)),
    )
    return sampler


# ---------------------------------------------------------------- paso 4
def run_inference(rep: Report, sampler, cell_line: str, cell_type: str, samples: int, seed: int) -> None:
    print(f"\n[4] Inferencia: {cell_line}, M={samples}, T={sampler.settings.temperature}")
    from biolab.contracts import CellContext, Perturbation, PerturbMode, PlayerAction
    from biolab.dataset import build_row
    from game_backend.adapter_v2 import resolve_turn_v2

    action = PlayerAction(
        session_id=uuid4(),
        player_id="gpu-first-load",
        turn=1,
        rng_seed=seed,
        client_version="gpu_first_load",
        context=CellContext(cell_type=cell_type, baseline_id=cell_line),
        perturbations=[
            Perturbation(gene_symbol="TP53", mode=PerturbMode.SILENCE_FULL),
            Perturbation(gene_symbol="MYC", mode=PerturbMode.AMPLIFY, intensity=0.8),
        ],
        horizon_steps=8,
        n_samples=samples,
    )
    t0 = time.perf_counter()
    state, enc = resolve_turn_v2(action, sampler=sampler)
    secs = time.perf_counter() - t0
    row = build_row(action, state, enc, outcome_label="solved", reward=0.0, verified=False)
    rep.step(
        "inference",
        seconds=round(secs, 1),
        generations=3 * samples,  # 2 brazos + combo, M replicas cada uno
        n_residual_genes=len(state.residual_degs),
        inference_backend=row["inference_backend"],
        snr_provenance=row["snr_provenance"],
        n_replicates=row["n_replicates"],
        snr_median=row["snr_median"],
        snr_median_ge_2=row["snr_median"] >= 2.0,
        n_significant_genes=row["n_significant_genes"],
        epistasis_index=row["epistasis_index"],
        gate_verdict=row["reject_reason"] or "ok",
        gate_note="verified=False en esta prueba: 'no_replicado' es esperable y no es un fallo",
    )


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="solo pasos 1-2: no carga el modelo")
    ap.add_argument("--cell-line", default="HEK293T", help="linaje de shared_data/basal_profiles.json")
    ap.add_argument(
        "--cell-type",
        default="CL:0000000",
        help="termino Cell Ontology de la fila (metadato; no entra en el prompt). Def. CL:0000000 = 'cell'",
    )
    ap.add_argument("--samples", type=int, default=5, help="replicas M (>= 5, regla de la puerta)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "gpu_first_load.json")
    args = ap.parse_args(argv)

    from biolab.dataset import MIN_SAMPLES_CLEAN

    if args.samples < MIN_SAMPLES_CLEAN:
        ap.error(f"--samples debe ser >= {MIN_SAMPLES_CLEAN}")
    if os.environ.get("SYNTHETIC_SMOKE_TEST", "").strip().lower() in {"1", "true", "yes", "on"}:
        ap.error("SYNTHETIC_SMOKE_TEST esta activo: esta prueba es solo para el modo cientifico. Quitala.")
    os.environ["INFERENCE_BACKEND"] = "cellgemma"

    basal = json.loads((REPO_ROOT / "shared_data" / "basal_profiles.json").read_text(encoding="utf-8"))
    if args.cell_line not in basal:
        ap.error(f"--cell-line debe ser uno de {sorted(basal)}")

    rep = Report()
    rep.data["args"] = {k: str(v) for k, v in vars(args).items()}
    try:
        code = check_env(rep) or check_hub(rep)
        if code or args.dry_run:
            return code
        try:
            sampler = load_model(rep)
        except Exception as exc:
            return rep.fail("load", exc, EXIT_LOAD)
        try:
            run_inference(rep, sampler, args.cell_line, args.cell_type, args.samples, args.seed)
        except Exception as exc:
            return rep.fail("inference", exc, EXIT_INFER)
        print("\nOK: carga e inferencia minima completas.")
        return 0
    finally:
        rep.save(args.out)


if __name__ == "__main__":
    sys.exit(main())
