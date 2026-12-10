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
    # primero los mas especificos: los mensajes largos traen URLs y numeros
    (
        ("dispatched on the CPU or the disk", "RAM insuficiente para CELLGEMMA_CPU_OFFLOAD"),
        "el modelo cuantizado no cabe entero en VRAM (lo que bnb no cuantiza, p. ej. embeddings, queda en bf16). "
        "Mira el plan de memoria [2b] y pide offload a CPU del grupo grande no cuantizado con "
        "CELLGEMMA_CPU_OFFLOAD=<subcadena del modulo>. Cuesta latencia; nunca se descarga a disco",
    ),
    (("CELLGEMMA_CPU_OFFLOAD",), "patron de CELLGEMMA_CPU_OFFLOAD que no coincide con ningun modulo: ver [2b]"),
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
        cpu_offload=list(st.cpu_offload) or "ninguno",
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
            # transformers 5 guarda "dtype"; las versiones 4.x, "torch_dtype"
            config_dtype=cfg.get("dtype", cfg.get("torch_dtype")),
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


# --------------------------------------------------------------- paso 2b
def _group(name: str) -> str:
    """model.layers.12.mlp.up_proj.weight -> model.layers.N.mlp.up_proj"""
    import re

    return re.sub(r"\.\d+(?=\.|$)", ".N", name.rsplit(".", 1)[0])


def _is_4bit(name: str, ndim: int) -> bool:
    """Aproximacion de lo que bitsandbytes convierte: los pesos de nn.Linear (2D).
    Embeddings, normas y lm_head se quedan en su dtype."""
    low = name.lower()
    return ndim == 2 and name.endswith(".weight") and not any(k in low for k in ("embed", "norm", "lm_head"))


def _local_shards(model_id: str) -> list[Path]:
    """Los shards que referencia el index, resueltos uno a uno en la cache local.
    snapshot_download(local_files_only=True) exige el snapshot COMPLETO del repo
    (README, etc.) y falla con IncompleteSnapshotError aunque los pesos esten."""
    from huggingface_hub import hf_hub_download

    try:
        index = Path(hf_hub_download(model_id, "model.safetensors.index.json", local_files_only=True))
    except Exception:
        return [Path(hf_hub_download(model_id, "model.safetensors", local_files_only=True))]
    names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    return [Path(hf_hub_download(model_id, n, local_files_only=True)) for n in names]


def memory_plan(rep: Report) -> None:
    """Tamano por grupo de modulos leido de las CABECERAS de los safetensors ya
    descargados (no carga pesos). Bytes en GPU: 0.5/param en lo que bnb cuantiza,
    2/param (bf16) en el resto. Es una cota inferior: no cuenta el overhead de bnb
    (absmax) ni activaciones ni KV cache. Sirve para elegir CELLGEMMA_CPU_OFFLOAD."""
    print("\n[2b] Plan de memoria (cabeceras safetensors, sin cargar pesos)")
    from biolab.config import load_settings

    st = load_settings()
    try:
        from safetensors import safe_open

        shards = _local_shards(st.model_id)
    except Exception as exc:
        rep.step(
            "plan",
            skipped=f"pesos no encontrados en la cache local ({type(exc).__name__}: {exc}); se mide tras la descarga",
        )
        return
    rep.step("plan", shards=len(shards))
    groups: dict[str, dict] = {}
    for fn in shards:
        with safe_open(str(fn), framework="pt") as f:
            for k in f.keys():
                shape = f.get_slice(k).get_shape()
                n = 1
                for d in shape:
                    n *= d
                q = _is_4bit(k, len(shape))
                g = groups.setdefault(_group(k), {"params": 0, "gpu_bytes": 0, "quantized": q})
                g["params"] += n
                g["gpu_bytes"] += n * (0.5 if q else 2)
    gib = 1024**3
    total = sum(g["gpu_bytes"] for g in groups.values())
    top = sorted(groups.items(), key=lambda kv: -kv[1]["gpu_bytes"])[:8]
    rep.step(
        "plan",
        params_total_b=round(sum(g["params"] for g in groups.values()) / 1e9, 3),
        est_gpu_gib_no_offload=round(total / gib, 2),
        top_groups=[
            f"{name}: {g['params'] / 1e9:.3f} B params, {g['gpu_bytes'] / gib:.2f} GiB en GPU"
            f"{' (4-bit)' if g['quantized'] else ' (bf16, sin cuantizar)'}"
            for name, g in top
        ],
    )
    vram_free = rep.data["steps"].get("env", {}).get("vram_free_gib")
    if vram_free is not None:
        rep.step("plan", headroom_gib_no_offload=round(vram_free - total / gib, 2))
    try:
        import psutil  # dependencia de accelerate

        rep.step("plan", ram_available_gib=round(psutil.virtual_memory().available / gib, 2))
    except ImportError:
        pass
    if st.cpu_offload:
        off = sum(g["gpu_bytes"] for name, g in groups.items() if any(p in name for p in st.cpu_offload))
        ram = sum(g["params"] * 4 for name, g in groups.items() if any(p in name for p in st.cpu_offload))
        rep.step(
            "plan",
            cpu_offload=list(st.cpu_offload),
            est_gpu_gib_with_offload=round((total - off) / gib, 2),
            # llm_int8_enable_fp32_cpu_offload: lo descargado vive en RAM en fp32
            est_cpu_ram_gib_fp32=round(ram / gib, 2),
        )


# ---------------------------------------------------------------- paso 3
def load_model(rep: Report):
    print("\n[3] Carga")
    import torch

    from game_backend.adapter_v2 import build_sampler

    plan = rep.data["steps"].get("plan", {})
    need, have = plan.get("est_cpu_ram_gib_fp32"), plan.get("ram_available_gib")
    if need is not None and have is not None and need > have:
        raise RuntimeError(
            f"RAM insuficiente para CELLGEMMA_CPU_OFFLOAD: hacen falta ~{need} GiB (fp32) y hay {have} GiB libres"
        )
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
        model_class=type(model).__name__,
        has_chat_template=bool(getattr(sampler._tokenizer, "chat_template", None)),
    )
    return sampler


def make_action(cell_line: str, cell_type: str, samples: int, seed: int):
    """La misma jugada para la sonda y para la inferencia: TP53 KO + MYC amplificado."""
    from biolab.contracts import CellContext, Perturbation, PerturbMode, PlayerAction

    return PlayerAction(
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


def probe_format(rep: Report, sampler, action) -> None:
    """Una generacion cruda con el prompt del proyecto, para ver QUE devuelve el
    modelo antes de que el parseo estricto lo rechace (R0). Solo diagnostico: no
    entra en ninguna fila. Muestra tambien como quedaria el prompt dentro del chat
    template del tokenizer, para contrastarlo con la model card."""
    print("\n[3b] Sonda de formato (R0)")
    import torch

    from biolab.inference import load_string_context
    from game_backend.adapter_v2 import _legacy_parts
    from game_backend.server import load_basal_profile

    cell_line = action.context.baseline_id
    parts, _ = _legacy_parts(action)
    genes = sampler.gene_panel(cell_line, load_basal_profile(cell_line))
    prompt = sampler.build_prompt(cell_line, parts, genes, load_string_context(genes, sampler.settings))
    rep.step("probe", prompt_head=prompt[:300])
    tok = sampler._tokenizer
    if getattr(tok, "chat_template", None):
        templated = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        rep.step("probe", chat_template_head=templated[:300])
    ids = tok(prompt, return_tensors="pt").to(sampler._model.device)
    torch.manual_seed(0)
    with torch.no_grad():
        out = sampler._model.generate(
            **ids, do_sample=True, temperature=sampler.settings.temperature, max_new_tokens=8 * len(genes)
        )
    text = tok.decode(out[0][ids["input_ids"].shape[-1] :], skip_special_tokens=True)
    try:
        sampler._parse(text, genes)
        parse_ok = True
    except Exception as exc:
        parse_ok = f"{type(exc).__name__}: {exc}"
    rep.step("probe", panel_genes=len(genes), raw_output_head=text[:400], parse_ok=parse_ok)


# ---------------------------------------------------------------- paso 4
def run_inference(rep: Report, sampler, action) -> None:
    samples = action.n_samples
    print(f"\n[4] Inferencia: {action.context.baseline_id}, M={samples}, T={sampler.settings.temperature}")
    from biolab.dataset import build_row
    from game_backend.adapter_v2 import resolve_turn_v2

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
        if code:
            return code
        memory_plan(rep)
        if args.dry_run:
            return 0
        try:
            sampler = load_model(rep)
        except Exception as exc:
            return rep.fail("load", exc, EXIT_LOAD)
        try:
            action = make_action(args.cell_line, args.cell_type, args.samples, args.seed)
            probe_format(rep, sampler, action)
            run_inference(rep, sampler, action)
        except Exception as exc:
            return rep.fail("inference", exc, EXIT_INFER)
        print("\nOK: carga e inferencia minima completas.")
        return 0
    finally:
        rep.save(args.out)


if __name__ == "__main__":
    sys.exit(main())
