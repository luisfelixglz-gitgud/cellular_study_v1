"""Calibracion NF4 frente a bf16 por el contrato oficial de CellGemma.

Decidido por el propietario el 2026-12-10: hacer AMBAS pruebas de precision. La
guia oficial dice que la cuantizacion de 4 bits "no esta evaluada formalmente" y
que bf16 pide ~18 GB de VRAM, mas de lo que tiene una RTX 5070 (11.9 GiB): la
unica forma de medir bf16 aqui es descargar a CPU el embedding por capa.

Diseno completo en RISK_ASSESSMENT_AND_MITIGATION.md, seccion 4. Resumen:

- Knockdowns CRISPR simples en K562 (decoder `k562`), los unicos con decoder
  validado; el gen tiene que estar en kg_sentences.json.
- M replicas por precision y perturbacion, con las MISMAS semillas en las dos.
- Nivel 1, salida nativa: concordancia de signo, Jaccard del top-K y Spearman del
  rango con signo. No depende del decoder.
- Nivel 2, LFC por gen: Spearman y concordancia de signo.
- El criterio es RELATIVO: la discrepancia NF4-bf16 (inter) se compara con la
  discrepancia bf16-bf16 entre replicas (intra), que es el ruido propio de T=0.7.
  Un umbral absoluto tipo rho >= 0.9 se reporta, pero no decide: no tiene fuente.
- Linea base `mean_delta_global`: se mide cuanto se separa cada precision de ella.
  Decir si el modelo ACIERTA mas que la linea base necesita el LFC observado en
  Perturb-seq, que el repositorio no tiene: queda como dependencia abierta.

No escribe en el Parquet: esto es calibracion, no datos de juego. El informe JSON
va a data/reports/ (ignorado por Git).

Uso (desde la raiz del repo, con la pila GPU instalada):
    uv run python scripts/calibrate_precision.py --dry-run          # plan y coste
    uv run python scripts/calibrate_precision.py --genes MYC,TP53 --replicates 5
    uv run python scripts/calibrate_precision.py --only nf4         # una sola precision
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from biolab import degeneration as dg  # noqa: E402
from biolab.degeneration import usable_prefix  # noqa: E402

TOP_K_JACCARD = 100
EXIT_ENV, EXIT_LOAD, EXIT_GEN = 2, 4, 5


# ------------------------------------------------------------------ metricas
def sign_agreement(a: dict[str, int], b: dict[str, int]) -> tuple[float | None, int]:
    """Fraccion de genes con el mismo signo entre los MENCIONADOS por ambas
    salidas. None si no se solapan: no se inventa 0.0 ni 1.0."""
    shared = set(a) & set(b)
    if not shared:
        return None, 0
    return sum(a[g] == b[g] for g in shared) / len(shared), len(shared)


def jaccard(a: list[str], b: list[str], k: int = TOP_K_JACCARD) -> float | None:
    sa, sb = set(a[:k]), set(b[:k])
    if not sa and not sb:
        return None
    return len(sa & sb) / len(sa | sb)


def signed_rank_spearman(a: dict[str, float], b: dict[str, float]) -> tuple[float | None, float | None, int]:
    """Spearman del rango con signo sobre los genes compartidos. (rho, p, n)."""
    from scipy import stats

    shared = sorted(set(a) & set(b))
    if len(shared) < 3:
        return None, None, len(shared)
    x = np.array([a[g] for g in shared], dtype=float)
    y = np.array([b[g] for g in shared], dtype=float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None, len(shared)  # constante: rho no definido
    res = stats.spearmanr(x, y)
    rho = float(res.statistic) if np.isfinite(res.statistic) else None
    p = float(res.pvalue) if np.isfinite(res.pvalue) else None
    return rho, p, len(shared)


def vector_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    from scipy import stats

    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None, None
    res = stats.spearmanr(x[ok], y[ok])
    return (
        float(res.statistic) if np.isfinite(res.statistic) else None,
        float(res.pvalue) if np.isfinite(res.pvalue) else None,
    )


def as_signed(up: list[str], down: list[str]) -> tuple[dict[str, int], dict[str, float]]:
    """(signo por gen, rango con signo por gen). El rango 0 es el residual mayor,
    asi que se invierte: peso = signo * (n - rango)."""
    signs = {g: 1 for g in up} | {g: -1 for g in down}
    weights: dict[str, float] = {}
    for sign, genes in ((1.0, up), (-1.0, down)):
        n = len(genes)
        for rank, g in enumerate(genes):
            weights[g] = sign * float(n - rank)
    return signs, weights


# ------------------------------------------------------------------ generacion
def load_for_precision(precision: str, offload: str):
    """Carga el modelo en la precision pedida. Variables de entorno, no argumentos
    sueltos: asi el sampler y el script ven la misma configuracion."""
    import os

    os.environ["INFERENCE_BACKEND"] = "cellgemma"
    os.environ["CELLGEMMA_LOAD_4BIT"] = "1" if precision == "nf4" else "0"
    # bf16 no cabe entero en 11.9 GiB: el embedding por capa va a CPU.
    os.environ["CELLGEMMA_CPU_OFFLOAD"] = offload if precision == "bf16" else ""
    from biolab.config import load_settings
    from biolab.inference import CellGemmaSampler

    smp = CellGemmaSampler(load_settings())
    smp._load()
    return smp


def parse_stats(text: str, gene_to_idx) -> dict:
    """Que trae de verdad una replica: cuantos genes, cuantos del vocabulario del
    dataset y cuantos repetidos. Un bucle degenerado se ve aqui, no en el tiempo."""
    from biolab import cellgemma as cg

    tokens = text.split()
    signed = [t for t in tokens if t[:1] in "+-"]
    up, down = cg.parse_output_sentence(text, gene_to_idx)
    named = [t[1:].upper() for t in signed]
    tracker = cg.track_repeats(text)
    # Criterio compartido con el analizador (biolab/degeneration.py): aqui se
    # mide por replica para poder contar PREFIJOS aprovechables en vez de
    # replicas con EOS, que no es criterio de calidad.
    up_prefix = usable_prefix(text)
    # misma funcion que usa el decoder: no se reimplementa la regla aqui
    _up, _down, dedup = cg.dedupe_keep_first(up, down)
    return {
        "usable": up_prefix.usable,
        "n_genes_prefix": up_prefix.n_genes,
        "degeneration_start": up_prefix.degeneration_start,
        "degenerate_throughout": up_prefix.degenerate_throughout,
        "n_duplicates_in_dataset": dedup["n_dropped_duplicates"],
        "duplicate_positions": dedup["dropped_positions"],
        "duplicates": dedup["dropped"],
        "n_both_signs": dedup["n_both_signs"],
        "first_repeat": tracker.repeated,
        # posicion del primer gen repetido: donde termina la lista sin repetir
        "first_repeat_at": tracker.repeat_positions[0] if tracker.repeat_positions else None,
        "n_repeat_positions": len(tracker.repeat_positions),
        # cerca de 1 es bucle degenerado; cerca de 0, deslices aislados
        "tail_repeat_fraction": tracker.tail_repeat_fraction(),
        "words": len(tokens),
        "signed_words": len(signed),
        "unsigned_words": len(tokens) - len(signed),
        "n_up_in_dataset": len(up),
        "n_down_in_dataset": len(down),
        "n_out_of_dataset": len(named) - len(up) - len(down),
        "n_distinct_named": len(set(named)),
        "n_repeated_mentions": len(named) - len(set(named)),
        "both_signs_same_gene": len(set(up) & set(down)),
    }


def count_usable(rows: dict, precisions: Sequence[str]) -> dict[str, int]:
    """Replicas con PREFIJO APROVECHABLE por precision, no replicas con EOS.

    EOS no es criterio de calidad (medido: una replica cerro con EOS y traia 93
    genes repetidos de 1344, y una truncada en el tope puede traer un prefijo
    limpio largo). Contar EOS dejo MYC/nf4 en 4 y TP53/bf16 en 3 el 2026-12-12,
    por debajo de MIN_SAMPLES_CLEAN, con prefijos que si servian. El criterio es
    el compartido de `biolab/degeneration.py`.

    `stats` falta si la replica no se llego a parsear: entonces no cuenta, porque
    no se sabe si sirve y suponer que si seria admitir una fila a ciegas.
    """
    return {
        p: sum(1 for (pp, _s), r in rows.items() if pp == p and (r.get("stats") or {}).get("usable"))
        for p in precisions
    }


def unusable_detail(rows: dict) -> dict[str, dict]:
    """Por que cada replica descartada no sirve: hay que poder distinguir el tope
    de tokens de la degeneracion, que son dos problemas distintos."""
    return {
        f"{p}/{s}": {
            "truncated": r["truncated"],
            "stopped_by_density": r.get("stopped_by_density"),
            "degenerate_throughout": (r.get("stats") or {}).get("degenerate_throughout"),
            "n_genes_prefix": (r.get("stats") or {}).get("n_genes_prefix"),
        }
        for (p, s), r in rows.items()
        if not (r.get("stats") or {}).get("usable")
    }


def batches(seeds: Sequence[int], batch: int) -> list[list[int]]:
    """Semillas repartidas en grupos de `batch`, en orden."""
    if batch < 1:
        raise ValueError("batch debe ser >= 1")
    return [list(seeds[i : i + batch]) for i in range(0, len(seeds), batch)]


def cut_at_stop(tokens: Sequence[int], stops: set[int]) -> tuple[list[int], bool]:
    """Corta en el primer token de parada, incluyendolo. Devuelve (tokens, acabo
    en EOS). Sin parada, la generacion la corto `max_new_tokens`: truncada."""
    for i, t in enumerate(tokens):
        if int(t) in stops:
            return [int(x) for x in tokens[: i + 1]], True
    return [int(x) for x in tokens], False


def stop_reason(
    stopped_at_eos: bool, by_density: bool, n_new: int, max_new_tokens: int, by_gene_cap: bool = False
) -> str:
    """Por que acabo: "eos", "gene_cap", "density", "max_tokens" u "other".

    Hace falta distinguirlos porque solo una de las paradas es un problema. El
    EOS cierra la lista; el cortador de densidad corta justo la cola que se iba a
    descartar; el tope de tokens SI mutila una lista legitima. "other" es
    cualquier otro criterio de parada activo (el de gen repetido, que es de
    diagnostico).
    """
    if stopped_at_eos:
        return "eos"
    if by_gene_cap:
        return "gene_cap"
    if by_density:
        return "density"
    if n_new >= max_new_tokens:
        return "max_tokens"
    return "other"


def generate(
    smp,
    prompt: str,
    seeds: Sequence[int],
    max_new_tokens: int,
    batch: int,
    stop_on_repeat: bool = False,
    stop_on_density: bool = True,
    max_genes: int | None = None,
) -> list[dict]:
    """Genera una replica por semilla con los parametros del contrato.

    `stop_on_density` (por defecto SI) corta cuando empieza la cola degenerada,
    con el mismo escalon que el criterio de `biolab.degeneration`: lo que se deja
    de generar es justo lo que se iba a descartar. Medido el 2026-12-12: la mitad
    de las replicas degeneran a T=0.7 y siguen hasta el tope de 8192 tokens, unos
    14 minutos de GPU por replica tirados. Se apaga con `--no-stop-on-density`
    para medir las listas enteras.

    `batch` > 1 agrupa varias replicas en una sola pasada: con la decodificacion
    limitada por el ancho de banda de los pesos, N secuencias cuestan casi lo
    mismo que una. Las semillas se siembran una vez por grupo, igual en las dos
    precisiones, que es lo que mantiene el emparejamiento inter.

    Cada replica informa de los tokens REALES generados y de si la generacion
    acabo en EOS o la corto `max_new_tokens`. Eso ultimo importa: una lista
    cortada no dice "este gen no cambia", y tratarla como residual 0 seria
    imputar en silencio.
    """
    import torch

    from biolab import cellgemma as cg

    tok = smp._tokenizer
    eot = tok.convert_tokens_to_ids("<turn|>")
    stops = {i for i in (tok.eos_token_id, eot) if i is not None}
    ids = tok(cg.wrap_turns(prompt), return_tensors="pt", add_special_tokens=False).to(smp._model.device)
    n_prompt = ids["input_ids"].shape[1]
    rows: list[dict] = []
    for group in batches(seeds, batch):
        torch.manual_seed(group[0])
        stoppers = []
        if stop_on_repeat:
            stoppers.append(cg.repeated_gene_stopper(tok, n_prompt))
        density = cg.density_stopper(tok, dg.MIN_SEGMENT, dg.THRESHOLD, dg.MIN_SEGMENT) if stop_on_density else None
        if density is not None:
            stoppers.append(density)
        cap = cg.gene_count_stopper(tok, max_genes) if max_genes else None
        if cap is not None:
            stoppers.append(cap)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = smp._model.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=smp.settings.temperature,
                num_return_sequences=len(group),
                pad_token_id=tok.pad_token_id,
                eos_token_id=sorted(stops) if stops else None,
                stopping_criteria=stoppers or None,
            )
        secs = time.perf_counter() - t0
        peak_gib = free_gib = None
        if torch.cuda.is_available():
            peak_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
            free_gib = round(torch.cuda.mem_get_info()[0] / 1024**3, 2)
        for row_i, seed in enumerate(group):
            # Con varias secuencias, las cortas se rellenan tras el EOS: se cuenta
            # hasta el primer token de parada, no hasta el final del tensor.
            new, stopped_at_eos = cut_at_stop(out[row_i, n_prompt:].tolist(), stops)
            n_new = len(new)
            by_density = bool(density.hit[row_i]) if density is not None else False
            by_cap = bool(cap.hit[row_i]) if cap is not None else False
            reason = stop_reason(stopped_at_eos, by_density, n_new, max_new_tokens, by_cap)
            rows.append(
                {
                    "seed": seed,
                    "text": tok.decode(new, skip_special_tokens=True).strip(),
                    "seconds": secs / len(group),
                    "group_seconds": secs,
                    "group_size": len(group),
                    "n_prompt_tokens": int(n_prompt),
                    "n_new_tokens": n_new,
                    "stopped_at_eos": stopped_at_eos,
                    "stop_reason": reason,
                    # truncada = la corto el TOPE DE TOKENS, y solo eso. Un corte
                    # por densidad tambien deja la secuencia sin token de parada,
                    # asi que `not stopped_at_eos` marcaba como truncadas las que
                    # el cortador habia cerrado a proposito: el 70 % de las
                    # replicas del piloto del 2026-12-12, con 1500-2900 tokens de
                    # 8192. Eso falseaba el recuento de motivos.
                    "truncated": reason == "max_tokens",
                    # Sin esto, una replica cortada por densidad y otra cortada por
                    # el tope de tokens se cuentan igual, y son dos cosas distintas:
                    # la primera perdio solo la cola que se iba a descartar.
                    "stopped_by_density": by_density,
                    "stopped_by_gene_cap": by_cap,
                    # Un gen repetido es salida fuera del contrato (lista de genes
                    # distintos, [paper Ec. M.8]): se corta ahi. No es una lista mas
                    # larga, y de no cortarla llenaria la cache KV hasta el tope.
                    "off_contract_repeat": None,  # lo rellena parse_stats sobre el texto
                    "max_new_tokens": max_new_tokens,
                    # tokens/s del grupo: es la senal del thrashing. Si cae mucho
                    # entre replicas con VRAM casi llena, el asignador esta
                    # desbordando a RAM del host (en Windows/WDDM no falla, ralentiza).
                    "tokens_per_s": round(n_new / secs, 2) if secs else None,
                    "peak_gib_allocated": peak_gib,
                    "free_gib_after": free_gib,
                }
            )
        # throughput real del grupo: suma de tokens de las secuencias / tiempo de pared
        group_tokens = sum(r["n_new_tokens"] for r in rows[-len(group) :])
        for r in rows[-len(group) :]:
            r["tokens_per_s_group"] = round(group_tokens / secs, 2) if secs else None
    return rows


# ------------------------------------------------------------------ analisis
def compare(runs: dict, control, decoder, genes_of_interest: list[str]) -> dict:
    """Compara, por perturbacion: intra-bf16 (ruido de T=0.7), intra-nf4 e
    inter (misma semilla, precision distinta). Nivel 1 siempre; nivel 2 si hay
    decoder."""
    from biolab import cellgemma as cg

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    # Regla cero: una replica truncada no entra. Sus genes no emitidos no son
    # "sin cambio", y el decoder les pondria residual 0: imputacion en silencio.
    # Solo se descartan las que corto el TOPE DE TOKENS: una lista mutilada ahi no
    # dice "este gen no cambia". Las cortadas por densidad conservan su prefijo.
    runs = {
        k: r for k, r in runs.items() if r.get("stop_reason", "max_tokens" if r["truncated"] else "eos") != "max_tokens"
    }
    parsed = {k: cg.parse_output_sentence(r["text"], gene_to_idx) for k, r in runs.items()}
    signed = {k: as_signed(*v) for k, v in parsed.items()}
    lfc = {}
    decoded: dict = {}
    if decoder is not None:
        for k, r in runs.items():
            decoded[k] = cg.decode_lfc(r["text"], control, decoder)
            lfc[k] = decoded[k].lfc

    def pairs(kind: str):
        seeds = sorted({s for p, s in runs if p == "nf4"} | {s for p, s in runs if p == "bf16"})
        if kind == "inter":
            return [(("nf4", s), ("bf16", s)) for s in seeds if ("nf4", s) in runs and ("bf16", s) in runs]
        prec = kind  # intra de una precision: todas las parejas de semillas
        return [((prec, a), (prec, b)) for a, b in itertools.combinations([s for s in seeds if (prec, s) in runs], 2)]

    out: dict = {}
    for kind in ("bf16", "nf4", "inter"):
        rows = []
        for ka, kb in pairs(kind):
            sa, wa = signed[ka]
            sb, wb = signed[kb]
            agree, n_shared = sign_agreement(sa, sb)
            rho, p, n_rank = signed_rank_spearman(wa, wb)
            row = {
                "pair": [list(ka), list(kb)],
                "sign_agreement": agree,
                "n_shared": n_shared,
                "jaccard_topk": jaccard(parsed[ka][0] + parsed[ka][1], parsed[kb][0] + parsed[kb][1]),
                "rank_spearman_rho": rho,
                "rank_spearman_p": p,
                "n_ranked": n_rank,
            }
            if ka in lfc and kb in lfc:
                lrho, lp = vector_spearman(lfc[ka], lfc[kb])
                row["lfc_spearman_rho"] = lrho
                row["lfc_spearman_p"] = lp
                idx = [gene_to_idx[g] for g in genes_of_interest if g in gene_to_idx]
                if idx:
                    row["lfc_sign_agreement_panel"] = float(np.mean(np.sign(lfc[ka][idx]) == np.sign(lfc[kb][idx])))
            rows.append(row)
        out[f"intra_{kind}" if kind != "inter" else "inter"] = rows
    return out


def _flush(report: dict, runs: dict, out: Path, mirror: Path | None = None) -> None:
    """Vuelca el informe con las generaciones que haya. Se llama tras cada bloque
    y al final.

    `mirror` escribe una segunda copia en otra ruta, pensada para una unidad
    montada. El volcado incremental no salva nada si el disco entero desaparece:
    el 2026-12-12 Colab recicló el runtime al terminar y se perdió el JSON de una
    corrida de 20 generaciones (RISK §4m). Un fallo al escribir la copia NO corta
    la corrida, porque perder la copia es menos grave que perder la GPU en vuelo.
    """
    report["raw"] = {t: {f"{p}/{s}": r for (p, s), r in v.items()} for t, v in runs.items()}
    payload = json.dumps(report, indent=2, default=str, ensure_ascii=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")
    if mirror is None:
        return
    try:
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_text(payload, encoding="utf-8")
    except OSError as exc:
        print(f"AVISO: no se pudo escribir la copia en {mirror}: {type(exc).__name__}: {exc}")


def summarize(per_pert: dict) -> dict:
    """Mediana e IQR de cada metrica por tipo de pareja, y Wilcoxon pareado por
    perturbacion entre inter e intra_bf16 sobre las parejas con la misma semilla.
    FDR sobre la familia de metricas."""
    from scipy import stats

    from biolab.analytics import bh_fdr

    metrics = ("sign_agreement", "jaccard_topk", "rank_spearman_rho", "lfc_spearman_rho")
    summary: dict = {"by_kind": {}, "tests": []}
    pooled: dict[str, dict[str, list[float]]] = {}
    for kind in ("intra_bf16", "intra_nf4", "inter"):
        pooled[kind] = {m: [] for m in metrics}
        for rows in per_pert.values():
            for row in rows.get(kind, []):
                for m in metrics:
                    v = row.get(m)
                    if v is not None and np.isfinite(v):
                        pooled[kind][m].append(float(v))
        summary["by_kind"][kind] = {
            m: (
                {
                    "n": len(v),
                    "median": float(np.median(v)),
                    "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
                }
                if v
                else {"n": 0, "median": None, "iqr": None}
            )
            for m, v in pooled[kind].items()
        }
    raw = []
    for m in metrics:
        a, b = pooled["inter"][m], pooled["intra_bf16"][m]
        n = min(len(a), len(b))
        if n < 5:  # menos de 5 parejas: sin potencia, no se reporta p
            summary["tests"].append({"metric": m, "test": "wilcoxon", "n_pairs": n, "p": None, "statistic": None})
            continue
        res = stats.wilcoxon(a[:n], b[:n], alternative="two-sided")
        p = float(res.pvalue) if np.isfinite(res.pvalue) else None
        summary["tests"].append(
            {"metric": m, "test": "wilcoxon", "n_pairs": n, "statistic": float(res.statistic), "p": p}
        )
        if p is not None:
            raw.append((len(summary["tests"]) - 1, p))
    if raw:
        qs = bh_fdr(np.array([p for _i, p in raw]))
        for (i, _p), q in zip(raw, qs, strict=True):
            summary["tests"][i]["q_fdr"] = float(q)
    summary["family_size"] = len(raw)
    summary["criterion"] = (
        "NF4 pasa si la discrepancia inter no es peor que la intra_bf16 (ruido de T=0.7). "
        "Un umbral absoluto (p. ej. rho >= 0.9) es provisional, sin fuente: se reporta, no decide."
    )
    return summary


# ---------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--genes", default="MYC", help="genes diana del knockdown, separados por comas")
    ap.add_argument("--replicates", type=int, default=5, help="M replicas por precision (>= MIN_SAMPLES_CLEAN)")
    ap.add_argument("--cell-idx", type=int, default=0, help="celula control de controls_sample.json")
    ap.add_argument("--only", choices=["nf4", "bf16"], help="una sola precision (por defecto, las dos)")
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="por defecto el del contrato (8192). Truncar cambia la lista: se aplica igual a las dos precisiones",
    )
    ap.add_argument("--offload", default="embed_tokens_per_layer", help="modulos a CPU en bf16")
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="replicas por pasada (num_return_sequences). >1 reparte el coste de leer los pesos; "
        "si da OOM, bajarlo. No cambia el contrato: mismo prompt y mismos parametros",
    )
    ap.add_argument(
        "--stop-on-repeat",
        action="store_true",
        help="DIAGNOSTICO, no por defecto: cortar en el primer gen repetido. Medido el 2026-12-11, "
        "cortar ahi mutila listas legitimas (los repetidos son ~1 %% de deslices aislados, no un bucle)",
    )
    ap.add_argument(
        "--no-stop-on-density",
        dest="stop_on_density",
        action="store_false",
        help="no cortar la cola degenerada mientras genera. Por defecto SI se corta: ahorra ~14 min de "
        "GPU por replica degenerada y, al exigir el escalon del criterio de biolab/degeneration.py, lo "
        "que se deja de generar es lo que se iba a descartar. Apagarlo sirve para medir listas enteras",
    )
    ap.add_argument("--dry-run", action="store_true", help="plan y coste, sin cargar el modelo")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "calibrate_precision.json")
    ap.add_argument(
        "--mirror",
        type=Path,
        default=None,
        help="segunda copia del informe, para una unidad montada (p. ej. Drive). En un entorno "
        "efimero el volcado incremental no salva nada si el disco se recicla con el runtime: asi se "
        "perdio el JSON de una corrida de 20 generaciones el 2026-12-12 (RISK §4m)",
    )
    args = ap.parse_args(argv)

    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.dataset import MIN_SAMPLES_CLEAN

    if args.batch < 1:
        ap.error("--batch debe ser >= 1")
    if args.replicates < MIN_SAMPLES_CLEAN:
        ap.error(f"--replicates debe ser >= {MIN_SAMPLES_CLEAN}")
    targets = [g.strip().upper() for g in args.genes.split(",") if g.strip()]
    if not targets:
        ap.error("--genes vacio")
    max_new = args.max_new_tokens or cg.OFFICIAL_MAX_NEW_TOKENS
    precisions = [args.only] if args.only else ["bf16", "nf4"]
    seeds = list(range(args.replicates))
    st = load_settings()

    report: dict = {
        "plan": {
            "targets": targets,
            "replicates": args.replicates,
            "precisions": precisions,
            "generations": len(targets) * args.replicates * len(precisions),
            "max_new_tokens": max_new,
            "truncated_vs_contract": max_new < cg.OFFICIAL_MAX_NEW_TOKENS,
            "temperature": st.temperature,
            "model_id": st.model_id,
            "dataset": "k562",
            "offload_bf16": args.offload,
            "batch": args.batch,
            "stop_on_repeat": args.stop_on_repeat,
            "stop_on_density": args.stop_on_density,
        },
        "per_perturbation": {},
    }
    for k, v in report["plan"].items():
        print(f"  {k:<24} {v}")
    if args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"\nPlan: {args.out}")
        return 0

    try:
        kg = cg.load_hub_json("kg_sentences.json", st.model_id)
        controls = cg.load_hub_json("controls_sample.json", st.model_id)
        decoder, mean_deltas = cg.load_decoder("k562", st.model_id)
        control = cg.load_control_cell("k562", args.cell_idx, controls, mean_deltas)
    except Exception as exc:
        print("".join(traceback.format_exception(exc)).rstrip())
        print(f"\nFALLO cargando los ficheros del contrato: {type(exc).__name__}: {exc}")
        return EXIT_LOAD
    missing = [g for g in targets if g not in kg]
    if missing:
        print(f"\nFALLO: {missing} no estan en kg_sentences.json (el contrato exige su frase)")
        return EXIT_ENV
    # panel del juego: los genes de shared_data/basal_profiles.json para K562 que
    # existen en el vocabulario del dataset. Es donde el juego mide, asi que la
    # concordancia de signo se reporta tambien restringida a ellos.
    basal = json.loads((REPO_ROOT / "shared_data" / "basal_profiles.json").read_text(encoding="utf-8"))
    panel = [g for g in basal["K562"] if g in set(control.genes)]
    report["plan"]["panel_genes_in_dataset"] = len(panel)
    report["plan"]["n_genes_dataset"] = len(control.genes)
    print(f"  {'n_genes_dataset':<24} {len(control.genes)}")

    runs: dict[str, dict] = {t: {} for t in targets}
    for precision in precisions:
        try:
            smp = load_for_precision(precision, args.offload)
        except Exception as exc:
            print("".join(traceback.format_exception(exc)).rstrip())
            print(f"\nFALLO cargando en {precision}: {type(exc).__name__}: {exc}")
            return EXIT_LOAD
        print(f"\n[{precision}] modelo cargado")
        gene_to_idx = {g: i for i, g in enumerate(control.genes)}
        for target in targets:
            prompt = cg.build_prompt(cg.knockdown_text(target, kg), control)
            try:
                rows = generate(
                    smp,
                    prompt,
                    seeds,
                    max_new,
                    args.batch,
                    stop_on_repeat=args.stop_on_repeat,
                    stop_on_density=args.stop_on_density,
                )
            except Exception as exc:
                print("".join(traceback.format_exception(exc)).rstrip())
                print(f"\nFALLO generando {target}/{precision}: {type(exc).__name__}: {exc}")
                return EXIT_GEN
            for row in rows:
                row["precision"] = precision
                row["stats"] = parse_stats(row["text"], gene_to_idx)
                row["off_contract_repeat"] = row["stats"]["first_repeat"]
                runs[target][(precision, row["seed"])] = row
                st_ = row["stats"]
                flag = {"eos": "eos", "density": "cortada-densidad", "max_tokens": "TRUNCADA"}.get(
                    row["stop_reason"], row["stop_reason"]
                )
                if row["off_contract_repeat"]:
                    flag += f"  rep1=#{st_['first_repeat_at']}"
                    if st_["tail_repeat_fraction"] is not None:
                        flag += f" cola={st_['tail_repeat_fraction']:.2f}"
                print(
                    f"  {target:<10} {precision:<5} semilla {row['seed']}  {row['seconds']:6.1f}s  "
                    f"{row['n_new_tokens']:5d} tokens  {st_['n_up_in_dataset'] + st_['n_down_in_dataset']:5d} genes  "
                    f"rep={st_['n_repeated_mentions']:<5d} {row['tokens_per_s']} tok/s  "
                    f"pico {row['peak_gib_allocated']} GiB  libre {row['free_gib_after']} GiB  {flag}"
                )
        del smp
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        # Guardado incremental: las generaciones son lo caro (minutos de GPU por
        # replica) y todo lo que viene despues es barato y puede fallar. Escribir
        # solo al final significa perder la corrida entera por un fallo de
        # graficado, que es lo que paso el 2026-12-12.
        _flush(report, runs, args.out, args.mirror)

    # longitud hasta EOS: solo las que cerraron de verdad, no las cortadas por densidad
    finished = [r["n_new_tokens"] for v in runs.values() for r in v.values() if r["stopped_at_eos"]]
    report["eos_token_length"] = (
        {
            "n": len(finished),
            "median": float(np.median(finished)),
            "iqr": float(np.percentile(finished, 75) - np.percentile(finished, 25)),
            "min": min(finished),
            "max": max(finished),
        }
        if finished
        else {"n": 0, "median": None, "iqr": None, "min": None, "max": None}
    )
    report["off_contract_repeats"] = {
        t: {f"{p}/{s}": r["off_contract_repeat"] for (p, s), r in v.items() if r["off_contract_repeat"]}
        for t, v in runs.items()
    }
    print(f"\nLongitud hasta EOS (tokens): {report['eos_token_length']}")
    truncated = {t: [f"{p}/{s}" for (p, s), r in v.items() if r["truncated"]] for t, v in runs.items()}
    report["truncated_replicas"] = {t: v for t, v in truncated.items() if v}
    report["usable_replicas"] = {t: count_usable(v, precisions) for t, v in runs.items()}
    unusable = {t: unusable_detail(v) for t, v in runs.items()}
    report["unusable_replicas"] = {t: v for t, v in unusable.items() if v}
    short = {
        t: {p: n for p, n in counts.items() if n < MIN_SAMPLES_CLEAN} for t, counts in report["usable_replicas"].items()
    }
    report["below_min_samples_clean"] = {t: v for t, v in short.items() if v}
    if report["truncated_replicas"]:
        print(f"\nAVISO: replicas truncadas en el tope de tokens: {report['truncated_replicas']}")
    if report["unusable_replicas"]:
        print(f"AVISO: replicas sin prefijo aprovechable: {report['unusable_replicas']}")
    if report["below_min_samples_clean"]:
        print(
            f"AVISO: por debajo de MIN_SAMPLES_CLEAN={MIN_SAMPLES_CLEAN} tras descartar truncadas: "
            f"{report['below_min_samples_clean']}"
        )

    if len(precisions) == 2:
        for target in targets:
            report["per_perturbation"][target] = compare(runs[target], control, decoder, panel)
        report["summary"] = summarize(report["per_perturbation"])
        print("\nResumen (mediana por tipo de pareja):")
        for kind, metrics in report["summary"]["by_kind"].items():
            print(f"  {kind:<12} " + "  ".join(f"{m}={v['median']}" for m, v in metrics.items()))
        for t in report["summary"]["tests"]:
            print(f"  wilcoxon {t['metric']:<20} p={t['p']} q={t.get('q_fdr')}")
    else:
        report["note"] = f"solo {precisions[0]}: sin comparacion de precision"
    _flush(report, runs, args.out, args.mirror)
    print(f"\nInforme: {args.out}" + (f" (copia en {args.mirror})" if args.mirror else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
