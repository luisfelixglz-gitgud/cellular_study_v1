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
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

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


def generate(smp, prompt: str, seed: int, max_new_tokens: int) -> tuple[str, float]:
    """Una generacion con los parametros del contrato oficial."""
    import torch

    from biolab import cellgemma as cg

    tok = smp._tokenizer
    ids = tok(cg.wrap_turns(prompt), return_tensors="pt", add_special_tokens=False).to(smp._model.device)
    eot = tok.convert_tokens_to_ids("<turn|>")
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = smp._model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=smp.settings.temperature,
            pad_token_id=tok.pad_token_id,
            eos_token_id=[tok.eos_token_id, eot],
        )
    text = tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    return text, time.perf_counter() - t0


# ------------------------------------------------------------------ analisis
def compare(runs: dict, control, decoder, genes_of_interest: list[str]) -> dict:
    """Compara, por perturbacion: intra-bf16 (ruido de T=0.7), intra-nf4 e
    inter (misma semilla, precision distinta). Nivel 1 siempre; nivel 2 si hay
    decoder."""
    from biolab import cellgemma as cg

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    parsed = {(prec, seed): cg.parse_output_sentence(text, gene_to_idx) for (prec, seed), (text, _s) in runs.items()}
    signed = {k: as_signed(*v) for k, v in parsed.items()}
    lfc = {}
    if decoder is not None:
        for k, (text, _secs) in runs.items():
            lfc[k] = cg.decode_lfc(text, control, decoder)[1]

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
    ap.add_argument("--dry-run", action="store_true", help="plan y coste, sin cargar el modelo")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "calibrate_precision.json")
    args = ap.parse_args(argv)

    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.dataset import MIN_SAMPLES_CLEAN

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
        for target in targets:
            prompt = cg.build_prompt(cg.knockdown_text(target, kg), control)
            for seed in seeds:
                try:
                    text, secs = generate(smp, prompt, seed, max_new)
                except Exception as exc:
                    print("".join(traceback.format_exception(exc)).rstrip())
                    print(f"\nFALLO generando {target}/{precision}/semilla {seed}: {type(exc).__name__}: {exc}")
                    return EXIT_GEN
                runs[target][(precision, seed)] = (text, secs)
                n_tokens = len(text.split())
                print(f"  {target:<10} {precision:<5} semilla {seed}  {secs:6.1f}s  {n_tokens:5d} tokens")
        del smp
        try:
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass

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
    report["raw"] = {
        t: {f"{p}/{s}": {"seconds": round(sec, 1), "text": text} for (p, s), (text, sec) in v.items()}
        for t, v in runs.items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    print(f"\nInforme: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
