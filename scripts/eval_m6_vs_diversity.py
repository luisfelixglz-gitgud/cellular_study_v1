"""Evaluacion prerregistrada RISK §25: diversidad celular (3x2) vs tamano muestral (1x6).

Separa dos mecanismos confundidos cuando 3 celulas x 2 replicas (M = 6) supera a
1 celula x 2 replicas (M = 2):
- Brazo A (`--run-3x2`): 3 celulas control x 2 replicas (`c0 ∩ c1 ∩ c2`), M = 6.
- Brazo B (`--run-1x6`): 1 celula control x 6 replicas partidas en 3 bloques de 2
  por orden de semilla (`(s0,s1) ∩ (s2,s3) ∩ (s4,s5)`), M = 6.

Prueba primaria unica (RISK §25.1): exactitud direccional de Brazo A menos
Brazo B por diana compartida, con `TOPE = 400`, `CONVENCION = "cero_por_lista"`,
mediana pareada + IC95 bootstrap (5.000 remuestras, semilla 0) + Wilcoxon
pareado (`biolab.recovery.wilcoxon_signed_rank`, sin `scipy`).

Uso (Windows):
    uv run --no-sync python scripts/eval_m6_vs_diversity.py \
        --run-3x2 data/holdout_tahoe_a549_cellidx_nf4 \
        --run-1x6 data/holdout_tahoe_a549_cell0_m6_nf4 \
        --truth-bulk data/tahoe_a549_5uM_truth.parquet \
        --dataset tahoe \
        --out data/eval_m6_vs_diversity_tahoe_nf4.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from biolab.truth_bulk import PSEUDOBULK_OPS  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402
from scripts.cell_consistency import equilibrar, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402
from scripts.named_genes_accuracy import sign_accuracy  # noqa: E402

DEFAULT_POR_BLOQUE = 2
DEFAULT_N_BLOQUES = 3
RISK25_THRESHOLD_PP = 0.01
RISK25_ALPHA = 0.05
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 0


def _med_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def bootstrap_median_ci95(
    vals: Sequence[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """IC95 percentil por bootstrap determinista para la mediana."""
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def classify_m6_verdict(diff_median: float | None, p_val: float | None) -> str | None:
    """Clasifica el veredicto congelado de RISK §25.2."""
    if diff_median is None or p_val is None:
        return None
    if diff_median > RISK25_THRESHOLD_PP and p_val < RISK25_ALPHA:
        return "DIVERSIDAD_CELULAR_CONFIRMADA"
    if diff_median < -RISK25_THRESHOLD_PP and p_val < RISK25_ALPHA:
        return "UNA_CELULA_SUPERA_A_TRES"
    return "EQUIVALENTE_A_M6"


def partition_single_cell_blocks(
    filas: Sequence[dict[str, Any]],
    *,
    n_bloques: int = DEFAULT_N_BLOQUES,
    por_bloque: int = DEFAULT_POR_BLOQUE,
) -> list[list[dict[str, Any]]] | None:
    """Parte las `n_bloques * por_bloque` primeras replicas (por semilla) en bloques iguales.

    Devuelve `None` si hay menos replicas aprovechables de las necesarias: nunca
    rellena ni duplica replicas.
    """
    needed = n_bloques * por_bloque
    if len(filas) < needed:
        return None
    ordenadas = sorted(filas, key=lambda f: f["seed"])[:needed]
    return [list(ordenadas[i * por_bloque : (i + 1) * por_bloque]) for i in range(n_bloques)]


def summarize_m6_vs_diversity(per_target: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Resume la prueba primaria RISK §25 y las metricas descriptivas de apoyo."""
    acc_3x2, acc_1x6, diff_a_b = [], [], []
    ms_3x2, ms_1x6, diff_3x2_ms, diff_1x6_ms = [], [], [], []
    n_cons_3x2, n_cons_1x6 = [], []

    for target in sorted(per_target):
        row = per_target[target]
        a = row.get("acc_3x2_model")
        b = row.get("acc_1x6_model")
        a_ms = row.get("acc_3x2_ms")
        b_ms = row.get("acc_1x6_ms")
        if a is not None and b is not None:
            acc_3x2.append(float(a))
            acc_1x6.append(float(b))
            diff_a_b.append(float(a) - float(b))
        if a is not None and a_ms is not None:
            ms_3x2.append(float(a_ms))
            diff_3x2_ms.append(float(a) - float(a_ms))
        if b is not None and b_ms is not None:
            ms_1x6.append(float(b_ms))
            diff_1x6_ms.append(float(b) - float(b_ms))
        if row.get("n_consensus_3x2") is not None:
            n_cons_3x2.append(float(row["n_consensus_3x2"]))
        if row.get("n_consensus_1x6") is not None:
            n_cons_1x6.append(float(row["n_consensus_1x6"]))

    w_primary = rec.wilcoxon_signed_rank(diff_a_b)
    w_3x2_ms = rec.wilcoxon_signed_rank(diff_3x2_ms)
    w_1x6_ms = rec.wilcoxon_signed_rank(diff_1x6_ms)

    diff_stats = _med_iqr(diff_a_b)
    ci_lo, ci_hi = bootstrap_median_ci95(diff_a_b)
    diff_stats["ci95_low"] = ci_lo
    diff_stats["ci95_high"] = ci_hi

    p_primary = w_primary.get("p")
    verdict = classify_m6_verdict(diff_stats["median"], p_primary)

    return {
        "n_targets_paired": len(diff_a_b),
        "n_genes_consensus_3x2": _med_iqr(n_cons_3x2),
        "n_genes_consensus_1x6": _med_iqr(n_cons_1x6),
        "acc_3x2_model": _med_iqr(acc_3x2),
        "acc_1x6_model": _med_iqr(acc_1x6),
        "diff_3x2_minus_1x6": diff_stats,
        "wins_3x2_over_1x6": sum(1 for d in diff_a_b if d > 0.0),
        "losses_3x2_below_1x6": sum(1 for d in diff_a_b if d < 0.0),
        "ties_3x2_vs_1x6": sum(1 for d in diff_a_b if d == 0.0),
        "wilcoxon_3x2_vs_1x6_p": p_primary,
        "verdict_risk25": verdict,
        "descriptive_3x2_vs_ms": {
            "ms_acc": _med_iqr(ms_3x2),
            "diff_model_minus_ms": _med_iqr(diff_3x2_ms),
            "wins": sum(1 for d in diff_3x2_ms if d > 0.0),
            "wilcoxon_p": w_3x2_ms.get("p"),
        },
        "descriptive_1x6_vs_ms": {
            "ms_acc": _med_iqr(ms_1x6),
            "diff_model_minus_ms": _med_iqr(diff_1x6_ms),
            "wins": sum(1 for d in diff_1x6_ms if d > 0.0),
            "wilcoxon_p": w_1x6_ms.get("p"),
        },
    }


def _prefix_summary(lengths: Sequence[int], tope: int) -> dict[str, float | int | None]:
    base = _med_iqr([float(x) for x in lengths])
    if not lengths:
        return {**base, "min": None, "max": None, "n_at_or_above_tope": 0}
    return {
        **base,
        "min": int(min(lengths)),
        "max": int(max(lengths)),
        "n_at_or_above_tope": sum(1 for x in lengths if x >= tope),
    }


def _fmt(val: float | None, spec: str) -> str:
    return "None" if val is None else format(val, spec)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluacion prerregistrada RISK §25: 3 celulas x 2 replicas vs 1 celula x 6 replicas."
    )
    p.add_argument("--run-3x2", type=Path, required=True, help="Directorio del lote 3 celulas x 2 replicas.")
    p.add_argument("--run-1x6", type=Path, required=True, help="Directorio del lote control 1 celula x 6 replicas.")
    p.add_argument("--truth-bulk", type=Path, required=True, help="Parquet o h5ad de verdad.")
    p.add_argument("--dataset", default="tahoe", help="Dataset del decoder y controles (defecto: tahoe).")
    p.add_argument("--controls-json", type=Path, default=None, help="JSON local de controles (opcional).")
    p.add_argument("--pseudobulk", choices=PSEUDOBULK_OPS, default="mean_of_log")
    p.add_argument("--por-bloque", type=int, default=DEFAULT_POR_BLOQUE)
    p.add_argument("--out", type=Path, required=True, help="Informe JSON de salida.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_truth

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8-sig"))

    prec_a = rd.assert_homogeneous(sorted(args.run_3x2.glob("*.json")), _load)["precision"]
    prec_b = rd.assert_homogeneous(sorted(args.run_1x6.glob("*.json")), _load)["precision"]
    if prec_a != prec_b:
        print(f"FALLO: precisiones distintas entre brazos ({prec_a!r} vs {prec_b!r}). Nunca mezclar bf16 y NF4.")
        return 2

    crudas_a = replicas_por_diana(args.run_3x2)
    crudas_b = replicas_por_diana(args.run_1x6)
    comunes = sorted(set(crudas_a) & set(crudas_b))
    if not comunes:
        print("FALLO: los dos directorios no comparten ninguna diana aprovechable.")
        return 2

    celdas_a = sorted({f["celda"] for t in comunes for f in crudas_a[t]})
    celdas_b = sorted({f["celda"] for t in comunes for f in crudas_b[t]})
    if len(celdas_a) < 2:
        print(f"FALLO: --run-3x2 solo trae {len(celdas_a)} celula(s): {celdas_a}")
        return 2
    if len(celdas_b) != 1:
        print(f"FALLO: --run-1x6 debe contener exactamente 1 celula control, encontradas: {celdas_b}")
        return 2

    n_bloques = len(celdas_a)
    celda_b = celdas_b[0]

    bulk = read_truth(args.truth_bulk, wanted=set(comunes), pseudobulk=args.pseudobulk)

    st = load_settings()
    controls_json = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)

    todas_celdas = sorted(set(celdas_a) | set(celdas_b))
    controles = {c: cg.load_control_cell(args.dataset, c, controls_json, mean_deltas) for c in todas_celdas}
    c0 = controles[todas_celdas[0]]
    gene_to_idx = {g: i for i, g in enumerate(c0.genes)}
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md = np.array([md_upper[g] for g in c0.genes], dtype=float)
    shifts = {c: rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in todas_celdas}
    ms_a = np.mean(np.vstack([shifts[c] for c in celdas_a]), axis=0)
    ms_b = shifts[celda_b]

    per_target: dict[str, dict[str, Any]] = {}
    missing_in_truth: list[str] = []
    skipped_incomplete_1x6: list[str] = []
    pref_a: list[int] = []
    pref_b: list[int] = []

    for target in comunes:
        if target not in bulk.delta:
            missing_in_truth.append(target)
            continue
        verdad = bulk.as_mapping(target)

        # Brazo A: 3 celulas x 2 replicas
        eq_a = equilibrar(crudas_a[target], args.por_bloque)
        gene_cells_a: dict[str, set[int]] = defaultdict(set)
        deltas_a = []
        for f in eq_a:
            c = f["celda"]
            if f.get("n_genes_usable") is not None:
                pref_a.append(int(f["n_genes_usable"]))
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            for g in set(up_t) | set(down_t):
                if g in verdad:
                    gene_cells_a[g].add(c)
            deltas_a.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))

        # Brazo B: 1 celula x 6 replicas partidas en 3 bloques de 2
        bloques_b = partition_single_cell_blocks(crudas_b[target], n_bloques=n_bloques, por_bloque=args.por_bloque)
        if bloques_b is None or not deltas_a:
            skipped_incomplete_1x6.append(target)
            continue

        gene_blocks_b: dict[str, set[int]] = defaultdict(set)
        deltas_b = []
        for b_idx, bloque in enumerate(bloques_b):
            for f in bloque:
                if f.get("n_genes_usable") is not None:
                    pref_b.append(int(f["n_genes_usable"]))
                up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
                up_t, down_t = ts.truncar(up, down, TOPE)
                for g in set(up_t) | set(down_t):
                    if g in verdad:
                        gene_blocks_b[g].add(b_idx)
                deltas_b.append(ts.delta_con(up_t, down_t, controles[celda_b], decoder, CONVENCION))

        d_mod_a = np.mean(np.vstack(deltas_a), axis=0)
        d_mod_b = np.mean(np.vstack(deltas_b), axis=0)

        cons_a = sorted(g for g, cs in gene_cells_a.items() if len(cs) == n_bloques)
        cons_b = sorted(g for g, bs in gene_blocks_b.items() if len(bs) == n_bloques)

        def _eval_arm(
            glist: list[str],
            d_vec: np.ndarray,
            ms_vec: np.ndarray,
            v_map: Mapping[str, dict] = verdad,
        ) -> tuple[float | None, float | None]:
            if not glist:
                return None, None
            idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
            y_true = np.array([v_map[g]["delta"] for g in glist], dtype=float)
            return sign_accuracy(d_vec[idx], y_true), sign_accuracy(ms_vec[idx], y_true)

        acc_a, acc_a_ms = _eval_arm(cons_a, d_mod_a, ms_a)
        acc_b, acc_b_ms = _eval_arm(cons_b, d_mod_b, ms_b)

        per_target[target] = {
            "n_consensus_3x2": len(cons_a),
            "n_consensus_1x6": len(cons_b),
            "acc_3x2_model": acc_a,
            "acc_3x2_ms": acc_a_ms,
            "acc_1x6_model": acc_b,
            "acc_1x6_ms": acc_b_ms,
            "diff_3x2_minus_1x6": None if (acc_a is None or acc_b is None) else float(acc_a - acc_b),
        }

    summary = summarize_m6_vs_diversity(per_target)
    pref_stats_a = _prefix_summary(pref_a, TOPE)
    pref_stats_b = _prefix_summary(pref_b, TOPE)

    report = {
        "preregistration": "RISK §25",
        "dataset": args.dataset,
        "precision": prec_a,
        "run_3x2": str(args.run_3x2),
        "run_1x6": str(args.run_1x6),
        "celdas_3x2": celdas_a,
        "celda_1x6": celda_b,
        "n_bloques": n_bloques,
        "por_bloque": args.por_bloque,
        "tope": TOPE,
        "convencion": CONVENCION,
        "n_targets_shared": len(comunes),
        "missing_in_truth": missing_in_truth,
        "skipped_incomplete_1x6": skipped_incomplete_1x6,
        "prefix_lengths_3x2": pref_stats_a,
        "prefix_lengths_1x6": pref_stats_b,
        "summary": summary,
        "by_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if missing_in_truth:
        print(f"AVISO: {len(missing_in_truth)} dianas ausentes en la verdad: {missing_in_truth[:10]}")
    if skipped_incomplete_1x6:
        print(f"AVISO: {len(skipped_incomplete_1x6)} dianas con <{n_bloques * args.por_bloque} replicas en 1x6")

    diff = summary["diff_3x2_minus_1x6"]
    print(
        f"[prefix_lengths] 3x2 med={_fmt(pref_stats_a['median'], '.0f')} (n={pref_stats_a['n']}) | "
        f"1x6 med={_fmt(pref_stats_b['median'], '.0f')} (n={pref_stats_b['n']})"
    )
    print(
        f"[RISK §25 3x2 vs 1x6] n={summary['n_targets_paired']} | "
        f"genes med: 3x2={_fmt(summary['n_genes_consensus_3x2']['median'], '.0f')}, "
        f"1x6={_fmt(summary['n_genes_consensus_1x6']['median'], '.0f')} | "
        f"acc 3x2={_fmt(summary['acc_3x2_model']['median'], '.4f')} vs "
        f"1x6={_fmt(summary['acc_1x6_model']['median'], '.4f')} | "
        f"dif={_fmt(diff['median'], '+.4f')} "
        f"IC95=[{_fmt(diff['ci95_low'], '+.4f')}, {_fmt(diff['ci95_high'], '+.4f')}] "
        f"wins={summary['wins_3x2_over_1x6']}/{summary['n_targets_paired']} "
        f"p={_fmt(summary['wilcoxon_3x2_vs_1x6_p'], '.4g')}"
    )
    print(f"[RISK §25.2 verdict] {summary['verdict_risk25']}")
    print(f"informe -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - entrada de script
    raise SystemExit(main())
