"""Filtro de consenso multicelula (`cell_idx 0, 1, 2`) como heuristica de confianza (RISK §18).

Evalua sobre `holdout_k562_cellidx` (lectura primaria equilibrada: 2 replicas
por celula, `TOPE=400`, `CONVENCION="cero_por_lista"`, sin `scipy`):

1. Exactitud direccional en genes nombrados en las 3 celulas (`consensus_3cells`)
   frente a genes nombrados en solo 1 celula (`single_cell_only`).
2. Exactitud direccional de `delta_model` frente a `delta_ms` dentro de
   `consensus_3cells`.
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

DEFAULT_POR_CELULA = 2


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


def summarize_consensus(per_target: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Resume las dos pruebas primarias de RISK §18."""
    c3_acc, c1_acc, diff_c3_c1 = [], [], []
    c3_ms_acc, diff_c3_ms = [], []
    n_c3_list, n_c1_list = [], []

    for target in sorted(per_target):
        row = per_target[target]
        a3 = row.get("consensus_3cells_model_acc")
        a1 = row.get("single_cell_only_model_acc")
        a3_ms = row.get("consensus_3cells_ms_acc")
        if a3 is not None and a1 is not None:
            c3_acc.append(float(a3))
            c1_acc.append(float(a1))
            diff_c3_c1.append(float(a3) - float(a1))
        if a3 is not None and a3_ms is not None:
            c3_ms_acc.append(float(a3_ms))
            diff_c3_ms.append(float(a3) - float(a3_ms))
        if row.get("n_consensus_3cells") is not None:
            n_c3_list.append(float(row["n_consensus_3cells"]))
        if row.get("n_single_cell_only") is not None:
            n_c1_list.append(float(row["n_single_cell_only"]))

    w_c3_c1 = rec.wilcoxon_signed_rank(diff_c3_c1)
    w_c3_ms = rec.wilcoxon_signed_rank(diff_c3_ms)
    return {
        "n_targets_c3_vs_c1": len(diff_c3_c1),
        "n_genes_consensus_3cells": _med_iqr(n_c3_list),
        "n_genes_single_cell_only": _med_iqr(n_c1_list),
        "consensus_3cells_model_acc": _med_iqr(c3_acc),
        "single_cell_only_model_acc": _med_iqr(c1_acc),
        "diff_c3_minus_c1": _med_iqr(diff_c3_c1),
        "c3_beats_c1_wins": sum(1 for d in diff_c3_c1 if d > 0.0),
        "c3_below_c1_losses": sum(1 for d in diff_c3_c1 if d < 0.0),
        "wilcoxon_c3_vs_c1_p": w_c3_c1.get("p"),
        "consensus_3cells_ms_acc": _med_iqr(c3_ms_acc),
        "diff_c3_model_minus_ms": _med_iqr(diff_c3_ms),
        "c3_model_beats_ms_wins": sum(1 for d in diff_c3_ms if d > 0.0),
        "c3_model_below_ms_losses": sum(1 for d in diff_c3_ms if d < 0.0),
        "wilcoxon_c3_vs_ms_p": w_c3_ms.get("p"),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evalua el filtro de consenso multicelula (RISK §18).")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--truth-bulk", type=Path, required=True)
    p.add_argument("--por-celula", type=int, default=DEFAULT_POR_CELULA)
    p.add_argument("--dataset", default="k562", help="dataset del decoder y de las celulas control")
    p.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="fichero local de celulas control (p. ej. shared_data/hepg2_controls_sample.json); "
        "por defecto se baja controls_sample.json del hub",
    )
    p.add_argument(
        "--pseudobulk",
        choices=PSEUDOBULK_OPS,
        default="mean_of_log",
        help="operador de agregacion de la verdad single-cell (HepG2, RPE1). "
        "mean_of_log: lo nativo del fichero. log_of_mean: la construccion de K562, "
        "aproximada salvo la profundidad, que esos ficheros no publican. Se ignora "
        "con el pseudobulk de K562, que no tiene celulas que agregar.",
    )
    p.add_argument("--out", type=Path, required=True)
    return p


TAHOE_CONFIRM_UPPER = 0.035
TAHOE_K562_REF = 0.0522


def classify_tahoe_prereg(diff_median: float | None) -> str | None:
    """Clasifica la mediana pareada segun los umbrales congelados de RISK §22.4."""
    if diff_median is None:
        return None
    if diff_median <= 0.0:
        return "RESULTADO_DISTINTO"
    if diff_median <= TAHOE_CONFIRM_UPPER:
        return "CONFIRMA"
    if diff_median <= TAHOE_K562_REF:
        return "INDETERMINADO"
    return "FALSA"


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


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_truth

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8-sig"))

    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load)["precision"]
    crudas = replicas_por_diana(args.run_dir)
    bulk = read_truth(args.truth_bulk, wanted=set(crudas), pseudobulk=args.pseudobulk)

    st = load_settings()
    controls_json = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)

    celdas = sorted({f["celda"] for filas in crudas.values() for f in filas})
    if not celdas:
        print(f"FALLO: ninguna replica aprovechable en {args.run_dir}")
        return 2
    controles = {c: cg.load_control_cell(args.dataset, c, controls_json, mean_deltas) for c in celdas}
    c0 = controles[celdas[0]]
    gene_to_idx = {g: i for i, g in enumerate(c0.genes)}
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md = np.array([md_upper[g] for g in c0.genes], dtype=float)
    shifts = {c: rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in celdas}
    ms_mean = np.mean(np.vstack([shifts[c] for c in celdas]), axis=0)

    per_target: dict[str, dict[str, Any]] = {}
    missing_in_truth: list[str] = []
    prefix_lengths: list[int] = []
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            missing_in_truth.append(target)
            continue
        verdad = bulk.as_mapping(target)
        eq_filas = equilibrar(filas, args.por_celula)
        gene_cells: dict[str, set[int]] = defaultdict(set)
        deltas = []
        for f in eq_filas:
            c = f["celda"]
            if f.get("n_genes_usable") is not None:
                prefix_lengths.append(int(f["n_genes_usable"]))
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            for g in set(up_t) | set(down_t):
                if g in verdad:
                    gene_cells[g].add(c)
            deltas.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))

        if not deltas:
            continue
        d_mod = np.mean(np.vstack(deltas), axis=0)

        c3_genes = sorted(g for g, cs in gene_cells.items() if len(cs) == len(celdas))
        c1_genes = sorted(g for g, cs in gene_cells.items() if len(cs) == 1)

        def _eval(
            glist: list[str],
            v_map: Mapping[str, dict] = verdad,
            d_vec: np.ndarray = d_mod,
        ) -> tuple[float | None, float | None]:
            if not glist:
                return None, None
            idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
            y_true = np.array([v_map[g]["delta"] for g in glist], dtype=float)
            return sign_accuracy(d_vec[idx], y_true), sign_accuracy(ms_mean[idx], y_true)

        c3_mod, c3_ms = _eval(c3_genes)
        c1_mod, c1_ms = _eval(c1_genes)
        per_target[target] = {
            "n_consensus_3cells": len(c3_genes),
            "n_single_cell_only": len(c1_genes),
            "consensus_3cells_model_acc": c3_mod,
            "consensus_3cells_ms_acc": c3_ms,
            "single_cell_only_model_acc": c1_mod,
            "single_cell_only_ms_acc": c1_ms,
        }

    summary = summarize_consensus(per_target)
    pref_stats = _prefix_summary(prefix_lengths, TOPE)
    is_tahoe = args.dataset.lower() == "tahoe"
    if is_tahoe:
        summary["tahoe_verdict_risk22"] = classify_tahoe_prereg(summary["diff_c3_minus_c1"]["median"])

    report = {
        "preregistration": "RISK §22" if is_tahoe else "RISK §18",
        "dataset": args.dataset,
        "run_dir": str(args.run_dir),
        "pseudobulk": args.pseudobulk,
        "truth_depth": bulk.depth,
        "precision": prec,
        "celdas": celdas,
        "por_celula": args.por_celula,
        "tope": TOPE,
        "convencion": CONVENCION,
        "n_targets_in_run_dir": len(crudas),
        "missing_in_truth": missing_in_truth,
        "prefix_lengths": pref_stats,
        "summary": summary,
        "by_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if missing_in_truth:
        print(f"AVISO: {len(missing_in_truth)} dianas de --run-dir ausentes en la verdad: {missing_in_truth[:10]}")

    print(
        f"[prefix_lengths] n={pref_stats['n']} med={_fmt(pref_stats['median'], '.0f')} "
        f"(IQR {_fmt(pref_stats['q25'], '.0f')}-{_fmt(pref_stats['q75'], '.0f')}, "
        f"min={pref_stats['min']}, max={pref_stats['max']}, >={TOPE}: {pref_stats['n_at_or_above_tope']})"
    )
    print(
        f"[consensus_3cells vs single_cell_only] n={summary['n_targets_c3_vs_c1']} "
        f"(genes med: 3c={_fmt(summary['n_genes_consensus_3cells']['median'], '.0f')}, "
        f"1c={_fmt(summary['n_genes_single_cell_only']['median'], '.0f')}) | "
        f"acc 3c={_fmt(summary['consensus_3cells_model_acc']['median'], '.4f')} vs "
        f"1c={_fmt(summary['single_cell_only_model_acc']['median'], '.4f')} "
        f"(dif={_fmt(summary['diff_c3_minus_c1']['median'], '+.4f')}, "
        f"wins={summary['c3_beats_c1_wins']}/{summary['n_targets_c3_vs_c1']}, "
        f"p={_fmt(summary['wilcoxon_c3_vs_c1_p'], '.4f')}) | "
        f"3c vs ms: {_fmt(summary['consensus_3cells_model_acc']['median'], '.4f')} vs "
        f"{_fmt(summary['consensus_3cells_ms_acc']['median'], '.4f')} "
        f"(wins={summary['c3_model_beats_ms_wins']}/{summary['n_targets_c3_vs_c1']}, "
        f"p={_fmt(summary['wilcoxon_c3_vs_ms_p'], '.4f')})"
    )
    if is_tahoe:
        print(f"[RISK §22.4 verdict] {summary['tahoe_verdict_risk22']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
