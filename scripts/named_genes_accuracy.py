"""Precision direccional en genes nombrados por CellGemma (RISK §17).

Evalua sobre los genes nombrados por el modelo (`all_named` y `top50_named`)
en `holdout_k562_oficial` (`TOPE=400`, `CONVENCION="cero_por_lista"`), sin
`scipy` (usando `biolab.recovery.wilcoxon_signed_rank` y `bh_fdr`):

1. Exactitud direccional total (`sign(delta_model) == sign(delta_true)`) frente
   a `mean-shift` sobre los MISMOS genes nombrados.
2. Exactitud direccional del residual especifico
   (`sign(delta_model - delta_ms) == sign(delta_true - delta_ms)`) frente al
   azar (`0.50`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402
from scripts.cell_consistency import bh_fdr, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

TOP_K = 50


def sign_accuracy(pred: np.ndarray, truth: np.ndarray) -> float | None:
    """Fraccion de elementos con mismo signo (ignora ceros exactos en truth o pred)."""
    valid = (pred != 0.0) & (truth != 0.0)
    if int(valid.sum()) == 0:
        return None
    return float(np.mean(np.sign(pred[valid]) == np.sign(truth[valid])))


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


def summarize_named_accuracy(
    per_target: Mapping[str, Mapping[str, Mapping[str, float | int | None]]],
    subsets: Sequence[str] = ("all_named", "top50_named"),
) -> dict[str, dict[str, Any]]:
    """Resume exactitud direccional total y del residual + BH sobre los subconjuntos."""
    summary: dict[str, dict[str, Any]] = {}
    p_tot_list, p_tot_keys = [], []
    p_res_list, p_res_keys = [], []

    for sub in subsets:
        mod_accs, ms_accs, diffs, res_accs, res_minus_half = [], [], [], [], []
        n_genes_list = []
        for target in sorted(per_target):
            row = per_target[target].get(sub)
            if not row:
                continue
            ma = row.get("model_sign_acc")
            msa = row.get("ms_sign_acc")
            ra = row.get("resid_sign_acc")
            if ma is not None and msa is not None:
                mod_accs.append(float(ma))
                ms_accs.append(float(msa))
                diffs.append(float(ma) - float(msa))
            if ra is not None:
                res_accs.append(float(ra))
                res_minus_half.append(float(ra) - 0.5)
            if row.get("n_genes") is not None:
                n_genes_list.append(float(row["n_genes"]))

        w_tot = rec.wilcoxon_signed_rank(diffs)
        w_res = rec.wilcoxon_signed_rank(res_minus_half)
        p_tot = w_tot.get("p")
        p_res = w_res.get("p")

        summary[sub] = {
            "n_targets": len(diffs),
            "n_genes_per_target": _med_iqr(n_genes_list),
            "model_sign_acc": _med_iqr(mod_accs),
            "ms_sign_acc": _med_iqr(ms_accs),
            "diff_model_minus_ms": _med_iqr(diffs),
            "model_wins_vs_ms": sum(1 for d in diffs if d > 0.0),
            "model_losses_vs_ms": sum(1 for d in diffs if d < 0.0),
            "ties_vs_ms": sum(1 for d in diffs if d == 0.0),
            "wilcoxon_vs_ms_p": p_tot,
            "resid_sign_acc": _med_iqr(res_accs),
            "resid_above_50_wins": sum(1 for d in res_minus_half if d > 0.0),
            "resid_below_50_losses": sum(1 for d in res_minus_half if d < 0.0),
            "wilcoxon_resid_vs_50_p": p_res,
        }
        if p_tot is not None:
            p_tot_list.append(float(p_tot))
            p_tot_keys.append(sub)
        if p_res is not None:
            p_res_list.append(float(p_res))
            p_res_keys.append(sub)

    if p_tot_list:
        for k, q in zip(p_tot_keys, bh_fdr(p_tot_list), strict=True):
            summary[k]["wilcoxon_vs_ms_q_bh"] = float(q)
    if p_res_list:
        for k, q in zip(p_res_keys, bh_fdr(p_res_list), strict=True):
            summary[k]["wilcoxon_resid_vs_50_q_bh"] = float(q)

    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Precision direccional en genes nombrados por CellGemma (RISK §17).")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--truth-bulk", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=TOP_K)
    p.add_argument("--dataset", default="k562", help="dataset del decoder y de las celulas control")
    p.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="fichero local de celulas control (p. ej. shared_data/hepg2_controls_sample.json); "
        "por defecto se baja controls_sample.json del hub",
    )
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_bulk_truth

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8"))

    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load)["precision"]
    crudas = replicas_por_diana(args.run_dir)
    bulk = read_bulk_truth(args.truth_bulk, wanted=set(crudas))

    st = load_settings()
    controls = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)
    control = cg.load_control_cell(args.dataset, 0, controls, mean_deltas)
    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    md = np.array([float(mean_deltas[g]) for g in control.genes], dtype=float)
    ms_vec = rec.mean_shift_delta(md, control.ctrl_expr)

    per_target: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        freq: Counter[str] = Counter()
        deltas = []
        for f in filas:
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            for g in set(up_t) | set(down_t):
                if g in verdad:
                    freq[g] += 1
            deltas.append(ts.delta_con(up_t, down_t, control, decoder, CONVENCION))

        if not freq:
            continue
        d_mod = np.mean(np.vstack(deltas), axis=0)

        named_all = sorted(
            freq.keys(),
            key=lambda g: (-freq[g], -abs(float(d_mod[gene_to_idx[g]] - ms_vec[gene_to_idx[g]]))),
        )
        named_top = named_all[: args.top_k]

        t_res: dict[str, dict[str, float | int | None]] = {}
        for sub, glist in (("all_named", named_all), ("top50_named", named_top)):
            idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
            y_true = np.array([verdad[g]["delta"] for g in glist], dtype=float)
            y_mod = d_mod[idx]
            y_ms = ms_vec[idx]
            t_res[sub] = {
                "n_genes": len(glist),
                "model_sign_acc": sign_accuracy(y_mod, y_true),
                "ms_sign_acc": sign_accuracy(y_ms, y_true),
                "resid_sign_acc": sign_accuracy(y_mod - y_ms, y_true - y_ms),
            }
        per_target[target] = t_res

    summary = summarize_named_accuracy(per_target)
    report = {
        "preregistration": "RISK §17",
        "precision": prec,
        "dataset": args.dataset,
        "tope": TOPE,
        "convencion": CONVENCION,
        "top_k": args.top_k,
        "summary": summary,
        "by_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for sub, blk in summary.items():
        print(
            f"[{sub}] n={blk['n_targets']} (genes med={blk['n_genes_per_target']['median']:.0f}) | "
            f"sign_acc mod={blk['model_sign_acc']['median']:.4f} vs ms={blk['ms_sign_acc']['median']:.4f} "
            f"wins={blk['model_wins_vs_ms']}/{blk['n_targets']} "
            f"(p={blk['wilcoxon_vs_ms_p']:.4f}, q={blk.get('wilcoxon_vs_ms_q_bh', float('nan')):.4f}) | "
            f"resid_acc={blk['resid_sign_acc']['median']:.4f} "
            f"(>0.5: {blk['resid_above_50_wins']}/{blk['n_targets']}, "
            f"p={blk['wilcoxon_resid_vs_50_p']:.4f}, q={blk.get('wilcoxon_resid_vs_50_q_bh', float('nan')):.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
