"""Evaluacion de inversiones de signo frente a `mean-shift` (RISK §20).

Responde si CellGemma acierta cuando CONTRADICE al promedio generico
(`mean-shift`), en tres subconjuntos (`all_named`, `top50_named` sobre
`holdout_k562_oficial`, y `consensus_3cells` sobre `holdout_k562_cellidx`),
sin `scipy`:

1. `flip_precision`: P(sign(model) == sign(true) | sign(model) != sign(ms)),
   contrastada contra 0.50 con Wilcoxon pareado + BH sobre los 3 subconjuntos.
2. `discordant_recovery`: P(sign(model) == sign(true) | sign(true) != sign(ms)).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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
from scripts.cell_consistency import bh_fdr, equilibrar, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

TOP_K = 50
POR_CELULA = 2


def sign_flip_metrics(
    y_mod: np.ndarray,
    y_ms: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float | int | None]:
    """Calcula `flip_precision` y `discordant_recovery` (devuelve `None` si n=0)."""
    valid = (y_mod != 0.0) & (y_ms != 0.0) & (y_true != 0.0)
    if int(valid.sum()) == 0:
        return {
            "n_valid": 0,
            "n_model_flips": 0,
            "flip_precision": None,
            "n_true_discordant": 0,
            "discordant_recovery": None,
        }
    sm = np.sign(y_mod[valid])
    sms = np.sign(y_ms[valid])
    st = np.sign(y_true[valid])

    model_flips = sm != sms
    n_flips = int(model_flips.sum())
    flip_prec = float(np.mean(sm[model_flips] == st[model_flips])) if n_flips > 0 else None

    true_disc = st != sms
    n_disc = int(true_disc.sum())
    disc_rec = float(np.mean(sm[true_disc] == st[true_disc])) if n_disc > 0 else None

    return {
        "n_valid": int(valid.sum()),
        "n_model_flips": n_flips,
        "flip_precision": flip_prec,
        "n_true_discordant": n_disc,
        "discordant_recovery": disc_rec,
    }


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


def summarize_sign_flips(
    by_subset: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Resume `flip_precision` (vs 0.50 con Wilcoxon + BH) y `discordant_recovery`."""
    summary: dict[str, dict[str, Any]] = {}
    p_list, p_keys = [], []

    for sub, per_target in by_subset.items():
        flips_n, flips_prec, prec_minus_half = [], [], []
        disc_n, disc_rec = [], []
        for t in sorted(per_target):
            row = per_target[t]
            if row.get("n_model_flips") is not None:
                flips_n.append(float(row["n_model_flips"]))
            fp = row.get("flip_precision")
            if fp is not None:
                flips_prec.append(float(fp))
                prec_minus_half.append(float(fp) - 0.5)
            if row.get("n_true_discordant") is not None:
                disc_n.append(float(row["n_true_discordant"]))
            dr = row.get("discordant_recovery")
            if dr is not None:
                disc_rec.append(float(dr))

        w = rec.wilcoxon_signed_rank(prec_minus_half)
        p_val = w.get("p")
        summary[sub] = {
            "n_targets_with_flips": len(flips_prec),
            "n_model_flips_per_target": _med_iqr(flips_n),
            "flip_precision": _med_iqr(flips_prec),
            "flip_precision_above_50_wins": sum(1 for d in prec_minus_half if d > 0.0),
            "flip_precision_below_50_losses": sum(1 for d in prec_minus_half if d < 0.0),
            "wilcoxon_vs_50_p": p_val,
            "n_true_discordant_per_target": _med_iqr(disc_n),
            "discordant_recovery": _med_iqr(disc_rec),
        }
        if p_val is not None:
            p_list.append(float(p_val))
            p_keys.append(sub)

    if p_list:
        for k, q in zip(p_keys, bh_fdr(p_list), strict=True):
            summary[k]["wilcoxon_vs_50_q_bh"] = float(q)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inversiones de signo frente a mean-shift (RISK §20).")
    p.add_argument("--oficial-dir", type=Path, required=True)
    p.add_argument("--cellidx-dir", type=Path, required=True)
    p.add_argument("--truth-bulk", type=Path, required=True)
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

    p_of = rd.assert_homogeneous(sorted(args.oficial_dir.glob("*.json")), _load)["precision"]
    p_ci = rd.assert_homogeneous(sorted(args.cellidx_dir.glob("*.json")), _load)["precision"]
    if p_of != p_ci:
        print(f"FALLO: precisiones distintas ({p_of} vs {p_ci})", file=sys.stderr)
        return 7

    crudas_of = replicas_por_diana(args.oficial_dir)
    crudas_ci = replicas_por_diana(args.cellidx_dir)
    bulk = read_bulk_truth(args.truth_bulk, wanted=set(crudas_of) | set(crudas_ci))

    st = load_settings()
    controls_json = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)

    celdas = sorted({f["celda"] for filas in crudas_ci.values() for f in filas})
    controles = {c: cg.load_control_cell(args.dataset, c, controls_json, mean_deltas) for c in celdas}
    c0 = controles[0]
    gene_to_idx = {g: i for i, g in enumerate(c0.genes)}
    md = np.array([float(mean_deltas[g]) for g in c0.genes], dtype=float)
    shifts = {c: rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in celdas}
    ms_c0 = shifts[0]
    ms_mean = np.mean(np.vstack([shifts[c] for c in celdas]), axis=0)

    by_subset: dict[str, dict[str, dict[str, Any]]] = {
        "all_named": {},
        "top50_named": {},
        "consensus_3cells": {},
    }

    for target, filas in sorted(crudas_of.items()):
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
            deltas.append(ts.delta_con(up_t, down_t, c0, decoder, CONVENCION))
        if not freq:
            continue
        d_mod = np.mean(np.vstack(deltas), axis=0)
        named_all = sorted(
            freq.keys(),
            key=lambda g: (-freq[g], -abs(float(d_mod[gene_to_idx[g]] - ms_c0[gene_to_idx[g]]))),
        )
        for sub, glist in (("all_named", named_all), ("top50_named", named_all[:TOP_K])):
            idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
            y_true = np.array([verdad[g]["delta"] for g in glist], dtype=float)
            by_subset[sub][target] = sign_flip_metrics(d_mod[idx], ms_c0[idx], y_true)

    for target, filas in sorted(crudas_ci.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        eq_filas = equilibrar(filas, POR_CELULA)
        gene_cells: dict[str, set[int]] = defaultdict(set)
        deltas = []
        for f in eq_filas:
            c = f["celda"]
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            for g in set(up_t) | set(down_t):
                if g in verdad:
                    gene_cells[g].add(c)
            deltas.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))
        if not deltas:
            continue
        d_mod = np.mean(np.vstack(deltas), axis=0)
        c3 = sorted(g for g, cs in gene_cells.items() if len(cs) == len(celdas))
        if not c3:
            continue
        idx = np.array([gene_to_idx[g] for g in c3], dtype=int)
        y_true = np.array([verdad[g]["delta"] for g in c3], dtype=float)
        by_subset["consensus_3cells"][target] = sign_flip_metrics(d_mod[idx], ms_mean[idx], y_true)

    summary = summarize_sign_flips(by_subset)
    report = {
        "preregistration": "RISK §20",
        "precision": p_of,
        "dataset": args.dataset,
        "tope": TOPE,
        "convencion": CONVENCION,
        "summary": summary,
        "by_subset": by_subset,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for sub, blk in summary.items():
        print(
            f"[{sub}] n={blk['n_targets_with_flips']} "
            f"(flips med={blk['n_model_flips_per_target']['median']:.0f}) | "
            f"flip_prec={blk['flip_precision']['median']:.4f} "
            f"(>0.5: {blk['flip_precision_above_50_wins']}/{blk['n_targets_with_flips']}, "
            f"p={blk['wilcoxon_vs_50_p']:.4f}, q={blk.get('wilcoxon_vs_50_q_bh', float('nan')):.4f}) | "
            f"disc_rec={blk['discordant_recovery']['median']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
