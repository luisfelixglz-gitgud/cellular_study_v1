"""Estratificacion por fuerza de perturbacion (`delta_l2`) sobre n=61 (RISK §21).

Divide las 61 dianas de `holdout_k562_oficial` por la mediana de `delta_l2`
(`lower_half` vs `upper_half`) y evalua en cada estrato las 4 metricas ya
medidas (sin `scipy`):
1. Margen de Pearson delta (`confirmacion_tope400.json`).
2. Modulo `mito` residual (`module_response_eval_bf16.json`).
3. `top50_named` exactitud direccional vs `mean-shift` (`named_genes_accuracy_bf16.json`).
4. `top50_named` `flip_precision` vs 0.50 (`sign_flip_eval_bf16.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from scripts.effect_strength_margin import load_effect_strengths  # noqa: E402

DEFAULT_PERMUTATIONS = 10_000
DEFAULT_SEED = 0


def _med(vals: Sequence[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def _spearman_perm(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[float | None, float | None]:
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    if xa.size < 3:
        return None, None
    obs = rec.spearman(xa, ya).value
    if obs is None or not math.isfinite(obs):
        return None, None
    rng = np.random.default_rng(seed)
    abs_obs = abs(obs)
    ge = 0
    for _ in range(n_permutations):
        pv = rec.spearman(xa, rng.permutation(ya)).value
        if pv is not None and abs(pv) >= abs_obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_permutations + 1))


def stratify_metrics(
    strengths: Mapping[str, float],
    margins: Mapping[str, float],
    mito_by_target: Mapping[str, Mapping[str, Any]],
    named_by_target: Mapping[str, Mapping[str, Any]],
    flips_top50: Mapping[str, Mapping[str, Any]],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Divide por mediana de `delta_l2` y resume las 4 metricas en cada estrato."""
    targets = sorted(set(strengths) & set(margins))
    med_l2 = float(np.median([strengths[t] for t in targets]))
    strata = {
        "lower_half": [t for t in targets if strengths[t] <= med_l2],
        "upper_half": [t for t in targets if strengths[t] > med_l2],
    }

    out_strata: dict[str, Any] = {}
    for sname, tlist in strata.items():
        m_vals = [float(margins[t]) for t in tlist]
        w_m = rec.wilcoxon_signed_rank(m_vals)

        pr, tr = [], []
        for t in tlist:
            row = mito_by_target.get(t, {}).get("mito", {})
            if row.get("pred_resid_score") is not None and row.get("true_resid_score") is not None:
                pr.append(float(row["pred_resid_score"]))
                tr.append(float(row["true_resid_score"]))
        mito_rho, mito_p = _spearman_perm(pr, tr, n_permutations=n_permutations, seed=seed)

        t50_mod, t50_ms, t50_diff = [], [], []
        for t in tlist:
            row = named_by_target.get(t, {}).get("top50_named", {})
            if row.get("model_sign_acc") is not None and row.get("ms_sign_acc") is not None:
                a, b = float(row["model_sign_acc"]), float(row["ms_sign_acc"])
                t50_mod.append(a)
                t50_ms.append(b)
                t50_diff.append(a - b)
        w_t50 = rec.wilcoxon_signed_rank(t50_diff)

        fp_vals, fp_diff = [], []
        for t in tlist:
            row = flips_top50.get(t, {})
            if row.get("flip_precision") is not None:
                fp = float(row["flip_precision"])
                fp_vals.append(fp)
                fp_diff.append(fp - 0.5)
        w_fp = rec.wilcoxon_signed_rank(fp_diff)

        out_strata[sname] = {
            "n": len(tlist),
            "delta_l2_min": float(min(strengths[t] for t in tlist)),
            "delta_l2_max": float(max(strengths[t] for t in tlist)),
            "pearson_margin": {
                "median": _med(m_vals),
                "wins": sum(1 for v in m_vals if v > 0.0),
                "wilcoxon_p": w_m.get("p"),
            },
            "mito_residual": {
                "n": len(pr),
                "rho": mito_rho,
                "p_perm": mito_p,
            },
            "top50_sign_acc": {
                "n": len(t50_diff),
                "model_median": _med(t50_mod),
                "ms_median": _med(t50_ms),
                "wins": sum(1 for d in t50_diff if d > 0.0),
                "wilcoxon_p": w_t50.get("p"),
            },
            "top50_flip_precision": {
                "n": len(fp_vals),
                "median": _med(fp_vals),
                "wins_above_50": sum(1 for d in fp_diff if d > 0.0),
                "wilcoxon_p": w_fp.get("p"),
            },
        }

    return {
        "preregistration": "RISK §21",
        "delta_l2_median_cutoff": med_l2,
        "strata": out_strata,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Estratificacion por fuerza delta_l2 (RISK §21).")
    p.add_argument("--effect-json", type=Path, required=True)
    p.add_argument("--confirm-json", type=Path, required=True)
    p.add_argument("--module-json", type=Path, required=True)
    p.add_argument("--named-json", type=Path, required=True)
    p.add_argument("--flips-json", type=Path, required=True)
    p.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    strengths = load_effect_strengths(json.loads(args.effect_json.read_text(encoding="utf-8")))
    margins = {
        k.upper(): float(v)
        for k, v in json.loads(args.confirm_json.read_text(encoding="utf-8"))["margenes_por_diana"].items()
    }
    mito_by_t = json.loads(args.module_json.read_text(encoding="utf-8"))["by_target"]
    named_by_t = json.loads(args.named_json.read_text(encoding="utf-8"))["by_target"]
    flips_t50 = json.loads(args.flips_json.read_text(encoding="utf-8"))["by_subset"]["top50_named"]

    report = stratify_metrics(
        strengths,
        margins,
        mito_by_t,
        named_by_t,
        flips_t50,
        n_permutations=args.permutations,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Mediana delta_l2 = {report['delta_l2_median_cutoff']:.3f}")
    for sname, b in report["strata"].items():
        print(
            f"[{sname}] n={b['n']} (delta_l2 {b['delta_l2_min']:.2f}..{b['delta_l2_max']:.2f})\n"
            f"  pearson_margin : med={b['pearson_margin']['median']:+.4f} "
            f"wins={b['pearson_margin']['wins']}/{b['n']} p={b['pearson_margin']['wilcoxon_p']:.4f}\n"
            f"  mito_residual  : rho={b['mito_residual']['rho']:+.4f} p={b['mito_residual']['p_perm']:.4f}\n"
            f"  top50_sign_acc : mod={b['top50_sign_acc']['model_median']:.4f} vs ms={b['top50_sign_acc']['ms_median']:.4f} "
            f"wins={b['top50_sign_acc']['wins']}/{b['top50_sign_acc']['n']} p={b['top50_sign_acc']['wilcoxon_p']:.4f}\n"
            f"  top50_flip_prec: med={b['top50_flip_precision']['median']:.4f} "
            f">0.5={b['top50_flip_precision']['wins_above_50']}/{b['top50_flip_precision']['n']} "
            f"p={b['top50_flip_precision']['wilcoxon_p']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
