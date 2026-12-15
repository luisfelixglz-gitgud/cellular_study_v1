"""Control de confusores en el modulo mitocondrial MT-* (RISK §19).

Evalua si la senal `Spearman(pred_resid_score, true_resid_score) = +0.477` en
`mito` (§16) sobrevive a dos controles prerregistrados (sin `scipy`):

1. Exclusion de dianas mitocondriales directas (`MRPL*`, `MRPS*`, `COX*`,
   `CYCS`, `OPA1`, `ROMO1`, `SLC25A*`, `ATP5*`, `NDUF*`, `UQCR*`, `TIMM*`,
   `TOMM*`) y ribosomales (`RPS*`, `RPL*`).
2. Spearman parcial controlando por esencialidad/viabilidad en DepMap K562
   (`ACH-000551`, `CRISPRGeneEffect.csv`).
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
from scripts.depmap_essentiality import DEFAULT_K562_MODEL_ID, load_depmap_gene_effects  # noqa: E402

MITO_PREFIXES = ("MRPL", "MRPS", "COX", "SLC25A", "ATP5", "NDUF", "UQCR", "TIMM", "TOMM")
MITO_EXACT = frozenset({"CYCS", "OPA1", "ROMO1"})
RIBO_PREFIXES = ("RPS", "RPL")
HGNC_ALIASES = {
    "CD3EAP": "POLR1G",
    "FGFR1OP": "CEP43",
    "VARS": "VARS1",
    "WDR61": "SKIC8",
}
DEFAULT_PERMUTATIONS = 10_000
DEFAULT_SEED = 0


def is_mito_target(symbol: str) -> bool:
    s = symbol.strip().upper()
    return s in MITO_EXACT or any(s.startswith(p) for p in MITO_PREFIXES)


def is_ribo_target(symbol: str) -> bool:
    s = symbol.strip().upper()
    return any(s.startswith(p) for p in RIBO_PREFIXES)


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Rangos promedio (sin scipy) para Spearman parcial."""
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=float)
    sorted_vals = arr[order]
    i = 0
    while i < arr.size:
        j = i + 1
        while j < arr.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_perm(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int | None]:
    if xs.size < 3 or ys.size != xs.size:
        return {"n": int(xs.size), "rho": None, "p_perm": None}
    obs = rec.spearman(xs, ys).value
    if obs is None or not math.isfinite(obs):
        return {"n": int(xs.size), "rho": None, "p_perm": None}
    rng = np.random.default_rng(seed)
    abs_obs = abs(obs)
    ge = 0
    for _ in range(n_permutations):
        pv = rec.spearman(xs, rng.permutation(ys)).value
        if pv is not None and abs(pv) >= abs_obs:
            ge += 1
    return {
        "n": int(xs.size),
        "rho": float(obs),
        "p_perm": float((ge + 1) / (n_permutations + 1)),
    }


def partial_spearman_perm(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int | None]:
    """Spearman parcial de `xs` vs `ys` controlando por `zs` (residualizacion de rangos)."""
    if xs.size < 4 or ys.size != xs.size or zs.size != xs.size:
        return {"n": int(xs.size), "rho_partial": None, "p_perm": None}
    rx = _rankdata(xs)
    ry = _rankdata(ys)
    rz = _rankdata(zs)
    design = np.column_stack([np.ones(rz.size), rz])
    bx, *_ = np.linalg.lstsq(design, rx, rcond=None)
    by, *_ = np.linalg.lstsq(design, ry, rcond=None)
    ex = rx - design @ bx
    ey = ry - design @ by
    if float(np.std(ex)) < 1e-10 or float(np.std(ey)) < 1e-10:
        return {"n": int(xs.size), "rho_partial": None, "p_perm": None}
    obs = rec.pearson(ex, ey).value
    if obs is None or not math.isfinite(obs):
        return {"n": int(xs.size), "rho_partial": None, "p_perm": None}
    rng = np.random.default_rng(seed)
    abs_obs = abs(obs)
    ge = 0
    for _ in range(n_permutations):
        pv = rec.pearson(ex, rng.permutation(ey)).value
        if pv is not None and abs(pv) >= abs_obs:
            ge += 1
    return {
        "n": int(xs.size),
        "rho_partial": float(obs),
        "p_perm": float((ge + 1) / (n_permutations + 1)),
    }


def run_confounder_checks(
    mito_by_target: Mapping[str, Mapping[str, Any]],
    depmap_effects: Mapping[str, float],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Ejecuta los controles 1 y 2 prerregistrados en RISK §19."""
    rows: list[dict[str, Any]] = []
    for target in sorted(mito_by_target):
        m = mito_by_target[target].get("mito", mito_by_target[target])
        pr = m.get("pred_resid_score")
        tr = m.get("true_resid_score")
        if pr is None or tr is None:
            continue
        sym = target.strip().upper()
        ge = depmap_effects.get(sym)
        if ge is None and sym in HGNC_ALIASES:
            ge = depmap_effects.get(HGNC_ALIASES[sym])
        rows.append(
            {
                "target": sym,
                "pred_resid": float(pr),
                "true_resid": float(tr),
                "is_mito": is_mito_target(sym),
                "is_ribo": is_ribo_target(sym),
                "gene_effect": float(ge) if ge is not None else None,
            }
        )

    def _subset_spearman(sub: list[dict[str, Any]]) -> dict[str, Any]:
        xs = np.array([r["pred_resid"] for r in sub], dtype=float)
        ys = np.array([r["true_resid"] for r in sub], dtype=float)
        return _spearman_perm(xs, ys, n_permutations=n_permutations, seed=seed)

    def _subset_partial(sub: list[dict[str, Any]]) -> dict[str, Any]:
        with_ge = [r for r in sub if r["gene_effect"] is not None]
        xs = np.array([r["pred_resid"] for r in with_ge], dtype=float)
        ys = np.array([r["true_resid"] for r in with_ge], dtype=float)
        zs = np.array([r["gene_effect"] for r in with_ge], dtype=float)
        return partial_spearman_perm(xs, ys, zs, n_permutations=n_permutations, seed=seed)

    non_mito = [r for r in rows if not r["is_mito"]]
    non_mito_ribo = [r for r in rows if not r["is_mito"] and not r["is_ribo"]]

    return {
        "preregistration": "RISK §19",
        "excluded_mito_targets": [r["target"] for r in rows if r["is_mito"]],
        "excluded_ribo_targets": [r["target"] for r in rows if r["is_ribo"]],
        "all_targets": _subset_spearman(rows),
        "non_mito": _subset_spearman(non_mito),
        "non_mito_non_ribo": _subset_spearman(non_mito_ribo),
        "partial_depmap_all": _subset_partial(rows),
        "partial_depmap_non_mito": _subset_partial(non_mito),
        "partial_depmap_non_mito_non_ribo": _subset_partial(non_mito_ribo),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Control de confusores en mito MT-* (RISK §19).")
    p.add_argument("--module-json", type=Path, required=True, help="Ruta a module_response_eval_bf16.json.")
    p.add_argument("--depmap", type=Path, required=True, help="Ruta a CRISPRGeneEffect.csv.")
    p.add_argument("--model-id", default=DEFAULT_K562_MODEL_ID)
    p.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    mod_data = json.loads(args.module_json.read_text(encoding="utf-8"))
    depmap = load_depmap_gene_effects(args.depmap, model_id=args.model_id)
    report = run_confounder_checks(
        mod_data["by_target"],
        depmap,
        n_permutations=args.permutations,
        seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Excluidas mito ({len(report['excluded_mito_targets'])}): {report['excluded_mito_targets']}")
    print(f"Excluidas ribo ({len(report['excluded_ribo_targets'])}): {report['excluded_ribo_targets']}")
    for k in ("all_targets", "non_mito", "non_mito_non_ribo"):
        b = report[k]
        print(f"  {k:20s}: n={b['n']} rho={b['rho']:+.4f} p_perm={b['p_perm']:.4f}")
    for k in ("partial_depmap_all", "partial_depmap_non_mito", "partial_depmap_non_mito_non_ribo"):
        b = report[k]
        print(f"  {k:32s}: n={b['n']} rho_partial={b['rho_partial']:+.4f} p_perm={b['p_perm']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
