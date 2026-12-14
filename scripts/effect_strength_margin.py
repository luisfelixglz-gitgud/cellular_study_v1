"""Spearman entre fuerza del delta verdadero (`delta_l2`) y margen del modelo.

Usa `biolab.recovery.spearman` sin `scipy` y calcula el p-valor bilateral por
permutacion con semilla fija (`(ge + 1) / (n_perm + 1)`).

Reproduce el resultado medido sobre las 61 dianas del lote oficial:
`rho = +0.2813`, `p ≈ 0.0305` (10.000 permutaciones, semilla 0).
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402

DEFAULT_PERMUTATIONS = 10_000
DEFAULT_SEED = 0


def load_effect_strengths(
    effect_report: Mapping[str, Any],
    *,
    field: str = "delta_l2",
) -> dict[str, float]:
    """Extrae `{TARGET: delta_l2}` desde `detalle` de `effect_targets_*.json`."""
    detalle = effect_report.get("detalle")
    if not isinstance(detalle, list) or not detalle:
        raise ValueError("El informe de efecto no contiene una lista 'detalle' valida")
    out: dict[str, float] = {}
    for row in detalle:
        if not isinstance(row, dict) or "target" not in row:
            continue
        val = row.get(field)
        if val is None:
            continue
        val_f = float(val)
        if math.isfinite(val_f):
            out[str(row["target"]).strip().upper()] = val_f
    return out


def load_margins(margin_report: Mapping[str, Any]) -> dict[str, float]:
    """Extrae `{TARGET: margin}` desde `margenes_por_diana` o `by_target`."""
    margenes = margin_report.get("margenes_por_diana")
    if isinstance(margenes, dict) and margenes:
        out: dict[str, float] = {}
        for target, val in margenes.items():
            if val is None:
                continue
            val_f = float(val)
            if math.isfinite(val_f):
                out[str(target).strip().upper()] = val_f
        return out

    by_target = margin_report.get("by_target")
    if isinstance(by_target, dict) and by_target:
        out = {}
        for target, row in by_target.items():
            if not isinstance(row, dict) or "pearson_delta" not in row:
                continue
            pd_block = row["pearson_delta"]
            mod = pd_block.get("model")
            ms = pd_block.get("mean_shift")
            if mod is None or ms is None:
                continue
            diff = float(mod) - float(ms)
            if math.isfinite(diff):
                out[str(target).strip().upper()] = diff
        return out

    raise ValueError("El informe de margenes no contiene 'margenes_por_diana' ni 'by_target' validos")


def spearman_permutation(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int | None]:
    """Spearman bilateral via `biolab.recovery.spearman` + p por permutacion."""
    if xs.size != ys.size:
        raise ValueError(f"Longitudes distintas: {xs.size} != {ys.size}")
    if xs.size < 3:
        return {
            "n": int(xs.size),
            "rho": None,
            "p_permutation": None,
            "n_permutations": n_permutations,
            "seed": seed,
        }
    obs = rec.spearman(xs, ys).value
    if obs is None or not math.isfinite(obs):
        return {
            "n": int(xs.size),
            "rho": None,
            "p_permutation": None,
            "n_permutations": n_permutations,
            "seed": seed,
        }
    rng = np.random.default_rng(seed)
    abs_obs = abs(obs)
    ge = 0
    for _ in range(n_permutations):
        perm_val = rec.spearman(xs, rng.permutation(ys)).value
        if perm_val is not None and abs(perm_val) >= abs_obs:
            ge += 1
    p_val = float((ge + 1) / (n_permutations + 1))
    return {
        "n": int(xs.size),
        "rho": float(obs),
        "p_permutation": p_val,
        "n_permutations": int(n_permutations),
        "seed": int(seed),
    }


def analyze_effect_strength_margin(
    strengths: Mapping[str, float],
    margins: Mapping[str, float],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Cruza `delta_l2` con margenes por diana y calcula Spearman + permutacion."""
    shared = sorted(set(strengths) & set(margins))
    missing = sorted(set(margins) - set(strengths))
    xs = np.array([strengths[t] for t in shared], dtype=float)
    ys = np.array([margins[t] for t in shared], dtype=float)
    stats_out = spearman_permutation(xs, ys, n_permutations=n_permutations, seed=seed)

    by_target = {
        t: {
            "delta_l2": strengths.get(t),
            "margin": margins[t],
            "model_wins": margins[t] > 0.0,
        }
        for t in sorted(margins)
    }
    return {
        "summary": {
            "n_targets": len(margins),
            "n_matched": len(shared),
            "missing_in_effect": missing,
            **stats_out,
        },
        "by_target": by_target,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Spearman de fuerza del delta verdadero (delta_l2) contra margen del modelo."
    )
    p.add_argument(
        "--effect-json",
        type=Path,
        required=True,
        help="Ruta a effect_targets_oficial.json (con clave 'detalle').",
    )
    p.add_argument(
        "--margins-json",
        type=Path,
        required=True,
        help="Ruta a confirmacion_tope400.json (margenes_por_diana) o normalized_recovery.json.",
    )
    p.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help=f"Numero de permutaciones (default: {DEFAULT_PERMUTATIONS}).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla fija para permutaciones (default: {DEFAULT_SEED}).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Ruta opcional para guardar el informe JSON.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    eff_data = json.loads(args.effect_json.read_text(encoding="utf-8"))
    mar_data = json.loads(args.margins_json.read_text(encoding="utf-8"))

    strengths = load_effect_strengths(eff_data)
    margins = load_margins(mar_data)
    report = analyze_effect_strength_margin(
        strengths,
        margins,
        n_permutations=args.permutations,
        seed=args.seed,
    )

    s = report["summary"]
    print(
        f"Spearman(delta_l2, margen): n={s['n_matched']}/{s['n_targets']} "
        f"rho={s['rho']} p_perm={s['p_permutation']} "
        f"(perms={s['n_permutations']}, seed={s['seed']})"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
