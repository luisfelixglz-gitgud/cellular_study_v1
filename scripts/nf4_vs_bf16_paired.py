"""Comparacion pareada bf16 vs NF4 sobre los lotes de celulas (ESTADO_Y_TRASPASO §7.4).

Cierra el ABIERTO 2 de calibracion de precision: compara los margenes por diana
y celula de `margin_by_cell_bf16.json` y `margin_by_cell_nf4.json` (dos
directorios separados, nunca mezclados), exigiendo que compartan `tope`,
`convencion` y `por_celula`.

Calcula por cada celula compartida y para el promedio entre celulas por diana:
- Mediana e IQR de `bf16`, `nf4` y la diferencia pareada `bf16 - nf4`.
- Wilcoxon pareado (`biolab.recovery.wilcoxon_signed_rank`, sin `scipy`) y
  correccion Benjamini-Hochberg (`bh_fdr`) sobre las celulas.
- Spearman (`biolab.recovery.spearman`) entre los margenes `bf16` y `nf4`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from scripts.cell_consistency import bh_fdr  # noqa: E402


def _median_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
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


def _paired_block(bf16_vals: Sequence[float], nf4_vals: Sequence[float]) -> dict[str, Any]:
    diffs = [b - n for b, n in zip(bf16_vals, nf4_vals, strict=True)]
    w = rec.wilcoxon_signed_rank(diffs)
    rho = (
        rec.spearman(np.asarray(bf16_vals, dtype=float), np.asarray(nf4_vals, dtype=float)).value
        if len(bf16_vals) >= 3
        else None
    )
    return {
        "n": len(diffs),
        "bf16_margin": _median_iqr(bf16_vals),
        "nf4_margin": _median_iqr(nf4_vals),
        "diff_bf16_minus_nf4": _median_iqr(diffs),
        "bf16_higher": sum(1 for d in diffs if d > 0.0),
        "nf4_higher": sum(1 for d in diffs if d < 0.0),
        "ties": sum(1 for d in diffs if d == 0.0),
        "wilcoxon_p": w.get("p"),
        "wilcoxon_statistic": w.get("statistic"),
        "spearman_bf16_vs_nf4": float(rho) if rho is not None else None,
    }


def compare_bf16_vs_nf4(
    bf16_report: Mapping[str, Any],
    nf4_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Compara pareadamente dos informes de `margin_by_cell.py` (`bf16` vs `nf4`)."""
    if bf16_report.get("precision") != "bf16" or nf4_report.get("precision") != "nf4":
        raise ValueError(
            f"Precisiones esperadas bf16 y nf4, recibidas "
            f"{bf16_report.get('precision')!r} y {nf4_report.get('precision')!r}"
        )
    for key in ("tope", "convencion", "por_celula"):
        if bf16_report.get(key) != nf4_report.get(key):
            raise ValueError(f"Contratos distintos en {key!r}: {bf16_report.get(key)!r} != {nf4_report.get(key)!r}")

    m_bf = bf16_report.get("margenes_por_diana", {})
    m_nf = nf4_report.get("margenes_por_diana", {})
    shared_targets = sorted(set(m_bf) & set(m_nf))
    cells = sorted(set(bf16_report.get("celdas", [])) & set(nf4_report.get("celdas", [])))

    by_cell: dict[str, dict[str, Any]] = {}
    p_vals: list[float] = []
    p_keys: list[str] = []
    for c in cells:
        ck = str(c)
        b_list, n_list = [], []
        for t in shared_targets:
            bv = m_bf[t].get(ck)
            nv = m_nf[t].get(ck)
            if bv is not None and nv is not None:
                b_list.append(float(bv))
                n_list.append(float(nv))
        block = _paired_block(b_list, n_list)
        by_cell[ck] = block
        if block["wilcoxon_p"] is not None:
            p_vals.append(float(block["wilcoxon_p"]))
            p_keys.append(ck)

    if p_vals:
        q_vals = bh_fdr(p_vals)
        for ck, qv in zip(p_keys, q_vals, strict=True):
            by_cell[ck]["q_bh"] = float(qv)

    mean_b, mean_n = [], []
    for t in shared_targets:
        b_c = [float(m_bf[t][str(c)]) for c in cells if m_bf[t].get(str(c)) is not None]
        n_c = [float(m_nf[t][str(c)]) for c in cells if m_nf[t].get(str(c)) is not None]
        if len(b_c) == len(cells) and len(n_c) == len(cells) and cells:
            mean_b.append(float(np.mean(b_c)))
            mean_n.append(float(np.mean(n_c)))

    return {
        "tope": bf16_report.get("tope"),
        "convencion": bf16_report.get("convencion"),
        "por_celula": bf16_report.get("por_celula"),
        "celdas": cells,
        "n_shared_targets": len(shared_targets),
        "by_cell": by_cell,
        "mean_across_cells": _paired_block(mean_b, mean_n),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Comparacion pareada bf16 vs NF4 sobre informes de margin_by_cell.py.")
    p.add_argument("--bf16-json", type=Path, required=True, help="Ruta a margin_by_cell_bf16.json.")
    p.add_argument("--nf4-json", type=Path, required=True, help="Ruta a margin_by_cell_nf4.json.")
    p.add_argument("--out", type=Path, default=None, help="Ruta opcional del JSON de salida.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bf16_data = json.loads(args.bf16_json.read_text(encoding="utf-8"))
    nf4_data = json.loads(args.nf4_json.read_text(encoding="utf-8"))
    report = compare_bf16_vs_nf4(bf16_data, nf4_data)

    for ck, blk in report["by_cell"].items():
        print(
            f"celula {ck}: n={blk['n']} "
            f"bf16={blk['bf16_margin']['median']:+.4f} nf4={blk['nf4_margin']['median']:+.4f} "
            f"dif={blk['diff_bf16_minus_nf4']['median']:+.4f} "
            f"bf16>{blk['bf16_higher']}/{blk['n']} "
            f"p={blk['wilcoxon_p']:.4f} q={blk.get('q_bh', float('nan')):.4f} "
            f"rho={blk['spearman_bf16_vs_nf4']:.4f}"
        )
    m = report["mean_across_cells"]
    print(
        f"media 3 celulas: n={m['n']} "
        f"bf16={m['bf16_margin']['median']:+.4f} nf4={m['nf4_margin']['median']:+.4f} "
        f"dif={m['diff_bf16_minus_nf4']['median']:+.4f} "
        f"bf16>{m['bf16_higher']}/{m['n']} "
        f"p={m['wilcoxon_p']:.4f} rho={m['spearman_bf16_vs_nf4']:.4f}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
