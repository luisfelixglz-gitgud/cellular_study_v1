"""Efecto de la frase `Source:` oficial (PR 81) en celula 0. CERO GPU.

DESCRIPTIVO Y LECTURA DEBIL (ESTADO_Y_TRASPASO §7.3): compara las replicas de
`cell_idx=0` del lote nuevo (frase `Source:` oficial, M=2 en la lectura
primaria y M=4 en sensibilidad) contra `holdout_k562_oficial` (frase anterior,
M=6). Como M es distinto entre los dos lotes, menor promedio implica mas ruido
en el lote nuevo; cualquier diferencia se interpreta con esa cautela declarada.

Usa la misma convencion de `confirm_truncation.py` y `margin_by_cell.py`
(`TOPE=400`, `CONVENCION="cero_por_lista"`), sin `scipy`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402
from scripts.cell_consistency import replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402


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


def summarize_paired_margins(
    new_margins: Mapping[str, float],
    old_margins: Mapping[str, float],
    *,
    label: str,
) -> dict:
    """Compara margenes pareados `nuevo - anterior` con Wilcoxon de `biolab.recovery`."""
    shared = sorted(set(new_margins) & set(old_margins))
    new_vals = [float(new_margins[t]) for t in shared]
    old_vals = [float(old_margins[t]) for t in shared]
    diffs = [n - o for n, o in zip(new_vals, old_vals, strict=True)]

    new_wins = sum(1 for d in diffs if d > 0.0)
    old_wins = sum(1 for d in diffs if d < 0.0)
    ties = sum(1 for d in diffs if d == 0.0)

    w = rec.wilcoxon_signed_rank(diffs)
    return {
        "label": label,
        "n": len(shared),
        "new_margin": _median_iqr(new_vals),
        "old_margin": _median_iqr(old_vals),
        "diff_new_minus_old": _median_iqr(diffs),
        "new_beats_mean_shift": sum(1 for v in new_vals if v > 0.0),
        "old_beats_mean_shift": sum(1 for v in old_vals if v > 0.0),
        "new_higher_than_old": new_wins,
        "old_higher_than_new": old_wins,
        "ties": ties,
        "wilcoxon_p": w.get("p"),
        "wilcoxon_statistic": w.get("statistic"),
    }


def _margin_for_cell0(
    crudas: Mapping[str, list[dict]],
    bulk,
    control,
    decoder,
    shift_vec: np.ndarray,
    gene_to_idx: Mapping[str, int],
    *,
    max_reps: int | None,
) -> dict[str, float]:
    from biolab import cellgemma as cg

    out: dict[str, float] = {}
    for target, filas in crudas.items():
        if target not in bulk.delta:
            continue
        c0 = [f for f in filas if f["celda"] == 0]
        if max_reps is not None:
            c0 = c0[:max_reps]
        if not c0:
            continue
        verdad = bulk.as_mapping(target)
        comunes = [g for g in control.genes if g in verdad]
        if not comunes:
            continue
        idx = np.array([gene_to_idx[g] for g in comunes])
        y = np.array([verdad[g]["delta"] for g in comunes], dtype=float)
        s_ms = rec.pearson(shift_vec[idx], y).value
        deltas = []
        for f in c0:
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            deltas.append(ts.delta_con(*ts.truncar(up, down, TOPE), control, decoder, CONVENCION))
        d = np.mean(np.vstack(deltas), axis=0)
        s_mod = rec.pearson(d[idx], y).value
        if s_ms is None or s_mod is None:
            continue
        out[target] = float(s_mod - s_ms)
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compara celula 0 del lote nuevo (Source: oficial) vs lote oficial anterior."
    )
    p.add_argument("--new-dir", type=Path, required=True, help="Directorio del lote nuevo (cellidx).")
    p.add_argument("--old-dir", type=Path, required=True, help="Directorio de holdout_k562_oficial.")
    p.add_argument("--truth-bulk", type=Path, required=True, help="Ruta a K562_gwps_raw_bulk_01.h5ad.")
    p.add_argument("--m-new", type=int, default=2, help="Replicas de celula 0 para lectura primaria (default: 2).")
    p.add_argument("--dataset", default="k562", help="dataset del decoder y de las celulas control")
    p.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="fichero local de celulas control (p. ej. shared_data/hepg2_controls_sample.json); "
        "por defecto se baja controls_sample.json del hub",
    )
    p.add_argument("--out", type=Path, required=True, help="Ruta del JSON de salida.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_bulk_truth

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8"))

    p_new = rd.assert_homogeneous(sorted(args.new_dir.glob("*.json")), _load)["precision"]
    p_old = rd.assert_homogeneous(sorted(args.old_dir.glob("*.json")), _load)["precision"]
    if p_new != p_old:
        print(f"FALLO: precisiones distintas ({p_new} vs {p_old})", file=sys.stderr)
        return 7

    crudas_new = replicas_por_diana(args.new_dir)
    crudas_old = replicas_por_diana(args.old_dir)
    wanted = set(crudas_new) & set(crudas_old)
    bulk = read_bulk_truth(args.truth_bulk, wanted=wanted)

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
    shift_vec = rec.mean_shift_delta(md, control.ctrl_expr)

    old_m6 = _margin_for_cell0(crudas_old, bulk, control, decoder, shift_vec, gene_to_idx, max_reps=None)
    new_m2 = _margin_for_cell0(crudas_new, bulk, control, decoder, shift_vec, gene_to_idx, max_reps=args.m_new)
    new_all = _margin_for_cell0(crudas_new, bulk, control, decoder, shift_vec, gene_to_idx, max_reps=None)

    primaria = summarize_paired_margins(new_m2, old_m6, label=f"M={args.m_new}_vs_M=6")
    sensibilidad = summarize_paired_margins(new_all, old_m6, label="M=all_c0_vs_M=6")

    report = {
        "precision": p_new,
        "dataset": args.dataset,
        "tope": TOPE,
        "convencion": CONVENCION,
        "caveat": (
            "Lectura descriptiva y debil (ESTADO_Y_TRASPASO §7.3): el lote nuevo promedia "
            "menos replicas en celula 0 (M=2 primaria, M=4 todas) que holdout_k562_oficial (M=6)."
        ),
        "primaria": primaria,
        "sensibilidad": sensibilidad,
        "by_target": {
            t: {
                "old_m6": old_m6.get(t),
                "new_m_primary": new_m2.get(t),
                "new_m_all": new_all.get(t),
            }
            for t in sorted(wanted)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for block in (primaria, sensibilidad):
        print(
            f"[{block['label']}] n={block['n']} "
            f"new_med={block['new_margin']['median']:+.4f} ({block['new_beats_mean_shift']}/{block['n']}) "
            f"old_med={block['old_margin']['median']:+.4f} ({block['old_beats_mean_shift']}/{block['n']}) "
            f"diff_med={block['diff_new_minus_old']['median']:+.4f} "
            f"wilcoxon_p={block['wilcoxon_p']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
