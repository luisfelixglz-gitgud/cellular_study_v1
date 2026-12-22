"""DEG R^2 (k=20) sobre perfiles absolutos normalizados a 12.142 + log1p.

Metrica secundaria del informe de CellGemma (Tabla M.2, casilla 3: 0.948
CellGemma frente a 0.924 mean-shift). Se calcula sobre PERFILES ABSOLUTOS de
expresion en la escala del informe (`log1p(x / sum(x) * 12142)`), NO sobre
deltas:

- `x_ctrl`: media de las filas non-targeting del pseudobulk en `log1p`.
- `y_true_abs`: media de las filas de la diana en `log1p` (`x_ctrl + delta_true`).
- `y_model_abs`: `x_ctrl + delta_model`.
- `y_ms_abs`: `x_ctrl + delta_mean_shift`.
- Seleccion de DEGs: top-k genes compartidos por `|y_true_abs - x_ctrl|`.
  (Sustitucion declarada: el pseudobulk no trae `p_adj`, por lo que se usa
  top-k por magnitud en lugar de Wilcoxon FDR < 0.05.)

No modifica `biolab/recovery.py` ni `biolab/truth_bulk.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab.recovery import REPORT_DEPTH  # noqa: E402
from biolab.truth_bulk import NON_TARGETING, TruthBulkError, parse_symbol  # noqa: E402

DEFAULT_K = 20
REPORT_BENCHMARK = {
    "cellgemma_deg_r2_k20": 0.948,
    "mean_shift_deg_r2_k20": 0.924,
    "setting": "unseen_pert_in_seen_cell_line (Table M.2, cell 3)",
}


@dataclass(frozen=True)
class BulkAbsoluteProfiles:
    """Perfiles absolutos de control y por diana en escala `log1p(12142)`."""

    genes: tuple[str, ...]
    control: np.ndarray
    target_abs: dict[str, np.ndarray]
    n_control_rows: int
    depth: float


def read_bulk_absolute_profiles(
    path: Path,
    wanted: set[str] | None = None,
    *,
    depth: float = REPORT_DEPTH,
    core_control_only: bool = False,
) -> BulkAbsoluteProfiles:
    """Lee el pseudobulk `.h5ad` y devuelve `x_ctrl` y `y_true_abs` por diana."""
    import anndata as ad

    adata = ad.read_h5ad(path)
    if "gene_name" not in adata.var:
        raise TruthBulkError(f"{path}: var no trae 'gene_name'; hay {sorted(adata.var.columns)}")
    genes = tuple(str(g).upper() for g in adata.var["gene_name"])

    symbols = np.array([parse_symbol(n) for n in adata.obs_names])
    is_ctrl = symbols == NON_TARGETING.upper()
    if core_control_only:
        if "core_control" not in adata.obs:
            raise TruthBulkError(f"{path}: obs no trae 'core_control'")
        is_ctrl &= np.asarray(adata.obs["core_control"]).astype(bool)
    if not is_ctrl.any():
        raise TruthBulkError(f"{path}: ninguna fila {NON_TARGETING}; sin control no hay perfil")

    x = adata.X
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    if (x < 0).any():
        raise TruthBulkError(f"{path}: X tiene valores negativos; no son cuentas crudas")
    totals = x.sum(axis=1, keepdims=True)
    if not np.all(totals > 0):
        raise TruthBulkError(f"{path}: hay filas con suma cero")
    log_expr = np.log1p(x / totals * float(depth))

    control = log_expr[is_ctrl].mean(axis=0)
    keep = {t.upper() for t in wanted} if wanted is not None else None

    target_abs: dict[str, np.ndarray] = {}
    unique_syms = set(symbols.tolist()) - {NON_TARGETING.upper()}
    for sym in sorted(unique_syms):
        if keep is not None and sym not in keep:
            continue
        idx = symbols == sym
        target_abs[sym] = log_expr[idx].mean(axis=0)

    return BulkAbsoluteProfiles(
        genes=genes,
        control=control,
        target_abs=target_abs,
        n_control_rows=int(is_ctrl.sum()),
        depth=float(depth),
    )


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Coeficiente de determinacion R^2 (`1 - SS_res / SS_tot`).

    Devuelve `None` si hay menos de 2 puntos o `SS_tot == 0` (nunca `0.0`).
    """
    if y_true.size < 2 or y_pred.size != y_true.size:
        return None
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0.0:
        return None
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - ss_res / ss_tot)


def score_target_deg_r2(
    genes: Sequence[str],
    x_ctrl: np.ndarray,
    y_true_abs: np.ndarray,
    pred_delta: Mapping[str, float],
    ms_delta: Mapping[str, float],
    *,
    k: int = DEFAULT_K,
) -> dict:
    """Calcula DEG R^2 (top-k por |y_true_abs - x_ctrl|) sobre perfiles absolutos."""
    if k < 2:
        raise ValueError(f"k debe ser >= 2, recibido {k}")

    shared_idx = [i for i, g in enumerate(genes) if g in pred_delta and g in ms_delta]
    if len(shared_idx) < 2:
        return {
            "n_shared": len(shared_idx),
            "k_used": 0,
            "top_genes": [],
            "model_r2": None,
            "mean_shift_r2": None,
            "margin": None,
        }

    abs_delta = np.abs(y_true_abs[shared_idx] - x_ctrl[shared_idx])
    k_used = min(k, len(shared_idx))
    order = np.argsort(-abs_delta, kind="mergesort")[:k_used]
    top_idx = [shared_idx[int(pos)] for pos in order]
    top_genes = [genes[i] for i in top_idx]

    y_true_k = y_true_abs[top_idx]
    ctrl_k = x_ctrl[top_idx]
    y_model_k = ctrl_k + np.array([float(pred_delta[g]) for g in top_genes], dtype=float)
    y_ms_k = ctrl_k + np.array([float(ms_delta[g]) for g in top_genes], dtype=float)

    model_r2 = r2_score_safe(y_true_k, y_model_k)
    ms_r2 = r2_score_safe(y_true_k, y_ms_k)
    margin = float(model_r2 - ms_r2) if (model_r2 is not None and ms_r2 is not None) else None

    return {
        "n_shared": len(shared_idx),
        "k_used": k_used,
        "top_genes": top_genes,
        "model_r2": model_r2,
        "mean_shift_r2": ms_r2,
        "margin": margin,
    }


def _median_iqr(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    arr = np.asarray(values, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def summarize_deg_r2(by_target: Mapping[str, Mapping]) -> dict:
    """Resumen no parametrico (mediana, IQR, wins, Wilcoxon) sobre todas las dianas."""
    model_vals = [float(r["model_r2"]) for r in by_target.values() if r.get("model_r2") is not None]
    ms_vals = [float(r["mean_shift_r2"]) for r in by_target.values() if r.get("mean_shift_r2") is not None]
    margins = [float(r["margin"]) for r in by_target.values() if r.get("margin") is not None]

    wins = sum(1 for m in margins if m > 0.0)
    losses = sum(1 for m in margins if m < 0.0)
    ties = sum(1 for m in margins if m == 0.0)

    wilcoxon_p: float | None = None
    non_zero = [m for m in margins if m != 0.0]
    if len(non_zero) >= 2:
        _, pval = stats.wilcoxon(non_zero)
        wilcoxon_p = float(pval)

    return {
        "n_targets": len(by_target),
        "n_scored": len(margins),
        "model_r2": _median_iqr(model_vals),
        "mean_shift_r2": _median_iqr(ms_vals),
        "margin": _median_iqr(margins),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wilcoxon_p": wilcoxon_p,
        "benchmark_reference": REPORT_BENCHMARK,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DEG R^2 (k=20) sobre perfiles absolutos normalizados a 12.142 + log1p.")
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directorio con los JSON por diana generados por el lote.",
    )
    p.add_argument(
        "--truth-bulk",
        type=Path,
        required=True,
        help="Ruta al pseudobulk K562_gwps_raw_bulk_01.h5ad.",
    )
    p.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"Numero de DEGs top-|delta| por diana (default: {DEFAULT_K}).",
    )
    p.add_argument(
        "--core-control-only",
        action="store_true",
        help="Restringir el control a filas marcadas con core_control=True.",
    )
    p.add_argument("--dataset", default="k562", help="dataset del decoder y de las celulas control")
    p.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="fichero local de celulas control (p. ej. shared_data/hepg2_controls_sample.json); "
        "por defecto se baja controls_sample.json del hub",
    )
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Ruta del JSON de salida.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from scripts.normalized_recovery import predicted_delta, run_targets

    run_files = sorted(args.run_dir.glob("*.json"))
    if not run_files:
        print(f"ERROR: no hay JSON en {args.run_dir}", file=sys.stderr)
        return 1

    targets = run_targets(run_files)
    bulk = read_bulk_absolute_profiles(
        args.truth_bulk,
        wanted=set(targets),
        depth=REPORT_DEPTH,
        core_control_only=args.core_control_only,
    )

    st = load_settings()
    controls = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)
    control = cg.load_control_cell(args.dataset, 0, controls, mean_deltas)
    md = np.array([float(mean_deltas[g]) for g in control.genes], dtype=float)
    ms_vec = rec.mean_shift_delta(md, control.ctrl_expr)
    ms_delta = dict(zip(control.genes, (float(x) for x in ms_vec), strict=True))

    by_target: dict[str, dict] = {}
    for path in run_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        target = str(data.get("target", path.stem)).upper()
        if target not in bulk.target_abs:
            continue
        texts = [r["text"] for r in data.get("replicates", []) if r.get("text")]
        pred, n_reps = predicted_delta(texts, control, decoder)
        row = score_target_deg_r2(
            bulk.genes,
            bulk.control,
            bulk.target_abs[target],
            pred,
            ms_delta,
            k=args.k,
        )
        row["n_replicates_used"] = n_reps
        by_target[target] = row

    summary = summarize_deg_r2(by_target)
    report = {
        "metric": "deg_r2_absolute_log1p",
        "dataset": args.dataset,
        "k": args.k,
        "depth": bulk.depth,
        "n_control_rows": bulk.n_control_rows,
        "deg_selection_note": ("Top-k genes compartidos por |y_true_abs - x_ctrl| (el pseudobulk no trae p_adj)."),
        "summary": summary,
        "by_target": by_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"DEG R^2 (k={args.k}, n={summary['n_scored']}): "
        f"model median={summary['model_r2']['median']} "
        f"(IQR={summary['model_r2']['iqr']}), "
        f"mean_shift median={summary['mean_shift_r2']['median']}, "
        f"wins={summary['wins']}/{summary['n_scored']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
