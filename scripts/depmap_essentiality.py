"""Cruce de dianas retenidas con esencialidad en K562 (DepMap CRISPRGeneEffect.csv).

Contrasta si las dianas donde CellGemma pierde frente al prior (margen negativo en
Pearson delta) corresponden a genes esenciales en K562 (donde el delta verdadero
puede estar contaminado por perdida de viabilidad / muerte celular; cf. [paper M.4.1]).

Entradas:
  - `--depmap-csv`: `CRISPRGeneEffect.csv` del release publico de DepMap (Broad).
    Formato estandar: primera columna `ModelID` (K562 = `ACH-000551`) y columnas
    de genes `"SYMBOL (ENTREZ_ID)"` o `"SYMBOL"`.
  - `--recovery-json`: informe JSON producido por `scripts/normalized_recovery.py`
    (con `by_target[gene]["pearson_delta"]["model" | "mean_shift"]`).

Salidas:
  - JSON en `--out` con `gene_effect` por diana, lista de ausentes (nunca se
    imputa 0.0), correlacion de Spearman(gene_effect, margen Pearson delta) y
    comparacion no parametrica (mediana, IQR, Mann-Whitney U) entre victorias y
    derrotas del modelo.

Uso:
    uv run python scripts/depmap_essentiality.py \
        --depmap-csv data/depmap/CRISPRGeneEffect.csv \
        --recovery-json data/reports/normalized_recovery.json \
        --out data/reports/depmap_essentiality.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Identificador oficial de K562 en Broad DepMap (Cell Model Passports / DepMap Model.csv).
DEFAULT_K562_MODEL_ID = "ACH-000551"
# Umbral de referencia Chronos de DepMap para dependencia/esencialidad moderada-fuerte
# (0 = no esencial, -1 = mediana de esenciales comunes). Solo etiqueta descriptiva.
CHRONOS_ESSENTIAL_CUTOFF = -0.5


def _parse_gene_symbol(col_name: str) -> str:
    """Extrae el simbolo HGNC de `'MYC (4609)'` o `'MYC'`."""
    s = col_name.strip()
    if " (" in s and s.endswith(")"):
        s = s.split(" (", 1)[0].strip()
    return s.upper()


def load_depmap_gene_effects(csv_path: Path, model_id: str = DEFAULT_K562_MODEL_ID) -> dict[str, float]:
    """Lee la fila de `model_id` en `CRISPRGeneEffect.csv` -> `{SYMBOL: score}`."""
    target_id = model_id.strip().upper()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"CSV DepMap vacio: {csv_path}") from exc
        if len(header) < 2:
            raise ValueError(f"CSV DepMap sin columnas de genes: {csv_path}")
        symbols = [_parse_gene_symbol(c) for c in header[1:]]

        for row in reader:
            if not row:
                continue
            if row[0].strip().upper() != target_id:
                continue
            effects: dict[str, float] = {}
            for sym, raw in zip(symbols, row[1:], strict=False):
                val_str = raw.strip()
                if not sym or not val_str:
                    continue
                try:
                    val = float(val_str)
                except ValueError:
                    continue
                if math.isfinite(val):
                    effects[sym] = val
            return effects

    raise KeyError(f"ModelID {model_id!r} no encontrado en {csv_path}")


def extract_pearson_margins(
    recovery_report: dict[str, Any],
) -> dict[str, dict[str, float | None]]:
    """Extrae `{SYMBOL: {model, mean_shift, margin}}` desde `by_target` o `margenes_por_diana`."""
    by_target = recovery_report.get("by_target")
    if isinstance(by_target, dict) and by_target:
        out: dict[str, dict[str, float | None]] = {}
        for target, row in by_target.items():
            if not isinstance(row, dict) or "pearson_delta" not in row:
                continue
            pd_block = row["pearson_delta"]
            mod = pd_block.get("model")
            ms = pd_block.get("mean_shift")
            if mod is None or ms is None:
                continue
            mod_f, ms_f = float(mod), float(ms)
            if not (math.isfinite(mod_f) and math.isfinite(ms_f)):
                continue
            out[target.strip().upper()] = {
                "model": mod_f,
                "mean_shift": ms_f,
                "margin": mod_f - ms_f,
            }
        return out

    margenes = recovery_report.get("margenes_por_diana")
    if isinstance(margenes, dict) and margenes:
        out = {}
        for target, val in margenes.items():
            if val is None:
                continue
            val_f = float(val)
            if not math.isfinite(val_f):
                continue
            out[target.strip().upper()] = {
                "model": None,
                "mean_shift": None,
                "margin": val_f,
            }
        return out

    raise ValueError("El informe no contiene un diccionario valido 'by_target' ni 'margenes_por_diana'")


def _med_iqr(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "iqr": None}
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": len(vals), "median": float(med), "iqr": float(q75 - q25)}


def analyze_essentiality(
    margins: dict[str, dict[str, float]],
    depmap_effects: dict[str, float],
    *,
    model_id: str = DEFAULT_K562_MODEL_ID,
) -> dict[str, Any]:
    """Cruza margenes de Pearson delta con scores DepMap y calcula Spearman y Mann-Whitney."""
    per_target: dict[str, dict[str, Any]] = {}
    matched_ge: list[float] = []
    matched_margin: list[float] = []
    wins_ge: list[float] = []
    losses_ge: list[float] = []
    missing: list[str] = []

    for sym in sorted(margins):
        m = margins[sym]
        ge = depmap_effects.get(sym)
        if ge is None:
            missing.append(sym)
            per_target[sym] = {
                "gene_effect": None,
                "is_essential_chronos": None,
                "pearson_delta_model": m["model"],
                "pearson_delta_mean_shift": m["mean_shift"],
                "pearson_delta_margin": m["margin"],
                "model_wins": m["margin"] > 0.0,
            }
            continue
        matched_ge.append(ge)
        matched_margin.append(m["margin"])
        if m["margin"] > 0.0:
            wins_ge.append(ge)
        elif m["margin"] < 0.0:
            losses_ge.append(ge)
        per_target[sym] = {
            "gene_effect": ge,
            "is_essential_chronos": ge <= CHRONOS_ESSENTIAL_CUTOFF,
            "pearson_delta_model": m["model"],
            "pearson_delta_mean_shift": m["mean_shift"],
            "pearson_delta_margin": m["margin"],
            "model_wins": m["margin"] > 0.0,
        }

    spearman_rho: float | None = None
    spearman_p: float | None = None
    if len(matched_ge) >= 3:
        res = spearmanr(matched_ge, matched_margin)
        if math.isfinite(float(res.statistic)) and math.isfinite(float(res.pvalue)):
            spearman_rho = float(res.statistic)
            spearman_p = float(res.pvalue)

    mw_p: float | None = None
    if wins_ge and losses_ge:
        mw = mannwhitneyu(losses_ge, wins_ge, alternative="two-sided")
        if math.isfinite(float(mw.pvalue)):
            mw_p = float(mw.pvalue)

    return {
        "model_id": model_id,
        "chronos_essential_cutoff": CHRONOS_ESSENTIAL_CUTOFF,
        "summary": {
            "n_targets": len(margins),
            "n_matched_depmap": len(matched_ge),
            "missing_in_depmap": missing,
            "spearman_gene_effect_vs_margin": {
                "rho": spearman_rho,
                "p_two_sided": spearman_p,
            },
            "gene_effect_wins": _med_iqr(wins_ge),
            "gene_effect_losses": _med_iqr(losses_ge),
            "mannwhitney_losses_vs_wins_p": mw_p,
        },
        "by_target": per_target,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cruza margenes de Pearson delta con esencialidad DepMap en K562.")
    ap.add_argument("--depmap-csv", type=Path, required=True, help="Ruta a CRISPRGeneEffect.csv de DepMap")
    ap.add_argument("--recovery-json", type=Path, required=True, help="Informe JSON de scripts/normalized_recovery.py")
    ap.add_argument("--model-id", default=DEFAULT_K562_MODEL_ID, help="ModelID de DepMap (def. ACH-000551 = K562)")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "data" / "reports" / "depmap_essentiality.json",
        help="Ruta de salida del JSON",
    )
    args = ap.parse_args(argv)

    recovery_report = json.loads(args.recovery_json.read_text(encoding="utf-8"))
    margins = extract_pearson_margins(recovery_report)
    depmap_effects = load_depmap_gene_effects(args.depmap_csv, model_id=args.model_id)
    result = analyze_essentiality(margins, depmap_effects, model_id=args.model_id)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    s = result["summary"]
    sp = s["spearman_gene_effect_vs_margin"]
    print(f"DepMap {args.model_id}: {s['n_matched_depmap']}/{s['n_targets']} dianas cruzadas")
    if s["missing_in_depmap"]:
        print(f"Ausentes en DepMap: {s['missing_in_depmap']}")
    print(f"Spearman(gene_effect, margen Pearson delta): rho={sp['rho']}  p={sp['p_two_sided']}")
    print(
        f"Gene effect victorias: n={s['gene_effect_wins']['n']} med={s['gene_effect_wins']['median']} "
        f"IQR={s['gene_effect_wins']['iqr']}"
    )
    print(
        f"Gene effect derrotas:  n={s['gene_effect_losses']['n']} med={s['gene_effect_losses']['median']} "
        f"IQR={s['gene_effect_losses']['iqr']}"
    )
    print(f"Mann-Whitney (derrotas vs victorias) p={s['mannwhitney_losses_vs_wins_p']}")
    print(f"Informe: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
