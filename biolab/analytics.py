"""Analisis estadistico no parametrico del Parquet cientifico.

Reglas (ver CLAUDE.md, seccion 3):

- Lee SOLO `BIOLAB_DATASET_DIR` (def. <repo>/data/solutions). Nunca `data/`
  entero: ahi tambien vive `data/playtest`, y mezclarlo con ciencia es
  exactamente la contaminacion que la regla cero prohibe.
- Por defecto solo filas `is_clean == True` de la `DATASET_VERSION` vigente,
  leida de `biolab.dataset` (no copiada aqui). Analizar filas no limpias exige
  pedirlo (`include_unclean=True`) y queda dicho en el resultado, en el log y en
  el titulo de cada figura.
- Un valor que no se puede estimar es `None`, nunca 0.0 o 1.0 inventados.
- FDR (Benjamini-Hochberg) sobre la familia real de pruebas del informe, no
  sobre un p-valor suelto.

Dos bloques NO dependen del filtro de limpieza, porque lo que miden es
justamente lo que la puerta descarta (ver RISK_ASSESSMENT_AND_MITIGATION.md):

- `pilot_snr`: SNR de todas las filas con `inference_backend == "cellgemma"`.
  Entre las filas limpias la tasa de `snr_median >= 2.0` es 100 % por
  construccion (la puerta descarta las demas), asi que el criterio Go/No-Go se
  mide antes de la puerta. Requiere que el piloto se escriba con
  `filter_clean=false`.
- `rest_turns`: los turnos de descanso siempre son `is_clean=False`
  (`turno_solo_fisiologia`); aqui se cuenta cuantos acaban en colapso.

Necesita el grupo `analytics` (pandas, scipy, matplotlib): `uv sync --locked`
lo instala por defecto; la imagen Docker no.
"""

from __future__ import annotations

import logging
import os
from itertools import combinations
from pathlib import Path
from typing import Any

# MPLBACKEND se lee y se VALIDA al importar matplotlib, asi que un backend
# interactivo puesto por el entorno (Colab fija module://matplotlib_inline...)
# revienta el import antes de que `use()` pueda hacer nada, y con el revienta
# cualquier cosa que importe este modulo, aunque solo quiera `bh_fdr`. Eso
# costo 25 minutos de GPU el 2026-12-12. Se fija ANTES del import; `force=True`
# cubre el caso de que pyplot ya estuviera importado por otro modulo.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib  # noqa: E402

matplotlib.use("Agg", force=True)  # sin pantalla: corre igual en CI, Docker, Colab o por SSH

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy import stats  # noqa: E402

from biolab.config import REPO_ROOT, load_settings  # noqa: E402
from biolab.dataset import DATASET_VERSION  # noqa: E402

log = logging.getLogger(__name__)

SNR_GATE = 2.0  # el mismo corte que is_clean() en biolab/dataset.py
CRITICAL_COLUMNS = ("snr_median", "epistasis_index", "atp_final")
MIN_GROUP = 5  # menos de 5 por grupo: Mann-Whitney sin potencia, no se reporta
UNCLEAN_WARNING = "ANALISIS SOBRE FILAS is_clean=False: no apto para inferencia biologica ni entrenamiento"


class AnalyticsConfigError(RuntimeError):
    """Configuracion que mezclaria ciencia con playtest. Se lanza, no se avisa."""


# ----------------------------------------------------------------- utilidades
def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg. Devuelve q-valores en el orden de entrada."""
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def _finite_or_none(x: float) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def _describe(values: np.ndarray) -> dict[str, Any]:
    """Mediana e IQR; None si no hay datos."""
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": float(med), "q25": float(q25), "q75": float(q75), "iqr": float(q75 - q25)}


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.array([], dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


# ---------------------------------------------------------------------- carga
def load_solutions(root: str | Path | None = None) -> pd.DataFrame:
    """Lee el Parquet cientifico particionado. `root=None` usa BIOLAB_DATASET_DIR.

    Falla si la configuracion solapa ciencia y playtest: leer entonces arrastraria
    filas de playtest al analisis.
    """
    st = load_settings()
    overlap = st.dataset_dirs_overlap()
    if overlap:
        raise AnalyticsConfigError(overlap)
    path = Path(root) if root is not None else st.dataset_dir
    sci, pt = path.resolve(), st.playtest_dataset_dir.resolve()
    if sci.is_relative_to(pt) or pt.is_relative_to(sci):
        raise AnalyticsConfigError(f"{path} solapa con el directorio de playtest ({pt}): mezclaria ciencia y playtest")
    if not path.exists() or not any(path.rglob("*.parquet")):
        return pd.DataFrame()
    df = pq.ParquetDataset(str(path)).read().to_pandas()
    # las columnas de particion y las de diccionario llegan como categorias
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str).where(df[col].notna(), None)
    return df


# --------------------------------------------------------------- informe
def generate_statistical_report(
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    dataset_version: str = DATASET_VERSION,
    include_unclean: bool = False,
) -> dict[str, Any]:
    """Informe no parametrico y figuras headless.

    `output_dir=None` escribe en <repo>/data/reports (ignorado por Git).
    """
    out = Path(output_dir) if output_dir is not None else REPO_ROOT / "data" / "reports"
    df = load_solutions(root)
    report: dict[str, Any] = {
        "dataset_version": dataset_version,
        "include_unclean": include_unclean,
        "warnings": [],
        "figures": [],
    }
    if df.empty:
        return {**report, "status": "empty_dataset", "n_rows": 0}

    df = df[df["dataset_version"] == dataset_version]
    if df.empty:
        return {**report, "status": "no_matching_dataset_version", "n_rows": 0}

    is_clean = df["is_clean"].astype(bool)
    reasons = df.loc[~is_clean, "reject_reason"].fillna("sin_motivo").value_counts()
    report.update(
        n_total_version=int(len(df)),
        n_clean=int(is_clean.sum()),
        reject_reasons={str(k): int(v) for k, v in reasons.items()},
        pilot_snr=_pilot_snr(df),
        rest_turns=_rest_turns(df),
        nonfinite_critical=_nonfinite(df[df["inference_backend"] == "cellgemma"]),
    )

    if include_unclean:
        analyzed = df
        if (~is_clean).any():
            report["warnings"].append(UNCLEAN_WARNING)
            log.warning(UNCLEAN_WARNING)
    else:
        analyzed = df[is_clean]
    report["n_analyzed"] = int(len(analyzed))
    report["operating_on_unclean"] = bool(include_unclean and (~is_clean).any())
    if analyzed.empty:
        return {**report, "status": "no_clean_rows"}

    report["snr"] = _describe(_num(analyzed, "snr_median"))
    report["epistasis_index"] = _describe(_num(analyzed, "epistasis_index"))
    report["tests"] = _hypothesis_tests(analyzed)
    report["figures"] = _figures(analyzed, out, dataset_version, report["operating_on_unclean"])
    report["status"] = "ok"
    return report


def _pilot_snr(df: pd.DataFrame) -> dict[str, Any]:
    """Criterio Go/No-Go 1: SNR ANTES de la puerta, solo procedencia cellgemma."""
    snr = _num(df[df["inference_backend"] == "cellgemma"], "snr_median")
    desc = _describe(snr)
    finite = snr[np.isfinite(snr)]
    desc["pass_rate"] = float(np.mean(finite >= SNR_GATE)) if finite.size else None
    desc["gate"] = SNR_GATE
    return desc


def _rest_turns(df: pd.DataFrame) -> dict[str, Any]:
    """Criterio Go/No-Go 2. Siempre filas no limpias: se dice en la clave."""
    rest = df[df["turn_kind"] == "rest"] if "turn_kind" in df.columns else df.iloc[0:0]
    collapse = rest["homeostatic_collapse"] if "homeostatic_collapse" in rest.columns else pd.Series(dtype=object)
    known = collapse.dropna().astype(bool)
    return {
        "n": int(len(rest)),
        "n_collapse": int(known.sum()),
        "n_unknown": int(len(rest) - len(known)),
        "note": "turnos rest: siempre is_clean=False (turno_solo_fisiologia)",
    }


def _nonfinite(df: pd.DataFrame) -> dict[str, int]:
    """Criterio Go/No-Go 3: NaN/inf en columnas criticas (None cuenta como ausente, no aqui)."""
    out = {}
    for col in CRITICAL_COLUMNS:
        v = _num(df, col)
        present = df[col].notna().to_numpy() if col in df.columns else np.array([], dtype=bool)
        out[col] = int(np.sum(present & ~np.isfinite(v))) if v.size else 0
    return out


def _hypothesis_tests(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Familia de pruebas del informe, con BH-FDR sobre TODA la familia.

    - Mann-Whitney U de `epistasis_index` entre cada par de linajes (cell_type).
      No se usa Wilcoxon de una muestra contra 0: epistasis_index esta en [0, 1)
      por construccion (boss.score_epistasis) y la prueba seria trivial.
    - Spearman `atp_final` ~ `epistasis_index` y `cortisol_axis_mod` ~ `atp_final`.
    """
    tests: list[dict[str, Any]] = []
    if "cell_type" in df.columns:
        groups = {
            str(k): g[np.isfinite(g)]
            for k, g in ((k, _num(sub, "epistasis_index")) for k, sub in df.groupby("cell_type", observed=True))
        }
        for a, b in combinations(sorted(groups), 2):
            x, y = groups[a], groups[b]
            if x.size < MIN_GROUP or y.size < MIN_GROUP:
                continue
            res = stats.mannwhitneyu(x, y, alternative="two-sided")
            tests.append(
                {
                    "test": "mannwhitneyu",
                    "variable": "epistasis_index",
                    "groups": [a, b],
                    "n": [int(x.size), int(y.size)],
                    "statistic": _finite_or_none(res.statistic),
                    "p": _finite_or_none(res.pvalue),
                }
            )
    for xcol, ycol in (("atp_final", "epistasis_index"), ("cortisol_axis_mod", "atp_final")):
        x, y = _num(df, xcol), _num(df, ycol)
        if x.size == 0 or y.size == 0:
            continue
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
            continue  # constante: rho no definido, no se inventa
        res = stats.spearmanr(x[ok], y[ok])
        tests.append(
            {
                "test": "spearman",
                "variable": f"{xcol}~{ycol}",
                "n": int(ok.sum()),
                "statistic": _finite_or_none(res.statistic),
                "p": _finite_or_none(res.pvalue),
            }
        )
    valid = [t for t in tests if t["p"] is not None]
    for t, q in zip(valid, bh_fdr(np.array([t["p"] for t in valid])), strict=True):
        t["q_fdr"] = float(q)
    for t in tests:
        t.setdefault("q_fdr", None)
        t["family_size"] = len(valid)
    return tests


# ------------------------------------------------------------------ figuras
def _figures(df: pd.DataFrame, out: Path, version: str, unclean: bool) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    tag = " [DATOS NO LIMPIOS]" if unclean else f" [v{version}, is_clean]"
    paths: list[str] = []

    snr = _num(df, "snr_median")
    snr = snr[np.isfinite(snr)]
    if snr.size:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(snr, bins=min(20, max(5, snr.size)), color="#2b5c8f", edgecolor="black", alpha=0.85)
        ax.axvline(SNR_GATE, color="#d9534f", linestyle="--", label=f"puerta is_clean (SNR = {SNR_GATE})")
        ax.set_title("snr_median" + tag)
        ax.set_xlabel("snr_median")
        ax.set_ylabel("filas")
        ax.legend()
        fig.tight_layout()
        p = out / "snr_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(str(p))

    atp, epi = _num(df, "atp_final"), _num(df, "epistasis_index")
    if atp.size and epi.size:
        ok = np.isfinite(atp) & np.isfinite(epi)
        if ok.any():
            cort = _num(df, "cortisol_axis_mod")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            if cort.size and np.isfinite(cort[ok]).all():
                sc = ax.scatter(atp[ok], epi[ok], c=cort[ok], cmap="viridis", edgecolors="k", alpha=0.85)
                fig.colorbar(sc, ax=ax, label="cortisol_axis_mod")
            else:
                ax.scatter(atp[ok], epi[ok], color="#2b5c8f", edgecolors="k", alpha=0.85)
            ax.set_title("atp_final vs epistasis_index" + tag)
            ax.set_xlabel("atp_final")
            ax.set_ylabel("epistasis_index")
            fig.tight_layout()
            p = out / "atp_vs_epistasis.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            paths.append(str(p))
    return paths
