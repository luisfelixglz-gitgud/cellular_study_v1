"""Acuerdo entre dos salidas del modelo, con una sola definicion de cada metrica.

Estas cuatro metricas comparan DOS listas de genes del modelo entre si, no
contra la verdad. Se usan para dos preguntas distintas y por eso viven aqui y no
en un script:

- `scripts/calibrate_precision.py`: dos precisiones (NF4 contra bf16) con la
  misma semilla.
- `scripts/replicate_consistency.py`: dos replicas de la misma diana (ruido de
  muestreo a T=0.7) frente a dos replicas de dianas distintas (senal).

Son reproducibilidad, nunca acierto: dos salidas pueden coincidir en el mismo
error. Lo segundo necesita la verdad, y eso es `scripts/normalized_recovery.py`.

Un valor ausente es None, nunca 0.0 ni 1.0 inventados.
"""

from __future__ import annotations

import numpy as np

TOP_K_JACCARD = 100


def sign_agreement(a: dict[str, int], b: dict[str, int]) -> tuple[float | None, int]:
    """Fraccion de genes con el mismo signo entre los MENCIONADOS por ambas
    salidas. None si no se solapan: no se inventa 0.0 ni 1.0."""
    shared = set(a) & set(b)
    if not shared:
        return None, 0
    return sum(a[g] == b[g] for g in shared) / len(shared), len(shared)


def jaccard(a: list[str], b: list[str], k: int = TOP_K_JACCARD) -> float | None:
    sa, sb = set(a[:k]), set(b[:k])
    if not sa and not sb:
        return None
    return len(sa & sb) / len(sa | sb)


def signed_rank_spearman(a: dict[str, float], b: dict[str, float]) -> tuple[float | None, float | None, int]:
    """Spearman del rango con signo sobre los genes compartidos. (rho, p, n)."""
    from scipy import stats

    shared = sorted(set(a) & set(b))
    if len(shared) < 3:
        return None, None, len(shared)
    x = np.array([a[g] for g in shared], dtype=float)
    y = np.array([b[g] for g in shared], dtype=float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None, None, len(shared)  # constante: rho no definido
    res = stats.spearmanr(x, y)
    rho = float(res.statistic) if np.isfinite(res.statistic) else None
    p = float(res.pvalue) if np.isfinite(res.pvalue) else None
    return rho, p, len(shared)


def vector_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    from scipy import stats

    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None, None
    res = stats.spearmanr(x[ok], y[ok])
    return (
        float(res.statistic) if np.isfinite(res.statistic) else None,
        float(res.pvalue) if np.isfinite(res.pvalue) else None,
    )


def as_signed(up: list[str], down: list[str]) -> tuple[dict[str, int], dict[str, float]]:
    """(signo por gen, rango con signo por gen). El rango 0 es el residual mayor,
    asi que se invierte: peso = signo * (n - rango)."""
    signs = {g: 1 for g in up} | {g: -1 for g in down}
    weights: dict[str, float] = {}
    for sign, genes in ((1.0, up), (-1.0, down)):
        n = len(genes)
        for rank, g in enumerate(genes):
            weights[g] = sign * float(n - rank)
    return signs, weights
