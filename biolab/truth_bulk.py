"""Verdad genome-wide de K562 a partir del pseudobulk de Replogle 2022.

`K562_gwps_raw_bulk_01.h5ad` (figshare 20029387) trae 11.258 perturbaciones x
8.248 genes medidos. Cubre las 20 dianas del piloto y 93 de las 96 retenidas,
que es lo que la tabla de DE de la libreria esencial no hacia (3 de 20, RISK
4q). No es el archivo exacto que uso el benchmark, asi que la comparacion con
los numeros publicados es APROXIMADA y el informe de salida lo dice.

Formato, medido el 2026-12-12 [repo]:

- El indice de `obs` es `<id>_<GEN>_<P1|P1P2>_<ENSG>`, con varias filas por gen
  (promotores distintos). Los controles son `<id>_non-targeting_non-targeting_
  non-targeting`, 514 de ellos marcados con `core_control`.
- `var` trae `gene_name`.
- `UMI_count_unfiltered` ronda 11.600-12.300 por fila, muy cerca de la
  profundidad de 12.142 a la que el informe normaliza Nadig & Replogle
  [paper M.2.2, Tabla M.4].

Decisiones de lectura, para que esten en un sitio y no repartidas:

1. Cada fila se normaliza a `REPORT_DEPTH` y se le aplica `log1p`, que es la
   escala del informe. Normalizar es necesario aunque las sumas se parezcan:
   un 5 % de diferencia de profundidad mueve el delta de los genes bajos.
2. El control es la MEDIA de las filas non-targeting ya en log1p, que es lo que
   define `x_ctrl` [paper Ec. M.3]. No la log1p de la media.
3. Con varias filas para una misma diana, el delta se calcula por fila y se
   promedian los deltas. Promediar las expresiones primero mezclaria dos
   perturbaciones distintas en un perfil que no existe.
4. Este archivo NO trae p ajustado, asi que el conjunto de DEG significativos
   de la metrica del informe (FDR < 0.05, Wilcoxon) no se puede reproducir. Lo
   que se puede es un conjunto por magnitud, y entonces la metrica se llama
   otra cosa: la decide quien la use, no este modulo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biolab.recovery import REPORT_DEPTH

NON_TARGETING = "non-targeting"
# Columna de obs con el p del test de energia de Replogle 2022, que mide si la
# perturbacion tiene ALGUN efecto transcripcional. Es lo mas cercano que trae el
# archivo al filtro del benchmark (Score >= 3.7 de Wilcoxon, [paper Tabla A.3]),
# que nosotros no aplicamos: no es la misma cantidad y se declara como proxy.
EFFECT_P_COL = "energy_test_p_value"


class TruthBulkError(RuntimeError):
    """El h5ad no es el que este lector sabe leer."""


@dataclass(frozen=True)
class BulkTruth:
    """Deltas de la verdad por diana, en la escala del informe."""

    genes: tuple[str, ...]
    delta: dict[str, np.ndarray]
    n_rows: dict[str, int]
    effect_p: dict[str, float]
    n_control_rows: int
    depth: float
    core_control_only: bool

    def as_mapping(self, target: str) -> dict[str, dict]:
        """`{gen: {"delta": x}}`, la forma que consume el calculo de metricas."""
        return {g: {"delta": float(v)} for g, v in zip(self.genes, self.delta[target], strict=True)}


def parse_symbol(name: str) -> str:
    """Simbolo del gen diana desde el indice `<id>_<GEN>_<promotor>_<ENSG>`."""
    parts = str(name).split("_")
    return parts[1].upper() if len(parts) >= 2 else str(name).upper()


def read_bulk_truth(
    path: Path,
    wanted: set[str] | None = None,
    *,
    depth: float = REPORT_DEPTH,
    core_control_only: bool = False,
) -> BulkTruth:
    """Lee el h5ad y devuelve el delta por diana. Falla ruidosamente si no cuadra."""
    import anndata as ad

    adata = ad.read_h5ad(path)
    if "gene_name" not in adata.var:
        raise TruthBulkError(f"{path}: var no trae 'gene_name'; hay {sorted(adata.var.columns)}")
    genes = tuple(str(g).upper() for g in adata.var["gene_name"])

    symbols = np.array([parse_symbol(n) for n in adata.obs_names])
    es_control = symbols == NON_TARGETING.upper()
    if core_control_only:
        if "core_control" not in adata.obs:
            raise TruthBulkError(f"{path}: obs no trae 'core_control'")
        es_control &= np.asarray(adata.obs["core_control"]).astype(bool)
    if not es_control.any():
        raise TruthBulkError(f"{path}: ninguna fila {NON_TARGETING}; sin control no hay delta")

    x = adata.X
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    if (x < 0).any():
        raise TruthBulkError(
            f"{path}: X tiene valores negativos, asi que no son cuentas. "
            "Este lector normaliza y aplica log1p: con un perfil z-scored o ya en delta, "
            "la escala del informe no se puede reconstruir."
        )
    totales = x.sum(axis=1, keepdims=True)
    if not np.all(totales > 0):
        raise TruthBulkError(f"{path}: hay filas con suma cero")
    log_expr = np.log1p(x / totales * float(depth))

    control = log_expr[es_control].mean(axis=0)
    p_efecto = None
    if EFFECT_P_COL in adata.obs:
        p_efecto = np.asarray(adata.obs[EFFECT_P_COL], dtype=float)

    delta, n_rows, effect_p = {}, {}, {}
    for símbolo in sorted(set(symbols[~es_control])):
        if wanted is not None and símbolo not in wanted:
            continue
        filas = log_expr[symbols == símbolo]
        delta[símbolo] = (filas - control).mean(axis=0)
        n_rows[símbolo] = int(filas.shape[0])
        if p_efecto is not None:
            # Con varios promotores basta que UNO muestre efecto: el otro puede
            # no reprimir, y eso es ruido de sgRNA, no ausencia de biologia.
            ps = p_efecto[symbols == símbolo]
            ps = ps[np.isfinite(ps)]
            if ps.size:
                effect_p[símbolo] = float(ps.min())
    return BulkTruth(
        genes=genes,
        delta=delta,
        n_rows=n_rows,
        effect_p=effect_p,
        n_control_rows=int(es_control.sum()),
        depth=float(depth),
        core_control_only=core_control_only,
    )
