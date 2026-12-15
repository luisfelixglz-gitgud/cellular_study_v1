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
    # `None` = la del propio fichero, no publicada (lector single-cell). Nunca
    # se rellena con 12.142 por defecto: eso seria afirmar una escala.
    depth: float | None
    core_control_only: bool

    def as_mapping(self, target: str) -> dict[str, dict]:
        """`{gen: {"delta": x}}`, la forma que consume el calculo de metricas.

        Omite valores no finitos (`NaN`/`inf`) para no inventar `0.0` en genes
        ausentes de tablas DE dispersas como Tahoe.
        """
        return {g: {"delta": float(v)} for g, v in zip(self.genes, self.delta[target], strict=True) if np.isfinite(v)}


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


# --------------------------------------------------------------- single-cell
# `nadig24_hepg2_preprocessed.h5ad` y `replogle22_rpe1_preprocessed.h5ad` NO son
# el pseudobulk de arriba: son AnnData single-cell YA normalizados y en log1p,
# con una fila por celula, la diana en `obs["gene"]` y los controles marcados
# "non-targeting" en esa misma columna. En RPE1 los simbolos estan en
# `var_names` y no hay columna `var["gene_name"]`.
#
# Decisiones de lectura, declaradas aqui porque cambian la cantidad medida:
#
# 1. NO se vuelve a normalizar ni a aplicar log1p. Hacerlo sobre datos ya en
#    log1p da una escala que no existe en ningun sitio. El despacho de
#    `read_truth` va por ESTRUCTURA (la columna `obs["gene"]`) y no por el
#    tamano de los valores: un intento anterior separaba los formatos por el
#    maximo de `X` y rechazaba pseudobulks de cuentas pequenas, que son
#    entradas legitimas.
# 2. El operador de agregacion se ELIGE, porque los dos son construibles desde
#    estos ficheros y NO dan lo mismo (desigualdad de Jensen: sobre celulas
#    (0, 4, 2) en log1p, la media da 2.0 y el log1p de la media 3.04):
#
#    - `"mean_of_log"`: media sobre celulas de los valores ya en log1p. Es lo
#      nativo del fichero y lo que coincide con `x_ctrl` = media de log1p
#      [paper Ec. M.3].
#    - `"log_of_mean"`: `log1p(media(expm1(X)))`. `expm1` es el inverso EXACTO de
#      `log1p`, asi que no hacen falta las cuentas crudas.
#
#    Hasta aqui se creia que armonizar con K562 exigia las cuentas crudas, que
#    estos ficheros no traen. NO es asi: `expm1` basta. Lo que sigue sin poder
#    armonizarse es el sentido contrario, porque `K562_gwps_raw_bulk_01.h5ad` ya
#    viene promediado (una fila por perturbacion y promotor, X = media de UMI
#    por celula) y de ahi no se recuperan las celulas.
#
#    CUIDADO con llamar a esto "armonizado" a secas, porque son dos supuestos:
#
#    a) Que `X` sea `log1p` de cuentas normalizadas por profundidad y nada mas
#       despues. Si el fichero lleva reescalado, z-score o seleccion de genes
#       variables encima, `expm1` no devuelve expresion normalizada y el
#       resultado no significa nada. `profundidad_implicita` lo diagnostica.
#    b) Que la profundidad de normalizacion sea la misma que la de K562
#       (12.142). Estos ficheros NO la publican, asi que `"log_of_mean"` es la
#       construccion de K562 **salvo un factor de escala desconocido**, no
#       exactamente la misma. Como `log1p` no es lineal, un factor distinto no
#       se cancela en el delta. En Metodos se dice "aproximadamente armonizado"
#       mientras la profundidad no este comprobada.
#
#    El defecto es `"mean_of_log"` porque es lo que miden los numeros que ya
#    estan reportados; `"log_of_mean"` es el que deja los tres tejidos en la
#    misma construccion. Cual de los dos entra al manuscrito lo decide el
#    propietario, y el informe dice siempre cual se uso.
# 3. La profundidad a la que se normalizo el fichero NO se publica en el. Se
#    devuelve `depth=None`, que significa "la del fichero, desconocida", en vez
#    de afirmar 12.142. Por eso los Pearson de tejidos distintos no se comparan
#    entre si en valor absoluto, solo modelo contra prior dentro de un tejido.
SC_GENE_COL = "gene"
# Un valor de log1p sobre expresion normalizada rara vez pasa de ~10; una cuenta
# cruda de un gen alto pasa de 100 sin esfuerzo. El umbral solo separa esos dos
# mundos, no afina nada.
LOG1P_MAX_PLAUSIBLE = 20.0


def _sc_genes(adata) -> tuple[str, ...]:
    if "gene_name" in adata.var:
        return tuple(str(g).upper() for g in adata.var["gene_name"])
    return tuple(str(g).upper() for g in adata.var_names)


def parece_log1p(x: np.ndarray) -> bool:
    """Heuristica: `X` ya viene en log1p y no son cuentas."""
    return bool(x.size) and float(np.max(x)) <= LOG1P_MAX_PLAUSIBLE


PSEUDOBULK_OPS = ("mean_of_log", "log_of_mean")


def profundidad_implicita(path: Path) -> dict[str, float]:
    """Diagnostico de los dos supuestos de `"log_of_mean"`, sobre el fichero real.

    Si `X` es `log1p` de cuentas normalizadas a una profundidad `d`, entonces
    `expm1(X).sum(axis=1)` vale `d` en cada celula. Devuelve la mediana, el
    minimo, el maximo y el coeficiente de variacion de esas sumas:

    - Sumas casi constantes y cerca de 12.142: misma construccion que K562.
    - Casi constantes y lejos de 12.142: profundidad distinta, asi que
      `"log_of_mean"` es la construccion de K562 salvo escala.
    - Dispersas: el fichero NO es `log1p` de cuentas normalizadas a secas, y
      entonces `"log_of_mean"` no se puede interpretar.

    No decide nada: imprime el numero para que lo decida quien lo lea.
    """
    import anndata as ad

    adata = ad.read_h5ad(path)
    x = adata.X
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    sumas = np.expm1(x).sum(axis=1)
    med = float(np.median(sumas))
    return {
        "n_celulas": int(sumas.size),
        "mediana": med,
        "min": float(sumas.min()),
        "max": float(sumas.max()),
        "cv": float(sumas.std() / med) if med else float("nan"),
        "report_depth": float(REPORT_DEPTH),
    }


def agregar(x: np.ndarray, op: str) -> np.ndarray:
    """Pseudobulk de un bloque de celulas ya en log1p, con el operador pedido."""
    if op == "mean_of_log":
        return x.mean(axis=0)
    if op == "log_of_mean":
        return np.log1p(np.expm1(x).mean(axis=0))
    raise TruthBulkError(f"pseudobulk {op!r} desconocido; usa uno de {PSEUDOBULK_OPS}")


def read_singlecell_truth(
    path: Path,
    wanted: set[str] | None = None,
    *,
    gene_col: str = SC_GENE_COL,
    control_label: str = NON_TARGETING,
    pseudobulk: str = "mean_of_log",
) -> BulkTruth:
    """Verdad desde un AnnData single-cell YA normalizado y en log1p.

    `pseudobulk` elige el operador de agregacion sobre celulas, el mismo para la
    diana y para el control: `"mean_of_log"` (nativo del fichero) o
    `"log_of_mean"` (la construccion de K562, via `expm1`). Ver la nota 2 de la
    cabecera de esta seccion: no dan lo mismo.

    Falla ruidosamente si no reconoce el formato: nunca devuelve cero filas ni
    un delta construido sobre un control vacio.
    """
    if pseudobulk not in PSEUDOBULK_OPS:
        raise TruthBulkError(f"pseudobulk {pseudobulk!r} desconocido; usa uno de {PSEUDOBULK_OPS}")
    import anndata as ad

    adata = ad.read_h5ad(path, backed="r")
    try:
        if gene_col not in adata.obs:
            raise TruthBulkError(
                f"{path}: obs no trae {gene_col!r}; hay {sorted(adata.obs.columns)}. "
                "Para el pseudobulk de K562 usa read_bulk_truth."
            )
        genes = _sc_genes(adata)
        if not genes:
            raise TruthBulkError(f"{path}: var no trae ni 'gene_name' ni var_names utilizables")
        if adata.shape[1] != len(genes):
            raise TruthBulkError(f"{path}: X tiene {adata.shape[1]} columnas y var {len(genes)} genes")

        symbols = np.array([str(g).upper() for g in adata.obs[gene_col]])
        es_control = symbols == control_label.upper()
        if not es_control.any():
            raise TruthBulkError(
                f"{path}: ninguna celula con {gene_col}=={control_label!r}; sin control no hay delta. "
                f"Valores presentes: {sorted(set(symbols))[:8]}"
            )

        def _slice_dense(mask: np.ndarray) -> np.ndarray:
            idx = np.flatnonzero(mask)
            block = adata.X[idx]
            arr = np.asarray(block.toarray() if hasattr(block, "toarray") else block, dtype=float)
            if (arr < 0).any():
                raise TruthBulkError(f"{path}: X tiene valores negativos, asi que no es log1p de expresion")
            if not parece_log1p(arr):
                raise TruthBulkError(
                    f"{path}: X llega a {float(np.max(arr)):.1f}, por encima de {LOG1P_MAX_PLAUSIBLE}, "
                    "asi que no parece estar ya en log1p. Este lector NO normaliza: si son cuentas, "
                    "usa read_bulk_truth."
                )
            return arr

        control = agregar(_slice_dense(es_control), pseudobulk)
        delta, n_rows = {}, {}
        for símbolo in sorted(set(symbols[~es_control])):
            if wanted is not None and símbolo not in wanted:
                continue
            celulas = _slice_dense(symbols == símbolo)
            delta[símbolo] = agregar(celulas, pseudobulk) - control
            n_rows[símbolo] = int(celulas.shape[0])
        return BulkTruth(
            genes=genes,
            delta=delta,
            n_rows=n_rows,
            effect_p={},  # estos ficheros no traen energy_test_p_value
            n_control_rows=int(es_control.sum()),
            depth=None,  # la del fichero, no publicada: nunca se afirma 12.142
            core_control_only=False,
        )
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


def es_singlecell(path: Path, gene_col: str = SC_GENE_COL) -> bool:
    """`True` si el h5ad trae la diana en `obs[gene_col]`, como HepG2 y RPE1.

    El despacho va por ESTRUCTURA y no por magnitudes. Un intento anterior
    distinguia los dos formatos por el valor maximo de `X` (las cuentas crudas
    son grandes, el log1p no), y esta mal: un pseudobulk de cuentas pequenas
    cumple las dos condiciones, asi que esa heuristica rechazaba entradas
    legitimas. La presencia de la columna si es decisiva.
    """
    import anndata as ad

    try:
        adata = ad.read_h5ad(path, backed="r")
    except (OSError, KeyError, ValueError):
        return False
    try:
        return gene_col in adata.obs
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


TAHOE_REQUIRED_COLS = (
    "gene_name",
    "log2FoldChange",
    "Cell_ID_Cellosaur",
    "drug",
    "concentration",
    "concentration_unit",
)
TAHOE_DEFAULT_CELL_ID = "CVCL_0023"
TAHOE_DEFAULT_CONC_UM = 5.0
TAHOE_DEFAULT_CONC_UNIT = "uM"
TAHOE_DEFAULT_CONC_TOL = 1e-3


def read_tahoe_de_truth(
    path: Path,
    wanted: set[str] | None = None,
    *,
    cell_id: str = TAHOE_DEFAULT_CELL_ID,
    concentration_um: float = TAHOE_DEFAULT_CONC_UM,
    concentration_unit: str = TAHOE_DEFAULT_CONC_UNIT,
    conc_tol: float = TAHOE_DEFAULT_CONC_TOL,
) -> BulkTruth:
    """Lee la verdad pseudobulk DE de Tahoe-100M desde `.parquet` o directorio de shards.

    El `log2FoldChange` ya viene calculado contra DMSO en la tabla de Tahoe-100M.
    Filtra por `Cell_ID_Cellosaur`, `concentration_unit` y `|concentration - concentration_um| <= conc_tol`.
    Descarta filas con `log2FoldChange` nulo o no finito (nunca imputa `0.0`).
    Si un `(drug, gene)` aparece en varias placas (`plate`), promedia los
    `log2FoldChange` finitos entre placas; los genes ausentes en un farmaco
    quedan como `NaN` en el vector y se omiten en `BulkTruth.as_mapping`.
    """
    from collections import defaultdict

    import pyarrow.parquet as pq

    if not path.exists():
        raise TruthBulkError(f"{path}: no existe")

    parquet_files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    if not parquet_files:
        raise TruthBulkError(f"{path}: directorio sin ficheros .parquet")

    wanted_upper = {str(w).strip().upper() for w in wanted} if wanted is not None else None

    sum_by_drug_gene: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    plates_by_drug: dict[str, set[str]] = defaultdict(set)
    ctrl_counts: list[float] = []
    genes_seen: set[str] = set()

    for pq_path in parquet_files:
        schema_names = set(pq.read_schema(pq_path).names)
        missing = [c for c in TAHOE_REQUIRED_COLS if c not in schema_names]
        if missing:
            raise TruthBulkError(
                f"{pq_path}: faltan columnas requeridas de Tahoe DE: {missing}; presentes: {sorted(schema_names)}"
            )
        cols = list(TAHOE_REQUIRED_COLS)
        has_plate = "plate" in schema_names
        has_ctrl = "n_cells_ctrl" in schema_names
        if has_plate:
            cols.append("plate")
        if has_ctrl:
            cols.append("n_cells_ctrl")

        table = pq.read_table(
            pq_path,
            columns=cols,
            filters=[
                ("Cell_ID_Cellosaur", "==", cell_id),
                ("concentration_unit", "==", concentration_unit),
            ],
        )
        if table.num_rows == 0:
            continue

        gene_col = table["gene_name"].to_pylist()
        lfc_col = table["log2FoldChange"].to_pylist()
        drug_col = table["drug"].to_pylist()
        conc_col = table["concentration"].to_pylist()
        unit_col = table["concentration_unit"].to_pylist()
        cell_col = table["Cell_ID_Cellosaur"].to_pylist()
        plate_col = table["plate"].to_pylist() if has_plate else [None] * table.num_rows
        ctrl_col = table["n_cells_ctrl"].to_pylist() if has_ctrl else [None] * table.num_rows

        for g_raw, lfc_raw, d_raw, c_raw, u_raw, cid_raw, pl_raw, nc_raw in zip(
            gene_col, lfc_col, drug_col, conc_col, unit_col, cell_col, plate_col, ctrl_col, strict=True
        ):
            if cid_raw != cell_id:
                continue
            if u_raw is None or str(u_raw).strip() != concentration_unit:
                continue
            try:
                c_val = float(c_raw)
                lfc_val = float(lfc_raw)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(c_val) or abs(c_val - float(concentration_um)) > float(conc_tol):
                continue
            if not np.isfinite(lfc_val):
                continue
            if g_raw is None or d_raw is None:
                continue

            drug_key = str(d_raw).strip().upper()
            if wanted_upper is not None and drug_key not in wanted_upper:
                continue
            gene_key = str(g_raw).strip().upper()
            if not drug_key or not gene_key:
                continue

            sum_by_drug_gene[drug_key][gene_key].append(lfc_val)
            genes_seen.add(gene_key)
            if pl_raw is not None:
                plates_by_drug[drug_key].add(str(pl_raw))
            if nc_raw is not None and np.isfinite(float(nc_raw)):
                ctrl_counts.append(float(nc_raw))

    if not sum_by_drug_gene:
        raise TruthBulkError(
            f"{path}: ninguna fila valida para Cell_ID_Cellosaur={cell_id!r}, "
            f"concentration={concentration_um} {concentration_unit}"
        )

    genes = tuple(sorted(genes_seen))
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    delta: dict[str, np.ndarray] = {}
    n_rows: dict[str, int] = {}
    for drug_key, gene_vals in sorted(sum_by_drug_gene.items()):
        vec = np.full(len(genes), np.nan, dtype=float)
        for g, vals in gene_vals.items():
            vec[gene_to_idx[g]] = float(np.mean(vals))
        delta[drug_key] = vec
        n_rows[drug_key] = len(plates_by_drug[drug_key]) if plates_by_drug[drug_key] else 1

    n_control_rows = int(round(float(np.median(ctrl_counts)))) if ctrl_counts else 0
    return BulkTruth(
        genes=genes,
        delta=delta,
        n_rows=n_rows,
        effect_p={},
        n_control_rows=n_control_rows,
        depth=None,
        core_control_only=False,
    )


def read_truth(path: Path, wanted: set[str] | None = None, **kwargs) -> BulkTruth:
    """Despacha al lector que corresponde al formato del fichero.

    Elige por estructura: `.parquet` o directorio de shards usa el lector DE de
    Tahoe; si `obs` trae la columna de diana, es single-cell ya en log1p; si no,
    es el pseudobulk de K562. Si el elegido falla, el fallo se propaga tal cual,
    porque dice exactamente que le falta al fichero.
    """
    if path.is_dir() or path.suffix.lower() == ".parquet":
        return read_tahoe_de_truth(
            path,
            wanted,
            **{
                k: v
                for k, v in kwargs.items()
                if k in {"cell_id", "concentration_um", "concentration_unit", "conc_tol"}
            },
        )
    gene_col = kwargs.get("gene_col", SC_GENE_COL)
    if es_singlecell(path, gene_col):
        return read_singlecell_truth(
            path, wanted, **{k: v for k, v in kwargs.items() if k in {"gene_col", "control_label", "pseudobulk"}}
        )
    return read_bulk_truth(path, wanted, **{k: v for k, v in kwargs.items() if k in {"depth", "core_control_only"}})
