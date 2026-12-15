"""Descarga y filtra la verdad pseudobulk DE de Tahoe-100M para A549 a 5.0 uM.

Fuente en HuggingFace: `tahoebio/Tahoe-100M`, bajo
`metadata/pseudobulk_differential_expression/train-*-of-01026.parquet`.

Esquema verificado:
    ['gene_name', 'baseMean', 'log2FoldChange', 'lfcSE', 'stat', 'pvalue',
     'padj', 'plate', 'n_cells_trt', 'n_cells_ctrl', 'Cell_ID_Cellosaur',
     'Cell_ID_DepMap', 'drug', 'concentration', 'concentration_unit',
     'Cell_Name_Vevo']

Por que existe este script:
    La tabla completa de DE en HF son 1.026 shards parquet. Este script recorre
    los shards con predicate pushdown sobre `Cell_ID_Cellosaur` y
    `concentration_unit`, filtra `concentration ~= 5.0` y (por defecto) los 95
    farmacos oficiales de `pie_splits_tahoe_a549_unseen_pert.json`, guarda un
    checkpoint por shard para ser reanudable ante cortes de red, y consolida un
    unico `.parquet` compacto listo para `biolab.truth_bulk.read_tahoe_de_truth`
    y `scripts/multicell_consensus_filter.py`.

Uso (Windows):
    uv run --no-sync python scripts/fetch_tahoe_truth.py \
        --out data/tahoe_a549_5uM_truth.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab.truth_bulk import (  # noqa: E402
    TAHOE_DEFAULT_CELL_ID,
    TAHOE_DEFAULT_CONC_TOL,
    TAHOE_DEFAULT_CONC_UM,
    TAHOE_DEFAULT_CONC_UNIT,
)

DEFAULT_REPO_ID = "tahoebio/Tahoe-100M"
DEFAULT_PREFIX = "metadata/pseudobulk_differential_expression/"
DEFAULT_TARGETS = REPO_ROOT / "shared_data" / "gene_sets" / "pie_splits_tahoe_a549_unseen_pert.json"

KEEP_COLUMNS = (
    "gene_name",
    "baseMean",
    "log2FoldChange",
    "lfcSE",
    "stat",
    "pvalue",
    "padj",
    "plate",
    "n_cells_trt",
    "n_cells_ctrl",
    "Cell_ID_Cellosaur",
    "Cell_ID_DepMap",
    "drug",
    "concentration",
    "concentration_unit",
    "Cell_Name_Vevo",
)


def load_target_drugs(targets_path: Path) -> set[str]:
    """Devuelve los nombres de farmaco (en mayusculas) del JSON oficial de Tahoe."""
    raw = json.loads(targets_path.read_text(encoding="utf-8-sig"))
    drugs = {str(item["drug"]).strip().upper() for item in raw.get("drugs", []) if item.get("drug")}
    if not drugs:
        raise ValueError(f"{targets_path}: no se encontraron farmacos en 'drugs'")
    return drugs


def filter_tahoe_table(
    table: pa.Table,
    *,
    cell_id: str = TAHOE_DEFAULT_CELL_ID,
    concentration_um: float = TAHOE_DEFAULT_CONC_UM,
    concentration_unit: str = TAHOE_DEFAULT_CONC_UNIT,
    conc_tol: float = TAHOE_DEFAULT_CONC_TOL,
    wanted_drugs: set[str] | None = None,
) -> pa.Table:
    """Filtra una tabla Arrow de Tahoe DE por linea celular, concentracion y farmacos."""
    if table.num_rows == 0:
        return table

    # Filtrar linea celular y unidad primero para evitar castear filas no numericas (p. ej. DMSO).
    pre_mask = pc.equal(table["Cell_ID_Cellosaur"], cell_id)
    unit_clean = pc.utf8_trim_whitespace(pc.cast(table["concentration_unit"], pa.string()))
    pre_mask = pc.and_(pre_mask, pc.equal(unit_clean, concentration_unit))
    if wanted_drugs is not None:
        drug_upper = pc.utf8_upper(pc.utf8_trim_whitespace(pc.cast(table["drug"], pa.string())))
        wanted_arr = pa.array(sorted(wanted_drugs), type=pa.string())
        pre_mask = pc.and_(pre_mask, pc.is_in(drug_upper, value_set=wanted_arr))
    table = table.filter(pc.fill_null(pre_mask, False))
    if table.num_rows == 0:
        return table

    conc_f = pc.cast(table["concentration"], pa.float64())
    conc_diff = pc.abs(pc.subtract(conc_f, pa.scalar(float(concentration_um), type=pa.float64())))
    num_mask = pc.less_equal(conc_diff, pa.scalar(float(conc_tol), type=pa.float64()))

    lfc_f = pc.cast(table["log2FoldChange"], pa.float64())
    num_mask = pc.and_(num_mask, pc.is_finite(lfc_f))

    return table.filter(pc.fill_null(num_mask, False))


def consolidate_parts(parts_dir: Path, out_path: Path) -> tuple[int, int]:
    """Concatena los parquet parciales en `out_path` de forma atomica.

    Devuelve `(n_filas, n_farmacos_unicos)`.
    """
    part_files = sorted(parts_dir.glob("*.parquet"))
    tables = [pq.read_table(p) for p in part_files]
    tables = [t for t in tables if t.num_rows > 0]
    if not tables:
        raise RuntimeError(f"No se encontraron filas coincidentes en {parts_dir}")
    combined = pa.concat_tables(tables, promote_options="permissive")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(combined, tmp, compression="zstd")
    tmp.replace(out_path)
    n_drugs = len({str(d).strip().upper() for d in combined["drug"].to_pylist() if d is not None})
    return combined.num_rows, n_drugs


def _shard_stem(shard_name: str) -> str:
    return Path(shard_name).stem


def _process_local_shards(
    local_dir: Path,
    checkpoint_dir: Path,
    *,
    cell_id: str,
    concentration_um: float,
    concentration_unit: str,
    conc_tol: float,
    wanted_drugs: set[str] | None,
    max_shards: int,
) -> tuple[int, int]:
    shards = sorted(local_dir.glob("*.parquet"))
    if max_shards > 0:
        shards = shards[:max_shards]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    scanned = 0
    matched_rows = 0
    for idx, shard_path in enumerate(shards, start=1):
        stem = shard_path.stem
        done_marker = checkpoint_dir / f"{stem}.done"
        if done_marker.exists():
            continue
        schema_names = set(pq.read_schema(shard_path).names)
        cols = [c for c in KEEP_COLUMNS if c in schema_names]
        table = pq.read_table(
            shard_path,
            columns=cols,
            filters=[
                ("Cell_ID_Cellosaur", "==", cell_id),
                ("concentration_unit", "==", concentration_unit),
            ],
        )
        filtered = filter_tahoe_table(
            table,
            cell_id=cell_id,
            concentration_um=concentration_um,
            concentration_unit=concentration_unit,
            conc_tol=conc_tol,
            wanted_drugs=wanted_drugs,
        )
        if filtered.num_rows > 0:
            part_tmp = checkpoint_dir / f"{stem}.parquet.tmp"
            part_out = checkpoint_dir / f"{stem}.parquet"
            pq.write_table(filtered, part_tmp, compression="zstd")
            part_tmp.replace(part_out)
            matched_rows += filtered.num_rows
        done_marker.write_text(f"{filtered.num_rows}\n", encoding="utf-8")
        scanned += 1
        if idx % 25 == 0 or filtered.num_rows > 0:
            print(
                f"  [{idx}/{len(shards)}] {shard_path.name}: +{filtered.num_rows} filas (acum={matched_rows})",
                flush=True,
            )
    return scanned, matched_rows


def _read_hf_shard_with_retry(
    hf_path: str,
    fs: object,
    *,
    columns: list[str] | None,
    cell_id: str,
    concentration_unit: str,
    max_retries: int = 4,
) -> tuple[pa.Table, list[str]]:
    import time

    last_exc: Exception | None = None
    resolved_cols = columns
    for attempt in range(1, max_retries + 1):
        try:
            if resolved_cols is None:
                schema_names = set(pq.read_schema(hf_path, filesystem=fs).names)
                resolved_cols = [c for c in KEEP_COLUMNS if c in schema_names]
            table = pq.read_table(
                hf_path,
                filesystem=fs,
                columns=resolved_cols,
                filters=[
                    ("Cell_ID_Cellosaur", "==", cell_id),
                    ("concentration_unit", "==", concentration_unit),
                ],
            )
            return table, resolved_cols
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
            wait_s = 2.0**attempt
            print(f"    reintento {attempt}/{max_retries} en {wait_s:.0f}s ({type(exc).__name__})", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Error inesperado leyendo {hf_path}") from last_exc


def _process_hf_shards(
    repo_id: str,
    prefix: str,
    checkpoint_dir: Path,
    *,
    cell_id: str,
    concentration_um: float,
    concentration_unit: str,
    conc_tol: float,
    wanted_drugs: set[str] | None,
    max_shards: int,
    dry_run: bool,
) -> tuple[int, int]:
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    shards = sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".parquet"))
    if max_shards > 0:
        shards = shards[:max_shards]
    print(f"  repo_id     {repo_id}")
    print(f"  shards      {len(shards)} (prefix={prefix})")
    if dry_run:
        return 0, 0

    fs = HfFileSystem()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    scanned = 0
    matched_rows = 0
    cached_cols: list[str] | None = None
    for idx, shard in enumerate(shards, start=1):
        stem = _shard_stem(shard)
        done_marker = checkpoint_dir / f"{stem}.done"
        if done_marker.exists():
            continue
        hf_path = f"datasets/{repo_id}/{shard}"
        table, cached_cols = _read_hf_shard_with_retry(
            hf_path,
            fs,
            columns=cached_cols,
            cell_id=cell_id,
            concentration_unit=concentration_unit,
        )
        filtered = filter_tahoe_table(
            table,
            cell_id=cell_id,
            concentration_um=concentration_um,
            concentration_unit=concentration_unit,
            conc_tol=conc_tol,
            wanted_drugs=wanted_drugs,
        )
        if filtered.num_rows > 0:
            part_tmp = checkpoint_dir / f"{stem}.parquet.tmp"
            part_out = checkpoint_dir / f"{stem}.parquet"
            pq.write_table(filtered, part_tmp, compression="zstd")
            part_tmp.replace(part_out)
            matched_rows += filtered.num_rows
        done_marker.write_text(f"{filtered.num_rows}\n", encoding="utf-8")
        scanned += 1
        if idx % 25 == 0 or filtered.num_rows > 0:
            print(
                f"  [{idx}/{len(shards)}] {Path(shard).name}: +{filtered.num_rows} filas (acum={matched_rows})",
                flush=True,
            )
    return scanned, matched_rows


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extrae y filtra la verdad pseudobulk DE de Tahoe-100M (A549, 5.0 uM) en un parquet local."
    )
    p.add_argument("--out", type=Path, required=True, help="Parquet consolidado de salida.")
    p.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    p.add_argument(
        "--all-drugs",
        action="store_true",
        help="Guarda todos los farmacos de A549 a 5.0 uM en vez de restringir a --targets.",
    )
    p.add_argument("--cell-id", default=TAHOE_DEFAULT_CELL_ID)
    p.add_argument("--concentration", type=float, default=TAHOE_DEFAULT_CONC_UM)
    p.add_argument("--concentration-unit", default=TAHOE_DEFAULT_CONC_UNIT)
    p.add_argument("--conc-tol", type=float, default=TAHOE_DEFAULT_CONC_TOL)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--prefix", default=DEFAULT_PREFIX)
    p.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Directorio local con shards .parquet (omite HuggingFace; util para pruebas o descarga previa).",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directorio de checkpoints reanudables (por defecto <out>.parts).",
    )
    p.add_argument("--max-shards", type=int, default=0, help="0 = todos los shards.")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    wanted = None if args.all_drugs else load_target_drugs(args.targets)
    checkpoint_dir = args.checkpoint_dir or Path(f"{args.out}.parts")

    print(f"  cell_id     {args.cell_id}")
    print(f"  conc        {args.concentration} {args.concentration_unit} (+/- {args.conc_tol})")
    print(f"  drugs       {'TODOS' if wanted is None else len(wanted)}")
    print(f"  checkpoint  {checkpoint_dir}")
    print(f"  out         {args.out}")

    if args.local_dir is not None:
        if args.dry_run:
            n_local = len(list(args.local_dir.glob("*.parquet")))
            print(f"  local_dir   {args.local_dir} ({n_local} shards)")
            return 0
        _process_local_shards(
            args.local_dir,
            checkpoint_dir,
            cell_id=args.cell_id,
            concentration_um=args.concentration,
            concentration_unit=args.concentration_unit,
            conc_tol=args.conc_tol,
            wanted_drugs=wanted,
            max_shards=args.max_shards,
        )
    else:
        _process_hf_shards(
            args.repo_id,
            args.prefix,
            checkpoint_dir,
            cell_id=args.cell_id,
            concentration_um=args.concentration,
            concentration_unit=args.concentration_unit,
            conc_tol=args.conc_tol,
            wanted_drugs=wanted,
            max_shards=args.max_shards,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            return 0

    n_rows, n_drugs = consolidate_parts(checkpoint_dir, args.out)
    print(f"\nVerdad Tahoe consolidada -> {args.out} ({n_rows} filas, {n_drugs} farmacos)")
    if wanted is not None:
        missing = sorted(
            wanted - {str(d).strip().upper() for d in pq.read_table(args.out, columns=["drug"])["drug"].to_pylist()}
        )
        if missing:
            print(f"AVISO: {len(missing)} farmacos de --targets no aparecieron en la verdad: {missing[:10]}")
    return 0


if __name__ == "__main__":  # pragma: no cover - entrada de script
    raise SystemExit(main())
