"""Compara el contrato de dos directorios de lote y falla si no son identicos.

Dos lotes solo se pueden juntar en una misma prueba si se generaron bajo el
MISMO contrato: mismo modelo, mismo dataset, misma temperatura, mismo tope de
genes, misma celula control, misma parada por densidad, y la misma precision.
Si cambia un solo campo, las dianas de un lote no son comparables con las del
otro y la mediana que salga de juntarlas no significa nada.

`generate_holdout_batch.py` ya se protege DENTRO de un directorio (salta un
fichero de otra precision o de otro contrato) y `biolab/run_dir.py` protege el
analisis de un directorio. Lo que nadie comprobaba es la igualdad ENTRE dos
directorios, que es justo lo que hace falta antes de confirmar una hipotesis en
un lote nuevo (RISK seccion 7.2).

Esto no mide nada y no carga el modelo: lee los JSON y compara. Cero GPU.

    uv run python scripts/contract_diff.py \
        --a data/holdout_k562_efecto25 --b data/holdout_k562_efecto36

Salidas: 0 identicos, 2 un directorio no existe o no tiene JSON, 6 difieren,
7 un directorio no es homogeneo consigo mismo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))

from biolab import run_dir as rd  # noqa: E402

EXIT_OK, EXIT_ENV, EXIT_DIFF, EXIT_MIXED = 0, 2, 6, 7

#: Campos que, si difieren, impiden juntar los dos lotes. `precision` no vive
#: dentro de `contract` en el JSON (es hermano suyo), pero cambia el resultado
#: tanto como cualquiera de los otros, asi que se compara igual.
CAMPOS = (
    "precision",
    "model_id",
    "dataset",
    "temperature",
    "max_new_tokens",
    "max_genes",
    "cell_idx",
    "stop_on_density",
    # Anadido el 2026-12-14: la linea `Source:` del prompt. Un lote anterior no
    # lleva la clave y vale None, que es distinto de "oficial_si_existe", asi
    # que los dos regimenes de prompt nunca se dan por comparables (RISK 12).
    "source_sentence",
)


def cargar(path: Path) -> dict:
    """Lee un JSON de diana. Separado para poder inyectarlo en los tests."""
    return json.loads(path.read_text(encoding="utf-8"))


def ficheros(run_dir: Path) -> list[Path]:
    return sorted(p for p in run_dir.glob("*.json") if not p.name.startswith("_"))


def resumen(run_dir: Path, loader=cargar) -> dict:
    """Precision, contrato y numero de ficheros de un directorio homogeneo.

    Lanza `MixedRunDirError` si el propio directorio ya mezcla, antes de
    compararlo con nada: un directorio incoherente consigo mismo no tiene un
    contrato que comparar.
    """
    paths = ficheros(run_dir)
    if not paths:
        raise FileNotFoundError(f"{run_dir} no tiene ficheros JSON de diana")
    info = rd.assert_homogeneous(paths, loader)
    plano = {"precision": info.get("precision")}
    plano.update(info.get("contract") or {})
    return {"resumen": info, "plano": plano, "n_ficheros": len(paths)}


def diferencias(a: dict, b: dict) -> list[tuple[str, object, object]]:
    """Campos de CAMPOS en los que los dos lotes no coinciden, en orden."""
    return [(k, a.get(k), b.get(k)) for k in CAMPOS if a.get(k) != b.get(k)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", type=Path, required=True, help="lote de referencia (el ya medido)")
    ap.add_argument("--b", type=Path, required=True, help="lote nuevo, que tiene que igualarlo")
    ap.add_argument("--out", type=Path, default=None, help="JSON con el veredicto (opcional)")
    args = ap.parse_args(argv)

    try:
        ra, rb = resumen(args.a), resumen(args.b)
    except FileNotFoundError as exc:
        print(f"FALLO: {exc}")
        return EXIT_ENV
    except rd.MixedRunDirError as exc:
        print(f"FALLO de homogeneidad dentro de un directorio: {exc}")
        return EXIT_MIXED

    difs = diferencias(ra["plano"], rb["plano"])
    print(f"A {args.a}  ({ra['n_ficheros']} ficheros, precision {ra['plano'].get('precision')})")
    print(f"B {args.b}  ({rb['n_ficheros']} ficheros, precision {rb['plano'].get('precision')})")
    veredicto = {
        "a": str(args.a),
        "b": str(args.b),
        "n_ficheros": {"a": ra["n_ficheros"], "b": rb["n_ficheros"]},
        "contrato_a": ra["plano"],
        "contrato_b": rb["plano"],
        "diferencias": [{"campo": k, "a": va, "b": vb} for k, va, vb in difs],
        "comparables": not difs,
    }
    if difs:
        print(f"\nNO SON COMPARABLES: difieren en {len(difs)} campo(s).")
        for k, va, vb in difs:
            print(f"  {k:<16} A={va!r}  B={vb!r}")
        print("\nJuntar estos dos lotes en una misma prueba daria una mediana sin significado.")
    else:
        print(f"\nCOMPARABLES: los {len(CAMPOS)} campos del contrato coinciden.")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(veredicto, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"veredicto en {args.out}")
    return EXIT_DIFF if difs else EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
