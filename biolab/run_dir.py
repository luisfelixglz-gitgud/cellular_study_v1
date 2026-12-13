"""Homogeneidad de un directorio de lote: una precision, un contrato.

Regla del propietario (2026-12-13, literal): "los resultados de las diferentes
cuantizaciones deben de estar separadas, la informacion en este proyecto nunca
debe mezclarse, siempre debe ser independiente para poder tener control sobre
cada cosa".

Vive en su propio modulo y no dentro de un script porque la comprueban los tres
scripts de analisis, y una regla que se reimplementa tres veces se rompe en dos.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path


class MixedRunDirError(RuntimeError):
    """El directorio trae ficheros de distinta precision o distinto contrato."""


def assert_homogeneous(paths: Sequence[Path], loader: Callable[[Path], dict]) -> dict:
    """Aborta si los JSON de un `--run-dir` no comparten precision y contrato.

    Regla del propietario (2026-12-13, literal): "los resultados de las
    diferentes cuantizaciones deben de estar separadas, la informacion en este
    proyecto nunca debe mezclarse, siempre debe ser independiente para poder
    tener control sobre cada cosa".

    `generate_holdout_batch.py` ya se protege al GENERAR: salta un fichero de
    otra precision o de otro contrato y lo dice. Lo que no estaba protegido era
    el ANALISIS: los scripts leen todos los JSON del directorio, asi que una
    carpeta con NF4 y bf16 mezclados entraba en la misma mediana sin avisar, y
    una mediana contaminada no se distingue a ojo de una buena.

    Devuelve `{"precision": str, "contract": dict, "n_ficheros": int}` para que
    el informe de salida pueda declarar con que se calculo.
    """
    precisiones: dict[str, list[str]] = {}
    contratos: dict[str, list[str]] = {}
    for p in paths:
        d = loader(p)
        precisiones.setdefault(str(d.get("precision")), []).append(p.name)
        clave = json.dumps(d.get("contract") or {}, sort_keys=True)
        contratos.setdefault(clave, []).append(p.name)
    if len(precisiones) > 1:
        detalle = "; ".join(f"{k}: {len(v)} ficheros ({v[0]}...)" for k, v in sorted(precisiones.items()))
        raise MixedRunDirError(
            f"el directorio mezcla precisiones y eso contamina la mediana en silencio -> {detalle}. "
            "Separa cada cuantizacion en su propio directorio."
        )
    if len(contratos) > 1:
        detalle = "; ".join(f"{len(v)} ficheros ({v[0]}...)" for v in contratos.values())
        raise MixedRunDirError(
            f"el directorio mezcla {len(contratos)} contratos distintos y las dianas no son comparables "
            f"entre si -> {detalle}. Regenera o separa."
        )
    return {
        "precision": next(iter(precisiones), None),
        "contract": json.loads(next(iter(contratos))) if contratos else {},
        "n_ficheros": len(list(paths)),
    }
