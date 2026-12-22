"""Los seis scripts que tenian `k562` cableado aceptan ahora `--dataset` y `--controls-json`.

Hallazgo A5 de la auditoria del PR #126: `sign_flip_eval`, `named_genes_accuracy`,
`module_response_eval`, `deg_r2`, `source_phrase_effect` y `calibrate_precision` llamaban a
`cg.load_decoder("k562", ...)` y `cg.load_control_cell("k562", ...)` sin bandera. Apuntados a un lote de
HepG2 o RPE1 no daban un numero peor: daban OTRO numero, decodificado con el decoder y las celulas de
K562. Afecta a las precisiones de sign-flip y Top-50 que cita el manuscrito.

Estos tests fijan el contrato y, sobre todo, **que el valor por defecto sigue siendo `k562`**: cualquier
comando ya ejecutado reproduce exactamente lo mismo que antes del parche.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

SCRIPTS = (
    "sign_flip_eval",
    "named_genes_accuracy",
    "module_response_eval",
    "source_phrase_effect",
    "deg_r2",
    "calibrate_precision",
)


def _parser(nombre: str):
    modulo = importlib.import_module(f"scripts.{nombre}")
    for atributo in ("_build_parser", "build_parser", "_parser", "_argparser"):
        constructor = getattr(modulo, atributo, None)
        if constructor is not None:
            return constructor()
    pytest.skip(f"{nombre} no expone constructor de parser")


def _opciones(parser) -> dict[str, object]:
    return {opcion: accion for accion in parser._actions for opcion in accion.option_strings}


@pytest.mark.parametrize("nombre", SCRIPTS)
def test_acepta_dataset_y_controls_json(nombre: str) -> None:
    opciones = _opciones(_parser(nombre))
    assert "--dataset" in opciones, f"{nombre} sigue sin bandera de dataset"
    assert "--controls-json" in opciones, f"{nombre} no puede leer celulas control locales"


@pytest.mark.parametrize("nombre", SCRIPTS)
def test_dataset_por_defecto_sigue_siendo_k562(nombre: str) -> None:
    """Compatibilidad hacia atras: los comandos ya ejecutados dan el mismo numero."""
    assert _opciones(_parser(nombre))["--dataset"].default == "k562"


@pytest.mark.parametrize("nombre", SCRIPTS)
def test_controls_json_es_ruta_y_opcional(nombre: str) -> None:
    accion = _opciones(_parser(nombre))["--controls-json"]
    assert accion.default is None, "por defecto se baja controls_sample.json del hub"
    assert accion.type is Path
