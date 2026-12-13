"""Tests de scripts/contract_diff.py.

Lo que se protege: que dos lotes con un solo campo distinto NO pasen por
comparables, porque de ahi sale una mediana sin significado (RISK 7.2).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from biolab import run_dir as rd
from scripts import contract_diff as cd

CONTRATO = {
    "model_id": "google/cellgemma-e4b",
    "dataset": "k562",
    "temperature": 0.7,
    "max_new_tokens": 8192,
    "max_genes": 1000,
    "cell_idx": 0,
    "stop_on_density": True,
}


def escribir(run_dir: Path, dianas: list[str], *, precision: str = "bf16", contrato: dict | None = None) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    for t in dianas:
        payload = {"target": t, "precision": precision, "contract": dict(contrato or CONTRATO), "rows": []}
        (run_dir / f"{t}.json").write_text(json.dumps(payload), encoding="utf-8")
    return run_dir


def test_dos_lotes_iguales_son_comparables(tmp_path):
    a = escribir(tmp_path / "a", ["PGAM1", "MED19"])
    b = escribir(tmp_path / "b", ["CYCS"])
    assert cd.diferencias(cd.resumen(a)["plano"], cd.resumen(b)["plano"]) == []
    assert cd.main(["--a", str(a), "--b", str(b)]) == cd.EXIT_OK


@pytest.mark.parametrize(
    ("campo", "valor"),
    [
        ("max_genes", 400),
        ("cell_idx", 3),
        ("temperature", 1.0),
        ("dataset", "rpe1"),
        ("max_new_tokens", 4096),
        ("stop_on_density", False),
        ("model_id", "google/cellgemma-otro"),
    ],
)
def test_un_solo_campo_distinto_rompe_la_comparabilidad(tmp_path, campo, valor):
    a = escribir(tmp_path / "a", ["PGAM1"])
    b = escribir(tmp_path / "b", ["CYCS"], contrato={**CONTRATO, campo: valor})
    assert cd.main(["--a", str(a), "--b", str(b)]) == cd.EXIT_DIFF
    difs = cd.diferencias(cd.resumen(a)["plano"], cd.resumen(b)["plano"])
    assert [k for k, _, _ in difs] == [campo]


def test_la_precision_cuenta_aunque_viva_fuera_del_contrato(tmp_path):
    """`precision` es hermano de `contract` en el JSON, no un campo suyo.

    Si el script solo mirase `contract`, un lote NF4 y uno bf16 pasarian por
    comparables, que es exactamente lo que el propietario prohibio.
    """
    a = escribir(tmp_path / "a", ["PGAM1"], precision="bf16")
    b = escribir(tmp_path / "b", ["CYCS"], precision="nf4")
    assert cd.main(["--a", str(a), "--b", str(b)]) == cd.EXIT_DIFF
    assert [k for k, _, _ in cd.diferencias(cd.resumen(a)["plano"], cd.resumen(b)["plano"])] == ["precision"]


def test_un_directorio_mezclado_consigo_mismo_aborta_antes_de_comparar(tmp_path):
    a = escribir(tmp_path / "a", ["PGAM1"], precision="bf16")
    escribir(a, ["CYCS"], precision="nf4")
    with pytest.raises(rd.MixedRunDirError):
        cd.resumen(a)
    assert cd.main(["--a", str(a), "--b", str(escribir(tmp_path / "b", ["MED19"]))]) == cd.EXIT_MIXED


def test_directorio_sin_json_falla_con_codigo_de_entorno(tmp_path):
    (tmp_path / "vacio").mkdir()
    b = escribir(tmp_path / "b", ["MED19"])
    assert cd.main(["--a", str(tmp_path / "vacio"), "--b", str(b)]) == cd.EXIT_ENV


def test_el_veredicto_se_puede_guardar(tmp_path):
    a = escribir(tmp_path / "a", ["PGAM1"])
    b = escribir(tmp_path / "b", ["CYCS"], contrato={**CONTRATO, "max_genes": 400})
    out = tmp_path / "sub" / "veredicto.json"
    assert cd.main(["--a", str(a), "--b", str(b), "--out", str(out)]) == cd.EXIT_DIFF
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["comparables"] is False
    assert d["diferencias"] == [{"campo": "max_genes", "a": 1000, "b": 400}]


def test_los_ficheros_auxiliares_no_cuentan_como_dianas(tmp_path):
    a = escribir(tmp_path / "a", ["PGAM1"])
    (a / "_plan.json").write_text(json.dumps({"precision": "nf4"}), encoding="utf-8")
    assert cd.resumen(a)["n_ficheros"] == 1
