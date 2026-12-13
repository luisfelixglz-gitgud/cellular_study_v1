"""La regla del propietario: nunca mezclar precisiones ni contratos."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from biolab import run_dir as rd

CONTRATO = {"model_id": "google/cellgemma-e4b", "dataset": "k562", "max_genes": 1000}


def escribe(carpeta: Path, nombre: str, precision: str, contrato: dict | None = None) -> Path:
    p = carpeta / nombre
    p.write_text(
        json.dumps({"target": nombre.split(".")[0], "precision": precision, "contract": contrato or CONTRATO}),
        encoding="utf-8",
    )
    return p


def carga(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def test_homogeneo_devuelve_lo_que_declara(tmp_path):
    paths = [escribe(tmp_path, f"G{i}.json", "bf16") for i in range(3)]
    out = rd.assert_homogeneous(paths, carga)
    assert out["precision"] == "bf16"
    assert out["contract"] == CONTRATO
    assert out["n_ficheros"] == 3


def test_precisiones_mezcladas_abortan(tmp_path):
    paths = [escribe(tmp_path, "A.json", "bf16"), escribe(tmp_path, "B.json", "nf4")]
    with pytest.raises(rd.MixedRunDirError, match="mezcla precisiones"):
        rd.assert_homogeneous(paths, carga)


def test_el_mensaje_nombra_las_precisiones_y_cuantas(tmp_path):
    paths = [
        escribe(tmp_path, "A.json", "bf16"),
        escribe(tmp_path, "B.json", "nf4"),
        escribe(tmp_path, "C.json", "nf4"),
    ]
    with pytest.raises(rd.MixedRunDirError) as exc:
        rd.assert_homogeneous(paths, carga)
    msg = str(exc.value)
    assert "bf16: 1 ficheros" in msg and "nf4: 2 ficheros" in msg
    assert "su propio directorio" in msg


def test_contratos_mezclados_abortan(tmp_path):
    otro = dict(CONTRATO, max_genes=8192)
    paths = [escribe(tmp_path, "A.json", "bf16"), escribe(tmp_path, "B.json", "bf16", otro)]
    with pytest.raises(rd.MixedRunDirError, match="contratos distintos"):
        rd.assert_homogeneous(paths, carga)


def test_el_orden_de_las_claves_del_contrato_no_cuenta_como_diferencia(tmp_path):
    """Dos dicts con las mismas claves en otro orden son el MISMO contrato."""
    reordenado = {k: CONTRATO[k] for k in reversed(list(CONTRATO))}
    paths = [escribe(tmp_path, "A.json", "bf16"), escribe(tmp_path, "B.json", "bf16", reordenado)]
    assert rd.assert_homogeneous(paths, carga)["n_ficheros"] == 2


def test_precision_ausente_no_se_confunde_con_una_presente(tmp_path):
    """Un fichero viejo sin `precision` no puede pasar por bf16 en silencio."""
    a = escribe(tmp_path, "A.json", "bf16")
    b = tmp_path / "B.json"
    b.write_text(json.dumps({"target": "B", "contract": CONTRATO}), encoding="utf-8")
    with pytest.raises(rd.MixedRunDirError, match="mezcla precisiones"):
        rd.assert_homogeneous([a, b], carga)


def test_un_solo_fichero_pasa(tmp_path):
    out = rd.assert_homogeneous([escribe(tmp_path, "A.json", "nf4")], carga)
    assert out["precision"] == "nf4"


def test_sin_ficheros_no_inventa_precision(tmp_path):
    out = rd.assert_homogeneous([], carga)
    assert out["precision"] is None
    assert out["contract"] == {}
    assert out["n_ficheros"] == 0


@pytest.mark.parametrize("script", ["normalized_recovery", "named_gene_enrichment", "replicate_consistency"])
def test_los_tres_scripts_paran_con_un_directorio_mezclado(tmp_path, capsys, script):
    """La regla vive en un sitio, pero los tres la tienen que aplicar."""
    import importlib

    escribe(tmp_path, "A.json", "bf16")
    escribe(tmp_path, "B.json", "nf4")
    mod = importlib.import_module(f"scripts.{script}")
    argv = ["--run-dir", str(tmp_path), "--out", str(tmp_path / "out.json")]
    if script != "replicate_consistency":
        argv += ["--truth-bulk", str(escribe(tmp_path / "..", "verdad.h5ad", "bf16"))]
    code = mod.main(argv)
    assert code == mod.EXIT_MIXED
    assert "mezcla precisiones" in capsys.readouterr().out
