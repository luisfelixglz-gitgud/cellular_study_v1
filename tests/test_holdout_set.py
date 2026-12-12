"""Cruces del conjunto retenido de K562 (scripts/build_holdout_set.py).

Sin red: las funciones puras reciben vocabulario y claves de kg como listas.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("build_holdout_set", REPO_ROOT / "scripts" / "build_holdout_set.py")
bhs = importlib.util.module_from_spec(_spec)
# El modulo se registra ANTES de ejecutarlo: `dataclass` resuelve las anotaciones
# contra sys.modules[cls.__module__] y sin esto falla al importar.
sys.modules[_spec.name] = bhs
_spec.loader.exec_module(bhs)

VOCAB = ["MYC", "TP53", "ARID1A", "PTPN1", "EGFR", "STAT3", "KRAS"]
KG = ["MYC", "TP53", "ARID1A", "PTPN1", "EGFR", "KRAS"]  # STAT3 sin frase


def test_normaliza_mayusculas_y_quita_duplicados_conservando_el_orden():
    assert bhs.normalize_symbols([" myc ", "TP53", "myc", "", "# nota", "tp53"]) == ["MYC", "TP53"]


def test_los_tres_genes_retenidos_en_entrenamiento_salen_por_defecto():
    """El informe los cita como retenidos EN ENTRENAMIENTO para Norman, asi que
    aparecer en una lista de test no los hace utilizables."""
    hs = bhs.build_holdout(["MYC", "ARID1A", "PTPN1", "TGFBR2"], VOCAB, KG, dataset="k562")
    assert hs.usable == ("MYC",)
    assert set(hs.excluded_retained) == {"ARID1A", "PTPN1", "TGFBR2"}


def test_los_dos_cruces_se_cuentan_aparte():
    """Faltar en el vocabulario y faltar en kg_sentences son fallos distintos:
    uno impide el residual, el otro impide construir el prompt."""
    hs = bhs.build_holdout(["MYC", "STAT3", "NOEXISTE"], VOCAB, KG, dataset="k562")
    assert hs.usable == ("MYC",)
    assert hs.missing_from_vocabulary == ("NOEXISTE",)
    assert hs.missing_from_kg == ("STAT3",)
    assert hs.n_declared == 3
    assert hs.n_usable == 1


def test_sin_kg_la_cuenta_es_una_cota_superior_y_lo_dice():
    hs = bhs.build_holdout(["MYC", "STAT3"], VOCAB, None, dataset="k562")
    assert hs.usable == ("MYC", "STAT3")
    assert any("kg_sentences" in n for n in hs.notes)


def test_el_resultado_avisa_de_que_es_un_subconjunto():
    """El informe no enumera el pool retenido de Nadig & Replogle: un gen ausente
    de estas listas puede estar retenido igualmente, y el JSON debe decirlo."""
    hs = bhs.build_holdout(["MYC"], VOCAB, KG, dataset="k562")
    assert any("subconjunto" in n for n in hs.notes)


def test_lee_una_columna_de_csv_y_tsv(tmp_path):
    csv = tmp_path / "a.csv"
    csv.write_text('target,otra\n"myc",1\nTP53,2\n', encoding="utf-8")
    tsv = tmp_path / "b.tsv"
    tsv.write_text("otra\ttarget\n1\tEGFR\n", encoding="utf-8")
    assert bhs.read_symbols(csv, "target") == ["MYC", "TP53"]
    assert bhs.read_symbols(tsv, "TARGET") == ["EGFR"]
    with pytest.raises(ValueError, match="columna"):
        bhs.read_symbols(csv, "no_esta")


def test_main_escribe_el_json_con_procedencia_y_sin_red(tmp_path):
    targets = tmp_path / "t.txt"
    targets.write_text("MYC\nSTAT3\nARID1A\n", encoding="utf-8")
    vocab = tmp_path / "v.txt"
    vocab.write_text("\n".join(VOCAB), encoding="utf-8")
    kg = tmp_path / "kg.json"
    kg.write_text(json.dumps({g: "frase" for g in KG}), encoding="utf-8")
    out = tmp_path / "out" / "holdout.json"
    rc = bhs.main(
        [
            "--targets",
            str(targets),
            "--vocabulary",
            str(vocab),
            "--kg",
            str(kg),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["usable"] == ["MYC"]
    assert data["sources"] == [str(targets)]
    assert data["excluded_retained"] == ["ARID1A"]


def test_la_salida_nombra_los_genes_que_caen_y_no_solo_los_cuenta(tmp_path, capsys):
    """Cada gen que cae hay que poder explicarlo (alias, gen no expresado,
    simbolo retirado). Abrir el JSON para verlos es un paso que nadie da."""
    targets = tmp_path / "t.txt"
    targets.write_text("MYC\nSTAT3\nNOEXISTE\nARID1A\n", encoding="utf-8")
    vocab = tmp_path / "v.txt"
    vocab.write_text("\n".join(VOCAB), encoding="utf-8")
    kg = tmp_path / "kg.json"
    kg.write_text(json.dumps({g: "frase" for g in KG}), encoding="utf-8")
    bhs.main(["--targets", str(targets), "--vocabulary", str(vocab), "--kg", str(kg)])
    out = capsys.readouterr().out
    assert "NOEXISTE" in out  # fuera del vocabulario
    assert "STAT3" in out  # sin frase en kg_sentences
    assert "ARID1A" in out  # retenida en entrenamiento
