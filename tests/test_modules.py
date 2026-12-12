"""Lectura por modulos: carga de conjuntos con procedencia y los dos estimadores."""

from __future__ import annotations

import pytest

from biolab.config import REPO_ROOT
from biolab.modules import (
    MITOCHONDRIAL_DNA,
    GeneSet,
    load_gene_set,
    module_capacity,
    module_response,
)

HALLMARK = REPO_ROOT / "shared_data" / "gene_sets" / "hallmark_reactive_oxygen_species_pathway.tsv"


def test_el_conjunto_del_repo_carga_con_su_procedencia():
    gs = load_gene_set(HALLMARK)
    assert gs.name == "hallmark_reactive_oxygen_species_pathway"
    assert len(gs.members) == 49
    assert "Liberzon" in gs.citation and "10.1016/j.cels.2015.12.004" in gs.citation
    assert gs.meta["fecha_acceso"] == "2026-12-12"
    assert "GENE_SYMBOLS" in gs.meta["campo"]


def test_un_conjunto_sin_cita_no_entra(tmp_path):
    """CLAUDE.md §1: un conjunto sin procedencia verificable es una constante
    inventada, y se rechaza al cargarlo, no al analizar la fila 40.000."""
    p = tmp_path / "x.tsv"
    p.write_text("# conjunto\tx\nCAT\nSOD1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cita"):
        load_gene_set(p)


def test_un_conjunto_truncado_no_entra(tmp_path):
    p = tmp_path / "x.tsv"
    p.write_text("# cita\tfuente\n# n_miembros\t3\nCAT\nSOD1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="truncado"):
        load_gene_set(p)


def test_el_modulo_mitocondrial_se_define_por_prefijo_no_por_lista():
    """Asi no caduca ni necesita cita de miembros: "codificado en el ADN
    mitocondrial" es una definicion."""
    vocab = ("MT-CO1", "MT-ND1", "NDUFB4", "CAT", "MTOR")
    assert MITOCHONDRIAL_DNA.resolve(vocab) == ("MT-CO1", "MT-ND1")
    assert "MTOR" not in MITOCHONDRIAL_DNA.resolve(vocab)  # MT- con guion, no MT*


def test_el_conjunto_antioxidante_no_solapa_con_el_mitocondrial():
    gs = load_gene_set(HALLMARK)
    assert MITOCHONDRIAL_DNA.resolve(gs.members) == ()


def test_la_capacidad_usa_la_mediana_y_no_la_domina_un_solo_gen():
    """La regresion del estimador. Con media de expresion absoluta, un miembro
    saturado (una globina en K562, o MT-CO1 en cualquier celula) fija la cifra
    del modulo entero."""
    gs = GeneSet("t", ("A", "B", "C"), {"cita": "test"})
    normal = {"A": 1.0, "B": 1.0, "C": 1.0, "fondo1": 1.0, "fondo2": 1.0}
    saturado = {**normal, "C": 500.0}
    assert module_capacity(gs, normal).value == pytest.approx(1.0)
    # la mediana apenas se mueve; la media habria dado (1+1+500)/3 = 167 -> tope 2.0
    assert module_capacity(gs, saturado).value == pytest.approx(1.0)


def test_la_capacidad_sin_miembros_presentes_es_none_no_uno():
    """Un 1.0 inventado se lee como "capacidad normal" y es indistinguible de una
    medida real."""
    gs = GeneSet("t", ("A", "B"), {"cita": "test"})
    out = module_capacity(gs, {"X": 1.0, "Y": 2.0})
    assert out.value is None
    assert out.n_present == 0 and out.n_members == 2


def test_la_respuesta_es_competitiva_contra_el_fondo():
    gs = GeneSet("t", ("A", "B"), {"cita": "test"})
    lfc = {"A": 1.0, "B": 1.0, "f1": 0.0, "f2": 0.0, "f3": 0.0}
    assert module_response(gs, lfc).value == pytest.approx(1.0)
    # si todo el transcriptoma se mueve igual, el conjunto no esta desplazado
    todo = {k: 1.0 for k in lfc}
    assert module_response(gs, todo).value == pytest.approx(0.0)


def test_la_respuesta_cuenta_cuantos_miembros_nombro_el_modelo():
    """Sin n_named la cifra no es interpretable: 3 de 44 no es 40 de 44 (R8)."""
    gs = GeneSet("t", ("A", "B", "C"), {"cita": "test"})
    lfc = {"A": 1.0, "B": 0.0, "C": 0.0, "f1": 0.0}
    out = module_response(gs, lfc, named={"A"})
    assert out.n_members == 3 and out.n_present == 3 and out.n_named == 1
