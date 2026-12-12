"""Analisis de la cola degenerada, sin GPU ni informe real."""

from __future__ import annotations

import importlib.util
import json

import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "analyze_repeat_profile", REPO_ROOT / "scripts" / "analyze_repeat_profile.py"
)
arp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arp)


def test_gene_sequence_mantiene_el_orden_y_los_repetidos():
    assert arp.gene_sequence("+A -B +A ruido -C") == ["A", "B", "A", "C"]


def test_duplicate_flags_marca_solo_las_apariciones_posteriores():
    assert arp.duplicate_flags(["A", "B", "A", "A"]) == [0, 0, 1, 1]


def test_density_profile_usa_ventanas_consecutivas_no_solapadas():
    flags = [0] * 10 + [1] * 10
    assert arp.density_profile(flags, window=10) == [0.0, 1.0]


def test_degeneration_start_localiza_la_primera_ventana_que_pasa_el_umbral():
    flags = [0] * 20 + [1] * 10  # limpia y luego degenerada
    assert arp.degeneration_start(flags, window=10, threshold=0.5) == 21


def test_sin_cola_degenerada_no_se_recorta_nada():
    """Una lista entera por debajo del umbral se conserva completa."""
    genes = [f"+G{i}" for i in range(120)]
    out = arp.analyze_replica(" ".join(genes), window=50, threshold=0.08)
    assert out["degeneration_start"] is None
    assert out["n_genes_prefix"] == out["n_genes"] == 120


def test_el_prefijo_corta_donde_sube_la_densidad():
    limpia = [f"+G{i}" for i in range(100)]
    cola = ["+G0"] * 50  # ventana entera de repetidos
    out = arp.analyze_replica(" ".join(limpia + cola), window=50, threshold=0.08)
    assert out["degeneration_start"] == 101
    assert out["n_genes_prefix"] == 100
    assert out["duplicate_rate_prefix"] == 0.0


def test_cobertura_cuenta_cuantas_replicas_nombran_cada_gen():
    replicas = {
        "nf4/0": {"prefix_genes": ["A", "B", "C"]},
        "nf4/1": {"prefix_genes": ["A", "B"]},
        "nf4/2": {"prefix_genes": ["A", "D"]},
    }
    cov = arp.coverage(replicas, panel=["A", "C", "Z"])
    assert cov["n_intersection"] == 1  # solo A
    assert cov["n_union"] == 4
    assert cov["genes_by_coverage"] == {1: 2, 2: 1, 3: 1}  # C y D en 1; B en 2; A en 3
    assert cov["panel_in_union"] == ["A", "C"]
    assert cov["panel_in_intersection"] == ["A"]


def test_informe_sin_raw_falla_ruidoso(tmp_path, capsys):
    """Un informe viejo sin el texto de las replicas no se analiza a medias."""
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"plan": {}}), encoding="utf-8")
    assert arp.main(["--report", str(p)]) == 2
    assert "no trae 'raw'" in capsys.readouterr().out


def test_informe_inexistente_falla_ruidoso(tmp_path, capsys):
    assert arp.main(["--report", str(tmp_path / "no.json")]) == 2
    assert "no existe" in capsys.readouterr().out


def test_extremo_a_extremo_sobre_un_informe_minimo(tmp_path, capsys):
    report = {
        "raw": {
            "MYC": {
                "nf4/0": {"text": " ".join(f"+G{i}" for i in range(60))},
                "nf4/1": {"text": " ".join([f"+G{i}" for i in range(60)] + ["+G0"] * 50)},
            }
        }
    }
    p = tmp_path / "r.json"
    p.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "a.json"
    assert arp.main(["--report", str(p), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "=== MYC ===" in printed
    analysis = json.loads(out.read_text(encoding="utf-8"))
    reps = analysis["per_target"]["MYC"]["replicas"]
    # La resolucion es el tamano de ventana: el corte cae al principio de la
    # ventana que pasa el umbral (51), no en el gen exacto donde empieza la cola
    # (61). Recorta por el lado seguro: antes se pierden genes validos que se
    # cuelan genes degenerados.
    assert reps["nf4/1"]["degeneration_start"] == 51
    assert reps["nf4/1"]["n_genes_prefix"] == 50
    assert "prefix_genes" not in reps["nf4/0"]  # no se vuelca la lista entera
    assert analysis["per_target"]["MYC"]["coverage"]["n_intersection"] == 50


def test_el_umbral_es_un_parametro_no_un_numero_a_dedo():
    flags = [0] * 50 + [1] * 5 + [0] * 45
    assert arp.degeneration_start(flags, window=50, threshold=0.05) == 51
    assert arp.degeneration_start(flags, window=50, threshold=0.20) is None


def test_lista_mas_corta_que_la_ventana_no_da_perfil():
    assert arp.density_profile([0, 1], window=50) == []
    with pytest.raises(TypeError):
        arp.density_profile([0, 1], window=None)
