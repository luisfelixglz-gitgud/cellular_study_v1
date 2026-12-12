"""Analisis de la cola degenerada, sin GPU ni informe real."""

from __future__ import annotations

import importlib.util
import json

import pytest

from biolab.config import REPO_ROOT

# El criterio vive en biolab/degeneration.py: el script ya no lo reimplementa.
from biolab.degeneration import (
    degenerate_throughout,
    degeneration_start,
    density_profile,
    duplicate_flags,
    gene_sequence,
)

_spec = importlib.util.spec_from_file_location(
    "analyze_repeat_profile", REPO_ROOT / "scripts" / "analyze_repeat_profile.py"
)
arp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(arp)


def test_gene_sequence_mantiene_el_orden_y_los_repetidos():
    assert gene_sequence("+A -B +A ruido -C") == ["A", "B", "A", "C"]


def test_duplicate_flags_marca_solo_las_apariciones_posteriores():
    assert duplicate_flags(["A", "B", "A", "A"]) == [0, 0, 1, 1]


def test_density_profile_usa_ventanas_consecutivas_no_solapadas():
    flags = [0] * 10 + [1] * 10
    assert density_profile(flags, window=10) == [0.0, 1.0]


def test_degeneration_start_localiza_el_escalon():
    flags = [0] * 20 + [1] * 10  # limpia y luego degenerada
    assert degeneration_start(flags, window=10, threshold=0.5, min_segment=10) == 21


def test_sin_cola_degenerada_no_se_recorta_nada():
    """Una lista entera por debajo del umbral se conserva completa."""
    genes = [f"+G{i}" for i in range(400)]
    out = arp.analyze_replica(" ".join(genes), window=50)
    assert out["degeneration_start"] is None
    assert out["n_genes_prefix"] == out["n_genes"] == 400
    assert out["tail_rate"] is None


def test_el_prefijo_corta_donde_esta_el_escalon():
    limpia = [f"+G{i}" for i in range(200)]
    cola = ["+G0"] * 150
    out = arp.analyze_replica(" ".join(limpia + cola), window=50)
    assert out["degeneration_start"] == 201
    assert out["n_genes_prefix"] == 200
    assert out["duplicate_rate_prefix"] == 0.0
    assert out["tail_rate"] == 1.0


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
                "nf4/0": {"text": " ".join(f"+G{i}" for i in range(200))},
                "nf4/1": {"text": " ".join([f"+G{i}" for i in range(200)] + ["+G0"] * 150)},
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
    # El corte cae en un multiplo de la ventana: aqui el escalon esta justo en 201,
    # que es multiplo de 50, asi que no se pierde ningun gen valido. Cuando no lo
    # es, el corte cae en el multiplo anterior: recorta por el lado seguro.
    assert reps["nf4/1"]["degeneration_start"] == 201
    assert reps["nf4/1"]["n_genes_prefix"] == 200
    assert reps["nf4/1"]["tail_rate"] == 1.0
    assert "prefix_genes" not in reps["nf4/0"]  # no se vuelca la lista entera
    assert analysis["per_target"]["MYC"]["coverage"]["n_intersection"] == 200


def test_el_umbral_es_un_parametro_no_un_numero_a_dedo():
    flags = [0] * 200 + [1] * 20 + [0] * 180  # cola de 200 genes al 10 %
    assert degeneration_start(flags, window=50, threshold=0.05) == 201
    assert degeneration_start(flags, window=50, threshold=0.20) is None


def test_una_lista_degenerada_de_principio_a_fin_no_se_corta_en_el_gen_1():
    """Regresion del fallo opuesto: exigir solo "cola sucia" tiraria la lista entera.

    nf4/2 tiene tasa global 0.177; si el criterio devolviera el primer corte con la
    cola por encima del umbral, cortaria en el gen 1. Se exige el ESCALON, o sea
    prefijo limpio ademas de cola sucia.
    """
    flags = [1 if i % 5 == 0 else 0 for i in range(600)]  # 20 % homogeneo
    assert degeneration_start(flags, window=50) is None


def test_una_replica_limpia_con_repetidos_agrupados_por_azar_se_conserva():
    """Regresion de nf4/3, medida el 2026-12-11 y mal recortada por mi criterio viejo.

    649 genes, 8 repetidos (tasa 0.012), cerro con EOS. Cuatro de los ocho caen en
    la misma ventana de 50, que es lo que disparaba el umbral del 8 % por ventana y
    tiraba 299 genes validos. Ninguna cola de esta lista llega al 5 %.
    """
    flags = [0] * 649
    for i in (120, 240, 350, 360, 370, 380, 500, 600):
        flags[i] = 1
    assert sum(flags) == 8
    assert max(density_profile(flags, window=50)) >= 0.08  # el criterio viejo cortaba aqui
    assert degeneration_start(flags, window=50) is None


def test_degeneracion_progresiva_corta_donde_empieza_y_no_antes():
    """Forma de nf4/2: 700 genes al 1.6 % y luego 1348 al 26 %."""
    flags = [0] * 700 + [1 if i % 4 == 0 else 0 for i in range(1348)]
    for i in range(0, 700, 64):
        flags[i] = 1
    start = degeneration_start(flags, window=50)
    assert start is not None
    assert 650 <= start <= 750


def test_lista_mas_corta_que_la_ventana_no_da_perfil():
    assert density_profile([0, 1], window=50) == []
    with pytest.raises(TypeError):
        density_profile([0, 1], window=None)


def test_una_lista_sucia_desde_el_primer_gen_no_pasa_como_buena():
    """El agujero de exigir el escalon: degeneration_start devuelve None tanto en
    una lista limpia como en una sucia de principio a fin, y en el segundo caso
    devolver la lista entera la colaria como valida. Medido en la L4 el
    2026-12-12: con T=0.7 degenera la mitad de las replicas, asi que el caso es
    real y no teorico."""
    sucia = [1 if i % 5 == 0 else 0 for i in range(600)]  # 20 % homogeneo
    assert degeneration_start(sucia, window=50) is None
    assert degenerate_throughout(sucia) is True
    out = arp.analyze_replica(" ".join(["+G0"] * 3 + [f"+G{i}" for i in range(600)]), window=50)
    assert "degenerate_throughout" in out and "usable" in out

    limpia = [0] * 600
    assert degenerate_throughout(limpia) is False
    salida = arp.analyze_replica(" ".join(f"+G{i}" for i in range(600)), window=50)
    assert salida["degenerate_throughout"] is False
    assert salida["usable"] is True
    assert salida["n_genes_prefix"] == 600


def test_una_lista_corta_no_se_declara_degenerada_por_ruido():
    assert degenerate_throughout([1, 1, 1], threshold=0.05) is False
