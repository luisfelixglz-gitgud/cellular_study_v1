"""Prueba intra celula contra inter celula (RISK 11 y 13.5)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from biolab import recovery as rec
from scripts import cell_consistency as cc


def test_mann_whitney_separa_dos_grupos_claramente_distintos():
    r = rec.mann_whitney_u(list(range(20)), list(range(100, 120)))
    assert r["p"] is not None and r["p"] < 1e-6


def test_mann_whitney_no_ve_diferencia_entre_grupos_iguales():
    r = rec.mann_whitney_u([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    assert r["p"] > 0.9


def test_mann_whitney_devuelve_none_sin_datos():
    assert rec.mann_whitney_u([], [1, 2, 3])["p"] is None


def test_mann_whitney_devuelve_none_si_todo_es_igual():
    """Varianza nula cero: un p inventado seria peor que ninguno."""
    assert rec.mann_whitney_u([2, 2, 2], [2, 2])["p"] is None


def test_mann_whitney_es_simetrico_en_el_p():
    a, b = [1, 5, 3, 9, 2], [4, 7, 6, 8, 10]
    assert rec.mann_whitney_u(a, b)["p"] == pytest.approx(rec.mann_whitney_u(b, a)["p"])


def test_bh_fdr_conserva_el_orden_y_las_posiciones():
    q = cc.bh_fdr([0.01, 0.04, None, 0.2])
    assert q[2] is None
    assert q[0] <= q[1] <= q[3]
    assert q[0] == pytest.approx(0.03)


def test_bh_fdr_sin_ningun_p():
    assert cc.bh_fdr([None, None]) == [None, None]


def test_equilibrar_toma_las_primeras_de_cada_celula_por_semilla():
    filas = [
        {"celda": 0, "seed": 0},
        {"celda": 0, "seed": 3},
        {"celda": 0, "seed": 6},
        {"celda": 0, "seed": 9},
        {"celda": 1, "seed": 1},
        {"celda": 1, "seed": 4},
        {"celda": 2, "seed": 11},
        {"celda": 2, "seed": 14},
    ]
    salida = cc.equilibrar(filas, 2)
    assert [(f["celda"], f["seed"]) for f in salida] == [(0, 0), (0, 3), (1, 1), (1, 4), (2, 11), (2, 14)]


def test_equilibrar_no_rellena_una_celula_que_tiene_menos():
    filas = [{"celda": 0, "seed": 0}, {"celda": 1, "seed": 1}]
    assert len(cc.equilibrar(filas, 2)) == 2


def test_parejas_separa_intra_de_inter(monkeypatch):
    monkeypatch.setattr(cc, "pair_metrics", lambda a, b: {"sign_agreement": 1.0})
    parsed = [{"celda": 0}, {"celda": 0}, {"celda": 1}, {"celda": 2}]
    intra, inter = cc.parejas(parsed)
    assert (len(intra), len(inter)) == (1, 5)


def test_parejas_con_2_por_celula_y_3_celulas_da_3_intra_y_12_inter(monkeypatch):
    """El diseno de RISK 11: cada celula aporta un par intra."""
    monkeypatch.setattr(cc, "pair_metrics", lambda a, b: {"sign_agreement": 1.0})
    parsed = [{"celda": c} for c in (0, 0, 1, 1, 2, 2)]
    intra, inter = cc.parejas(parsed)
    assert (len(intra), len(inter)) == (3, 12)


def test_replicas_por_diana_ordena_por_semilla_y_salta_las_no_aprovechables(tmp_path):
    (tmp_path / "CYCS.json").write_text(
        json.dumps(
            {
                "target": "CYCS",
                "replicates": [
                    {"seed": 4, "cell_idx": 1, "stats": {"usable": True}, "text": "+A -B"},
                    {"seed": 0, "cell_idx": 0, "stats": {"usable": True}, "text": "+A -B"},
                    {"seed": 2, "cell_idx": 2, "stats": {"usable": False}, "text": "+A -B"},
                ],
            }
        ),
        encoding="utf-8",
    )
    out = cc.replicas_por_diana(tmp_path)
    assert [(f["seed"], f["celda"]) for f in out["CYCS"]] == [(0, 0), (4, 1)]


def test_replicas_por_diana_atribuye_las_filas_viejas_al_defecto(tmp_path):
    (tmp_path / "CYCS.json").write_text(
        json.dumps({"target": "CYCS", "replicates": [{"seed": 0, "stats": {"usable": True}, "text": "+A"}]}),
        encoding="utf-8",
    )
    assert cc.replicas_por_diana(tmp_path, defecto=7)["CYCS"][0]["celda"] == 7


def test_contraste_marca_la_metrica_que_separa(monkeypatch):
    intra = [{m: 0.9 for m in cc.METRICAS} for _ in range(30)]
    inter = [{m: 0.1 for m in cc.METRICAS} for _ in range(30)]
    for i, f in enumerate(intra):
        f["sign_agreement"] = 0.9 + i * 1e-3
    for i, f in enumerate(inter):
        f["sign_agreement"] = 0.1 + i * 1e-3
    out = cc.contraste(intra, inter)
    assert out["sign_agreement"]["medianas"]["intra_menos_inter"] > 0
    assert out["sign_agreement"]["q_bh"] < 0.05


def test_una_sola_celula_no_produce_parejas_inter(monkeypatch):
    monkeypatch.setattr(cc, "pair_metrics", lambda a, b: {"sign_agreement": 1.0})
    intra, inter = cc.parejas([{"celda": 0}, {"celda": 0}, {"celda": 0}])
    assert (len(intra), len(inter)) == (3, 0)


def test_la_primaria_esta_fijada_en_dos_por_celula():
    assert cc.POR_CELULA == 2
    assert np.isclose(cc.ALFA, 0.05)
