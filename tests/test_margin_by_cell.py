"""Margen contra el mean-shift por celula (RISK 14.3, descriptivo)."""

from __future__ import annotations

import numpy as np
import pytest

from scripts import margin_by_cell as mbc


def test_usa_la_combinacion_prerregistrada_de_confirm_truncation():
    """Si aqui se pudiese mover el tope, seria otra busqueda contra la misma verdad."""
    from scripts.confirm_truncation import CONVENCION, TOPE

    assert (mbc.TOPE, mbc.CONVENCION) == (TOPE, CONVENCION)


def test_comparar_da_una_pareja_por_combinacion_de_celulas():
    por_diana = {f"D{i}": {0: 0.01 * i, 1: 0.01 * i + 0.02, 2: 0.01 * i - 0.01} for i in range(12)}
    out = mbc.comparar(por_diana, [0, 1, 2])
    assert [p["celulas"] for p in out["parejas"]] == [[0, 1], [0, 2], [1, 2]]
    assert all(p["n_dianas"] == 12 for p in out["parejas"])


def test_comparar_detecta_una_celula_sistematicamente_mejor():
    por_diana = {f"D{i}": {0: 0.0 + i * 1e-4, 1: 0.05 + i * 1e-4} for i in range(20)}
    par = mbc.comparar(por_diana, [0, 1])["parejas"][0]
    assert par["mediana_diferencia"] == pytest.approx(-0.05)
    assert par["gana_la_primera"] == 0
    assert par["q_bh"] < 0.05


def test_comparar_ignora_las_dianas_sin_las_dos_celulas():
    por_diana = {"A": {0: 0.1, 1: 0.2}, "B": {0: 0.3}}
    assert mbc.comparar(por_diana, [0, 1])["parejas"][0]["n_dianas"] == 1


def test_comparar_sin_dianas_comunes_no_inventa_un_p():
    par = mbc.comparar({"A": {0: 0.1}}, [0, 1])["parejas"][0]
    assert par["n_dianas"] == 0
    assert par["mediana_diferencia"] is None
    assert par["wilcoxon"]["p"] is None


def test_el_minimo_de_dianas_esta_declarado():
    assert mbc.MIN_DIANAS >= 20
    assert np.isfinite(mbc.MIN_DIANAS)
