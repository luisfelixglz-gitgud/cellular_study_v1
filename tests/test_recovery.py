"""Metricas del Normalized Recovery (biolab/recovery.py). Solo numpy, sin modelo."""

from __future__ import annotations

import numpy as np
import pytest

from biolab.recovery import (
    PUBLISHED_K562,
    mean_shift_delta,
    normalized_recovery,
    pearson,
    spearman,
)


def test_pearson_no_cambia_con_un_factor_de_unidades():
    """Es la propiedad que nos permite comparar nuestro delta en logaritmo
    natural con una verdad en log2: Pearson es invariante al reescalado lineal
    positivo. Lo que NO arregla es el desplazamiento de log1p."""
    x = np.array([1.0, -2.0, 3.0, 0.5])
    y = np.array([0.9, -1.8, 3.3, 0.2])
    assert pearson(x, y).value == pytest.approx(pearson(x / np.log(2), y).value)


def test_un_vector_constante_no_da_correlacion_inventada():
    s = pearson(np.ones(5), np.arange(5.0))
    assert s.value is None and "constante" in s.reason


def test_los_nan_se_excluyen_y_se_cuenta_cuantos_genes_quedaron():
    x = np.array([1.0, np.nan, 3.0, 4.0])
    y = np.array([1.0, 2.0, np.nan, 4.0])
    s = pearson(x, y)
    assert s.n_genes == 2 and s.value is None  # menos de 3: no se calcula


def test_spearman_aguanta_cualquier_reescalado_monotono():
    x = np.array([1.0, 2.0, 3.0, 10.0])
    y = np.array([2.0, 4.0, 6.0, 20.0])
    assert spearman(x, y).value == pytest.approx(1.0)
    assert spearman(x, np.log1p(y)).value == pytest.approx(1.0)


def test_spearman_con_empates_usa_rangos_medios():
    assert spearman(np.array([1.0, 1.0, 2.0, 3.0]), np.array([5.0, 5.0, 6.0, 7.0])).value == pytest.approx(1.0)


# ------------------------------------------------------------ Ec. M.13
def test_el_cero_del_nr_es_el_control_y_el_uno_el_techo():
    p = PUBLISHED_K562["pearson_delta"]
    assert normalized_recovery(p["control"], p["control"], p["upper"]) == pytest.approx(0.0)
    assert normalized_recovery(p["upper"], p["control"], p["upper"]) == pytest.approx(1.0)


def test_los_numeros_publicados_reproducen_el_nr_de_la_revision():
    """CellGemma 0.503 y mean-shift 0.374 en Pearson Delta para "Unseen Gene:
    K562". Si esto falla, es que se tocaron las constantes publicadas."""
    p = PUBLISHED_K562["pearson_delta"]
    assert normalized_recovery(p["cellgemma"], p["control"], p["upper"]) == pytest.approx(0.503, abs=5e-4)
    assert normalized_recovery(p["mean_shift"], p["control"], p["upper"]) == pytest.approx(0.374, abs=5e-4)


def test_una_metrica_donde_menos_es_mejor_niega_los_dos_terminos():
    assert normalized_recovery(0.5, 1.0, 0.0, higher_is_better=False) == pytest.approx(0.5)


def test_una_metrica_ausente_no_se_convierte_en_cero():
    assert normalized_recovery(None, 0.0, 1.0) is None


# ------------------------------------------------------------ mean-shift
def test_el_delta_del_mean_shift_no_es_el_mean_delta_por_el_recorte_en_cero():
    """x_base = max(0, x_ctrl + mean_delta): donde el control es menor que el
    desplazamiento negativo, el delta efectivo es solo -x_ctrl."""
    ctrl = np.array([0.1, 2.0])
    md = np.array([-1.0, -1.0])
    assert mean_shift_delta(md, ctrl).tolist() == pytest.approx([-0.1, -1.0])


def test_sin_recorte_el_delta_del_mean_shift_es_el_mean_delta():
    ctrl = np.array([5.0, 5.0])
    md = np.array([0.5, -0.5])
    assert mean_shift_delta(md, ctrl).tolist() == pytest.approx(md.tolist())
