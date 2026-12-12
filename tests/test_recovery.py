"""Metricas del Normalized Recovery (biolab/recovery.py). Solo numpy, sin modelo."""

from __future__ import annotations

import numpy as np
import pytest

from biolab.recovery import (
    PUBLISHED_K562,
    delta_from_means,
    infer_mean_scale,
    mean_shift_delta,
    normalized_recovery,
    pearson,
    spearman,
    truth_delta,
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


def test_la_conversion_lleva_el_log2fc_a_la_escala_del_informe():
    """El informe correlaciona diferencias de log1p, no cocientes. Un gen que
    duplica su expresion tiene log2FC 1, y su delta en log1p depende del control."""
    ctrl = np.log1p(np.array([100.0, 10.0, 1.0]))
    delta = truth_delta(np.array([1.0, 1.0, 1.0]), ctrl)
    esperado = np.log1p(np.array([200.0, 20.0, 2.0])) - ctrl
    assert np.allclose(delta, esperado)
    # Y no es constante: ese es justo el motivo por el que mezclar escalas rompe
    # la correlacion.
    assert delta[0] > delta[2]


def test_sin_cambio_el_delta_convertido_es_cero():
    ctrl = np.log1p(np.array([100.0, 0.0]))
    delta = truth_delta(np.array([0.0, 0.0]), ctrl)
    assert np.allclose(delta, 0.0)


def test_un_gen_con_control_cero_no_puede_subir_en_esta_escala():
    """Limite declarado de la conversion: el cociente multiplica, y 0 por
    cualquier cosa es 0. Un gen inducido desde cero queda invisible."""
    delta = truth_delta(np.array([5.0]), np.array([0.0]))
    assert delta.tolist() == [0.0]


def test_la_escala_de_las_medias_se_infiere_de_la_profundidad():
    assert infer_mean_scale(1e6)[1] == "cpm"
    assert infer_mean_scale(12142.0)[1] == "profundidad_informe"
    assert infer_mean_scale(1.0)[1] == "fraccion"
    # Y el factor lleva de CPM a la profundidad del informe.
    assert infer_mean_scale(1e6)[0] == pytest.approx(12142.0 / 1e6)


def test_una_profundidad_irreconocible_no_inventa_conversion():
    factor, etiqueta = infer_mean_scale(37.0)
    assert factor == 1.0 and etiqueta.startswith("desconocida")
    assert infer_mean_scale(0.0) == (1.0, "desconocida")


def test_el_delta_de_la_verdad_sale_de_sus_propias_medias():
    """Con las medias absolutas no hace falta nuestra celula control, y un gen
    inducido desde cero si se ve, al contrario que convirtiendo el log2FC."""
    d = delta_from_means(np.array([200.0, 0.0]), np.array([100.0, 0.0]), 1.0)
    assert d[0] == pytest.approx(np.log1p(200.0) - np.log1p(100.0))
    assert d[1] == 0.0
    subido = delta_from_means(np.array([50.0]), np.array([0.0]), 1.0)
    assert subido[0] > 0.0
