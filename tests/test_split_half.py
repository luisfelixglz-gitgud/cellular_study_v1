"""Techo de replica por mitades [paper M.3.1], la mitad alta de la puerta Go/No-Go."""

from __future__ import annotations

import numpy as np
import pytest

from biolab.split_half import MIN_CELLS, halves, split_half_upper_bound


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Metrica de juguete: correlacion entre los perfiles medios de cada mitad."""
    x, y = a.mean(axis=0), b.mean(axis=0)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def test_las_mitades_son_iguales_y_disjuntas():
    rng = np.random.default_rng(0)
    a, b, dropped = halves(10, rng)
    assert len(a) == len(b) == 5
    assert dropped == 0
    assert not set(a.tolist()) & set(b.tolist())


def test_con_numero_impar_se_descarta_una_celula_y_se_registra():
    """Partir 7 en 4 y 3 sesgaria el techo: la metrica depende del tamano de muestra."""
    rng = np.random.default_rng(0)
    a, b, dropped = halves(7, rng)
    assert len(a) == len(b) == 3
    assert dropped == 1


def test_la_celula_descartada_no_es_siempre_la_ultima():
    """El orden de las celulas en la matriz no es aleatorio, asi que descartar la
    ultima siempre introduciria un sesgo del fichero de entrada."""
    faltantes = set()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        a, b, _ = halves(9, rng)
        faltantes.add((set(range(9)) - set(a.tolist()) - set(b.tolist())).pop())
    assert len(faltantes) > 1


def test_el_techo_sale_de_varias_particiones_con_mediana_e_iqr():
    """Una sola particion es una muestra de tamano 1 del techo."""
    rng = np.random.default_rng(1)
    senal = rng.normal(size=50)
    obs = senal + rng.normal(scale=0.1, size=(40, 50))
    ub = split_half_upper_bound(obs, _corr, n_repeats=15)
    assert ub.measured
    assert len(ub.values) == 15
    assert ub.iqr is not None and ub.iqr >= 0.0
    assert 0.5 < ub.median <= 1.0


def test_mas_ruido_baja_el_techo():
    """El techo mide el ruido del experimento: si las celulas concuerdan menos
    entre si, el techo tiene que bajar."""
    rng = np.random.default_rng(2)
    senal = rng.normal(size=60)
    limpio = split_half_upper_bound(senal + rng.normal(scale=0.1, size=(60, 60)), _corr, seed=3)
    sucio = split_half_upper_bound(senal + rng.normal(scale=3.0, size=(60, 60)), _corr, seed=3)
    assert limpio.median > sucio.median


def test_pocas_celulas_no_dan_techo_inventado():
    """Regla cero: un valor ausente es None, nunca 0.0 ni 1.0."""
    obs = np.random.default_rng(0).normal(size=(MIN_CELLS - 1, 20))
    ub = split_half_upper_bound(obs, _corr)
    assert not ub.measured
    assert ub.median is None and ub.iqr is None
    assert "celulas observadas" in ub.reason


def test_si_la_metrica_nunca_es_evaluable_el_techo_es_none_con_motivo():
    obs = np.zeros((20, 10))  # sin varianza: _corr devuelve None
    ub = split_half_upper_bound(obs, _corr, n_repeats=5)
    assert not ub.measured
    assert ub.reason == "la metrica no fue evaluable en ninguna particion"
    assert ub.n_repeats == 5


def test_las_particiones_no_evaluables_no_cuentan_pero_se_ven():
    llamadas = {"n": 0}

    def metrica(a, b):
        llamadas["n"] += 1
        return None if llamadas["n"] % 2 else _corr(a, b)

    rng = np.random.default_rng(4)
    obs = rng.normal(size=30) + rng.normal(scale=0.2, size=(30, 30))
    ub = split_half_upper_bound(obs, metrica, n_repeats=10)
    assert ub.measured
    assert len(ub.values) == 5  # la mitad se descarto
    assert ub.n_repeats == 10


def test_un_valor_no_finito_de_la_metrica_se_descarta():
    rng = np.random.default_rng(5)
    obs = rng.normal(size=(20, 10))
    ub = split_half_upper_bound(obs, lambda a, b: float("inf"), n_repeats=4)
    assert not ub.measured


def test_el_mismo_seed_da_el_mismo_techo():
    rng = np.random.default_rng(6)
    obs = rng.normal(size=(24, 12))
    a = split_half_upper_bound(obs, _corr, seed=7)
    b = split_half_upper_bound(obs, _corr, seed=7)
    assert a.values == b.values


def test_una_matriz_que_no_es_celulas_por_genes_falla_ruidoso():
    with pytest.raises(ValueError, match="celulas x genes"):
        split_half_upper_bound(np.zeros(10), _corr)
