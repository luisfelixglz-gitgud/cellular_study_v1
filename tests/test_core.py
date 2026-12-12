import numpy as np
import pytest

from biolab.boss import (
    I_HARD,
    DegenerateScaleError,
    robust_scale,
    robust_z,
    score_epistasis,
    score_instability,
    trigger_boss_encounter,
)
from biolab.contracts import Forecast, GeneResidual
from biolab.dataset import SPLITS, assign_split


def gr(sym, res, z, snr=5.0, deg=0.3, cl=0):
    return GeneResidual(
        gene_symbol=sym,
        delta_combo=1.0 + res,
        delta_additive=1.0,
        residual=res,
        robust_z=z,
        snr=snr,
        network_degree=deg,
        embed_cluster=cl,
    )


def fc(med, spread, thr, direction="below", h=12):
    m = np.linspace(med[0], med[1], h)
    s = np.linspace(spread[0], spread[1], h)
    return Forecast(
        series_id="viability",
        history=[1.0] * 8,
        quantiles=[[float(a - b), float(a), float(a + b)] for a, b in zip(m, s, strict=True)],
        critical_threshold=thr,
        threshold_direction=direction,
    )


# ---- escala robusta
def test_mad_normal():
    v = np.array([0.0, 1.0, -1.0, 2.0, -2.0, 0.5])
    assert robust_scale(v) == pytest.approx(1.4826 * 1.0, rel=1e-6)  # MAD=1.0


def test_mad_colapsa_en_vector_esparso_y_usa_soporte():
    v = np.zeros(20)
    v[[0, 3, 7, 11]] = [2.4, 6.2, 2.6, -3.2]
    assert robust_scale(v) > 0.0  # no divide por cero
    assert np.isfinite(robust_z(v)).all()


def test_sin_escala_estimable_devuelve_zeros():
    assert robust_scale(np.zeros(10)) == 0.0
    with pytest.raises(DegenerateScaleError, match="escala robusta nula"):
        robust_z(np.zeros(10))
    with pytest.raises(DegenerateScaleError):
        robust_z(np.full(10, 3.0))
    with pytest.raises(DegenerateScaleError):
        robust_z(np.array([]))
    assert (robust_z(np.zeros(10), strict=False) == 0).all()


# ---- epistasis
def test_epistasis_requiere_snr():
    ruidosos = [gr(f"G{i}", 1.0, 9.0, snr=0.5) for i in range(6)]
    assert score_epistasis(ruidosos).n_significant == 0


def test_epistasis_normalizada_acotada():
    r = score_epistasis([gr(f"G{i}", 50.0, 20.0) for i in range(5)])
    assert 0.0 <= r.e_norm < 1.0


# ---- inestabilidad
def test_banda_estable_no_dispara():
    i = score_instability([fc((0.95, 0.92), (0.02, 0.03), thr=0.40)])
    assert i.i_norm < 0.1 and i.t_critical is None


def test_colapso_claro_dispara_duro():
    i = score_instability([fc((0.95, 0.10), (0.02, 0.05), thr=0.40)])
    assert i.i_norm >= I_HARD and i.t_critical is not None


def test_direccion_above():
    i = score_instability([fc((1.0, 5.0), (0.05, 0.1), thr=2.5, direction="above")])
    assert i.i_norm >= I_HARD


def test_ensanchamiento_cuenta_aunque_la_mediana_no_se_mueva():
    plano = score_instability([fc((0.95, 0.95), (0.01, 0.02), thr=-10.0)])
    abierto = score_instability([fc((0.95, 0.95), (0.01, 0.40), thr=-10.0)])
    assert abierto.widening > plano.widening


# ---- trigger
def test_ruido_no_dispara():
    res = [gr(f"G{i}", 0.05, 1.0, snr=1.0) for i in range(8)]
    e = trigger_boss_encounter(res, fc((0.95, 0.93), (0.02, 0.03), thr=0.40))
    assert not e.triggered and e.boss is None


def test_epistasis_fuerte_dispara_y_es_determinista():
    res = [
        gr("A", 3.0, 9.0, deg=0.9, cl=0),
        gr("B", -2.5, -7.0, deg=0.2, cl=1),
        gr("C", 2.0, 6.0, deg=0.5, cl=2),
        gr("D", 1.5, 5.0, deg=0.1, cl=3),
        gr("E", 1.0, 4.0, deg=0.4, cl=4),
    ]
    f = fc((0.95, 0.50), (0.02, 0.15), thr=0.40)
    a = trigger_boss_encounter(res, f)
    b = trigger_boss_encounter(res, f)
    assert a.triggered and a.boss is not None
    assert (a.boss.hp, a.boss.attack, a.boss.defense, a.boss.speed) == (
        b.boss.hp,
        b.boss.attack,
        b.boss.defense,
        b.boss.speed,
    )
    assert a.boss.weak_point != a.boss.core_gene
    assert 1 <= a.boss.phases <= 4
    assert len(a.boss.minions) == 4


def test_orden_de_genes_no_cambia_el_boss():
    res = [gr("A", 3.0, 9.0), gr("B", -2.5, -7.0), gr("C", 2.0, 6.0), gr("D", 1.5, 5.0), gr("E", 1.0, 4.0)]
    f = fc((0.95, 0.50), (0.02, 0.15), thr=0.40)
    a = trigger_boss_encounter(res, f).boss
    b = trigger_boss_encounter(list(reversed(res)), f).boss
    assert (a.name, a.hp, a.attack) == (b.name, b.hp, b.attack)


def test_sin_forecast_solo_eje_genetico():
    res = [gr(f"G{i}", 3.0, 9.0) for i in range(5)]
    e = trigger_boss_encounter(res, [])
    assert e.instability.i_norm == 0.0


def test_colapso_dispara_aunque_sea_aditivo():
    res = [gr(f"G{i}", 0.01, 0.5, snr=1.0) for i in range(8)]
    e = trigger_boss_encounter(res, fc((0.95, 0.05), (0.02, 0.05), thr=0.40))
    assert e.triggered and e.reason == "inestabilidad_critica"


# ---- dataset
def test_split_determinista_y_sin_fuga_por_orden():
    assert assign_split("TP53:silence_full:1.00+MYC:amplify:0.70") == assign_split(
        "MYC:amplify:0.70+TP53:silence_full:1.00"
    )


def test_split_distribucion_razonable():
    keys = [f"G{i}:silence_full:1.00" for i in range(4000)]
    counts = {n: 0 for n, _ in SPLITS}
    for k in keys:
        counts[assign_split(k)] += 1
    assert 0.76 < counts["train"] / len(keys) < 0.84
    assert counts["test"] > 0 and counts["val"] > 0
