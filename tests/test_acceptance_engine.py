"""Criterios de aceptacion del motor fisiologico y del integrador de ChR2.

1. Conservacion: el ATP y la toxina cierran su balance con error absoluto
   < 1e-9 tras 2.000 turnos consecutivos.
2. Estabilidad: el integrador de ChR2 no diverge ni produce NaN/inf hasta
   300 mW/mm^2 (y mas alla).

"Conservacion" aqui es balance cerrado, no stock constante: la celula sintetiza
ATP y recibe toxina, asi que lo que se exige es que todo cambio del stock este
explicado por un flujo registrado,

    atp_final   - atp_0   = sum(sintetizado) - sum(pagado)
    toxic_final - toxic_0 = sum(influx) - sum(drenado) - sum(desbordado)

sin que ningun clip cree o destruya masa. Ademas se prueba el caso cerrado en
sentido estricto (sin entradas): ahi la toxina solo puede bajar, y solo por lo
que se drena.

Los criterios 3 y 4 (persistencia y aislamiento de sesiones en
/commit_solution_v2) estan en tests/test_session_state.py.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from biolab.homeostasis import (
    CellularHomeostasisEngine,
    HomeostasisResult,
    HomeostasisState,
    HormoneDose,
)
from biolab.photobiology import OPSINS, simulate_chr2
from biolab.photobiology import photon_physics as pp

TOL = 1e-9
N_TURNS = 2_000

PROFILE = {
    "TP53": 5.0,
    "MYC": 6.0,
    "EGFR": 4.0,
    "GAPDH": 9.0,
    "MT-ND1": 9.0,
    "MT-CO1": 9.5,
    "MT-ATP6": 8.5,
    "GSTM1": 5.0,
    "NQO1": 5.5,
    "SOD2": 4.5,
    "NR3C1": 5.0,
    "INSR": 5.0,
    "THRB": 5.0,
}


@pytest.fixture(scope="module")
def engine():
    return CellularHomeostasisEngine(PROFILE)


def _run(engine, inputs, state=None):
    st = state or HomeostasisState()
    results: list[HomeostasisResult] = []
    for kw in inputs:
        r = engine.step(st, **kw)
        results.append(r)
        st = r.state_out
    return results


def _ledger_errors(results):
    """Error por turno y error acumulado de los dos balances."""
    atp_turn = tox_turn = 0.0
    atp0 = results[0].state_in.atp_stock
    tox0 = results[0].state_in.toxic_load
    synth = paid = influx = drained = overflow = 0.0
    for r in results:
        a_in, a_out = r.state_in.atp_stock, r.state_out.atp_stock
        t_in, t_out = r.state_in.toxic_load, r.state_out.toxic_load
        atp_turn = max(atp_turn, abs(a_out - (a_in + r.atp_synthesized - r.cost.total)))
        tox_turn = max(tox_turn, abs(t_out - (t_in + r.toxic_influx - r.toxic_drained - r.toxic_overflow)))
        synth += r.atp_synthesized
        paid += r.cost.total
        influx += r.toxic_influx
        drained += r.toxic_drained
        overflow += r.toxic_overflow
    atp_cum = abs(results[-1].state_out.atp_stock - (atp0 + synth - paid))
    tox_cum = abs(results[-1].state_out.toxic_load - (tox0 + influx - drained - overflow))
    return atp_turn, tox_turn, atp_cum, tox_cum


def _random_inputs(seed, n=N_TURNS, with_hormones=True):
    """Rango duro a proposito: cargas ionicas de hasta 6 pools por turno fuerzan
    deficit, y la carga quimica fuerza desborde de toxina."""
    rng = np.random.default_rng(seed)
    out = []
    for t in range(n):
        doses = []
        if with_hormones and rng.random() < 0.05:
            h = ("cortisol", "insulin", "t3")[int(rng.integers(3))]
            doses = [HormoneDose(h, float(rng.uniform(0.2, 1.0)), t + 1, int(rng.integers(0, 4)))]
        out.append(
            dict(
                residual_magnitude=float(rng.uniform(0, 300)),
                charge_transfer_pc=float(rng.uniform(0, 3000)),
                phototoxicity=float(rng.uniform(0, 1)),
                chemical_burden=float(rng.uniform(0, 3)),
                boss_damage=float(rng.uniform(0, 1)) if rng.random() < 0.1 else 0.0,
                new_doses=doses,
            )
        )
    return out


# ------------------------------------------------- criterio 1: conservacion
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_balance_cerrado_2000_turnos_regimen_duro(engine, seed):
    results = _run(engine, _random_inputs(seed))
    atp_turn, tox_turn, atp_cum, tox_cum = _ledger_errors(results)
    assert atp_turn < TOL and tox_turn < TOL
    assert atp_cum < TOL, atp_cum
    assert tox_cum < TOL, tox_cum
    # el regimen duro de verdad ejercita deficit y desborde: si no, el test no
    # probaria las dos ramas que antes perdian o creaban masa
    assert any(r.atp_deficit > 0.0 for r in results)
    assert any(r.toxic_overflow > 0.0 for r in results)


def test_balance_cerrado_2000_turnos_regimen_de_juego(engine):
    """Gasto moderado y sostenido: sin deficit, el balance cierra igual."""
    inputs = [dict(residual_magnitude=60.0, charge_transfer_pc=400.0, phototoxicity=0.3, chemical_burden=0.6)] * N_TURNS
    _, _, atp_cum, tox_cum = _ledger_errors(_run(engine, inputs))
    assert atp_cum < TOL and tox_cum < TOL


def test_sistema_cerrado_sin_entradas(engine):
    """Sin entradas la toxina solo baja, y solo por lo drenado; el ATP solo
    cambia por sintesis y por el coste de esa detoxificacion."""
    start = HomeostasisState(atp_stock=0.4, toxic_load=0.9)
    results = _run(engine, [dict(residual_magnitude=0.0)] * N_TURNS, start)
    atp_turn, tox_turn, atp_cum, tox_cum = _ledger_errors(results)
    assert max(atp_turn, tox_turn, atp_cum, tox_cum) < TOL
    assert all(r.toxic_influx == 0.0 and r.toxic_overflow == 0.0 for r in results)
    tox = [r.state_out.toxic_load for r in results]
    assert all(b <= a for a, b in pairwise(tox))
    assert all(r.cost.ionic == 0.0 and r.cost.synthesis == 0.0 for r in results)


def test_sin_atp_no_se_paga_lo_que_no_hay(engine):
    """El caso que antes creaba ATP: la demanda supera stock + sintesis."""
    r = engine.step(HomeostasisState(atp_stock=0.3), residual_magnitude=50.0, charge_transfer_pc=5000.0)
    assert r.atp_deficit > 0.0
    assert r.cost.total == pytest.approx(r.state_in.atp_stock + r.atp_synthesized, abs=TOL)
    assert r.state_out.atp_stock == pytest.approx(0.0, abs=TOL)
    assert r.cost_demanded.total == pytest.approx(r.cost.total + r.atp_deficit, abs=TOL)


def test_el_racionamiento_es_proporcional(engine):
    r = engine.step(
        HomeostasisState(atp_stock=0.2, toxic_load=0.8), residual_magnitude=100.0, charge_transfer_pc=3000.0
    )
    ratio = r.cost.total / r.cost_demanded.total
    assert 0.0 < ratio < 1.0
    assert r.cost.ionic == pytest.approx(r.cost_demanded.ionic * ratio, rel=1e-12)
    assert r.cost.synthesis == pytest.approx(r.cost_demanded.synthesis * ratio, rel=1e-12)
    assert r.cost.detox == pytest.approx(r.cost_demanded.detox * ratio, rel=1e-12)


# ------------------------------------------------- criterio 2: estabilidad
IRRADIANCES = [0.0, 0.1, 1.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


@pytest.mark.parametrize("opsin", sorted(OPSINS))
@pytest.mark.parametrize("irr", IRRADIANCES)
@pytest.mark.parametrize("hz,duty", [(0.0, 1.0), (20.0, 0.25), (40.0, 0.75)])
def test_chr2_estable_sin_nan_ni_inf(opsin, irr, hz, duty):
    lam = OPSINS[opsin].lambda_peak_nm
    r = simulate_chr2(irr, lam, hz, duty, duration_s=0.5, opsin_name=opsin)
    for name in (
        "peak_current_pa",
        "steady_current_pa",
        "charge_transfer_pc",
        "peak_open_fraction",
        "mean_desensitized_fraction",
        "peak_depolarization_mv",
        "phototoxicity_index",
        "thermal_delta_k",
    ):
        assert math.isfinite(getattr(r, name)), name
    assert 0.0 <= r.peak_open_fraction <= 1.0
    assert 0.0 <= r.mean_desensitized_fraction <= 1.0
    assert 0.0 <= r.phototoxicity_index <= 1.0
    # el potencial queda acotado por los potenciales de inversion y reposo
    assert -100.0 < r.peak_depolarization_mv < 100.0


@pytest.mark.parametrize("irr", [1.0, 30.0, 300.0, 1000.0])
def test_el_propagador_conserva_la_probabilidad(irr):
    """Columnas que suman 1 y nada negativo, incluso con dt*k_on >> 1. Aplicado
    10.000 veces (1 s), la masa total sigue en 1 hasta el redondeo."""
    op = OPSINS["chr2_h134r"]
    k_on = op.sigma_eff_mm2 * pp.photon_flux(irr, 470.0) * pp.action_spectrum(470.0, op)
    assert k_on * pp.DT > 1.0 or irr < 30.0  # el regimen donde Euler fallaba
    p = pp._propagator(op, k_on, pp.DT)
    assert np.all(p >= 0.0)
    assert np.allclose(p.sum(axis=0), 1.0, atol=1e-15)
    x = np.array([1.0, 0.0, 0.0])
    for _ in range(10_000):
        x = p @ x
    assert np.all(np.isfinite(x)) and np.all(x >= 0.0)
    assert abs(x.sum() - 1.0) < 1e-12


def test_el_propagador_es_la_exponencial_exacta():
    """Contra expm calculada por diagonalizacion, un metodo independiente."""
    op = OPSINS["chr2_h134r"]
    k_on = 2.3e5
    a = np.array(
        [[-k_on, op.k_off, op.k_recover], [k_on, -op.k_off - op.k_desens, 0.0], [0.0, op.k_desens, -op.k_recover]]
    )
    w, v = np.linalg.eig(a)
    ref = (v @ np.diag(np.exp(w * pp.DT)) @ np.linalg.inv(v)).real
    assert np.allclose(pp._propagator(op, k_on, pp.DT), ref, atol=1e-10)


def test_convergencia_en_dt_a_300_mw():
    """Con el propagador exacto, dividir el paso a la mitad no cambia el
    resultado salvo por la discretizacion del pulso. Con Euler la fraccion
    desensibilizada salia 0.017 a dt y cambiaba al refinar."""
    a = simulate_chr2(300.0, 470, 20, 0.25, duration_s=1.0)
    b = simulate_chr2(300.0, 470, 20, 0.25, duration_s=1.0, dt=pp.DT / 2)
    assert a.mean_desensitized_fraction == pytest.approx(b.mean_desensitized_fraction, abs=2e-3)
    assert a.charge_transfer_pc == pytest.approx(b.charge_transfer_pc, rel=1e-2)
    assert a.mean_desensitized_fraction > 0.25


def test_mas_luz_no_desensibiliza_menos():
    """La firma del bug de Euler: D medio caia al subir la irradiancia."""
    d = [
        simulate_chr2(i, 470, 0, 1.0, duration_s=1.0).mean_desensitized_fraction
        for i in (1.0, 10.0, 30.0, 100.0, 300.0)
    ]
    assert all(b >= a - 1e-9 for a, b in pairwise(d))
