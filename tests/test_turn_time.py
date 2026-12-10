"""PR A': turn_duration_s, cell_density e idle_turns en el motor.

1. Regresion BIT A BIT contra main con turn_duration_s = 1.0 (golden generado por
   scripts/gen_homeostasis_golden.py sobre main@9b98faa, antes de este cambio).
2. Continuidad en dt alrededor de los enteros (0.999 / 1.0 / 1.001, 2.0 +- eps).
3. Integracion exacta de los terminos lineales: componer subpasos = un paso.
4. Balances cerrados con subpasos.
5. cell_density neutra; idle_turns solo cuenta descansos.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import pytest

import scripts.gen_homeostasis_golden as gen
from biolab.homeostasis import (
    MAX_TURN_DURATION_S,
    CellularHomeostasisEngine,
    HomeostasisState,
    HormoneDose,
    _fraction_over,
    _substeps,
    ensure_physiology_genes,
)

REPO = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((REPO / "tests" / "golden" / "homeostasis_step_main.json").read_text(encoding="utf-8"))
PROFILE_PATH = REPO / "shared_data" / "basal_profiles.json"


@pytest.fixture(scope="module")
def profiles():
    ensure_physiology_genes(PROFILE_PATH)
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine(profiles):
    return CellularHomeostasisEngine(profiles["HEK293T"])


# ------------------------------------------------------ 1. regresion bit a bit
def test_golden_tiene_casos_de_todos_los_regimenes():
    assert len(GOLDEN) == 400
    profs = {g["case"]["profile"] for g in GOLDEN}
    assert profs == {"HEK293T", "K562", "none"}
    exp = [g["expected"] for g in GOLDEN]
    assert any(float.fromhex(e["scalars"]["atp_deficit"]) > 0 for e in exp)
    assert any(float.fromhex(e["scalars"]["toxic_overflow"]) > 0 for e in exp)
    assert any(e["state_out"]["collapse"] for e in exp)
    assert any(e["state_out"]["doses"] for e in exp)


@pytest.mark.parametrize("explicit", [False, True])
def test_dt_1_reproduce_main_bit_a_bit(profiles, explicit):
    """Con dt = 1.0 (por defecto o explicito) cada salida es IGUAL, no aproximada."""
    for g in GOLDEN:
        c = g["case"]
        eng = gen.build_engine(c["profile"], profiles)
        kw = {"turn_duration_s": 1.0} if explicit else {}
        res = eng.step(gen.state_from(c), **c["inputs"], new_doses=[HormoneDose(*d) for d in c["new_doses"]], **kw)
        assert gen.serialize(res) == g["expected"]


# ------------------------------------------------------------ 2. continuidad
def _outputs(engine, dt, **inputs):
    st = HomeostasisState(turn=3, atp_stock=0.55, toxic_load=0.6, doses=(HormoneDose("cortisol", 0.7, 2, 0),))
    r = engine.step(st, turn_duration_s=dt, **inputs)
    return (
        r.state_out.atp_stock,
        r.state_out.toxic_load,
        r.atp_synthesized,
        r.cost.total,
        r.toxic_drained,
        r.energetic_strain,
        r.transcriptional_attenuation,
    )


INPUTS = [
    {"residual_magnitude": 0.0},
    {"residual_magnitude": 12.0, "charge_transfer_pc": 80.0, "phototoxicity": 0.3},
    {"residual_magnitude": 60.0, "charge_transfer_pc": 400.0, "chemical_burden": 2.0},  # deficit
]


@pytest.mark.parametrize("inputs", INPUTS)
@pytest.mark.parametrize("k", [1.0, 2.0, 5.0])
def test_continuidad_en_los_enteros(engine, inputs, k):
    """Cambiar de numero de subpasos no puede introducir un salto: la diferencia
    entre k-eps, k y k+eps debe caer con eps (orden 1)."""
    at = _outputs(engine, k, **inputs)
    for eps in (1e-3, 1e-6):
        for dt in (k - eps, k + eps):
            near = _outputs(engine, dt, **inputs)
            for a, b in zip(at, near, strict=True):
                assert abs(a - b) <= 50 * eps, (k, dt, a, b)


def test_salto_medido_en_1(engine):
    """Numeros que se reportan en el PR: |salida(1.001) - salida(1.0)|."""
    for inputs in INPUTS:
        a = _outputs(engine, 1.0, **inputs)
        b = _outputs(engine, 1.001, **inputs)
        assert max(abs(x - y) for x, y in zip(a, b, strict=True)) < 2e-3


# ------------------------------------------------- 3. integracion exacta lineal
def test_fraccion_exponencial_compone():
    for f in (0.05, 0.45, 0.65, 0.9, 0.98):
        whole = _fraction_over(f, 1.0)
        assert math.isclose(whole, f, rel_tol=1e-14)
        half = _fraction_over(f, 0.5)
        assert math.isclose(1 - (1 - half) ** 2, f, rel_tol=1e-12)
        assert math.isclose(1 - (1 - _fraction_over(f, 0.3)) * (1 - _fraction_over(f, 0.7)), f, rel_tol=1e-12)
    assert _fraction_over(1.0, 0.5) == 1.0 and _fraction_over(0.0, 0.5) == 0.0


def test_subpasos_acotados_y_suman_dt():
    for dt in (1e-6, 0.25, 0.999, 1.0, 1.001, 2.5, 7.0, 59.9, 3600.0):
        s = _substeps(dt)
        assert all(0.0 < x <= 1.0 for x in s)
        assert math.isclose(sum(s), dt, rel_tol=1e-12)
    assert _substeps(1.0) == [1.0]
    assert _substeps(3.0) == [1.0, 1.0, 1.0]


def test_detox_pura_es_exponencial_exacta(engine):
    """Sin estimulo, con el ATP lleno y sin coste que racionar, la toxina cae por
    la fraccion de detox de cada subpaso: dos turnos de 1 s y uno de 2 s
    dan el mismo resultado si el coeficiente no cambia entre ellos."""
    st = HomeostasisState(turn=0, atp_stock=1.0, toxic_load=0.4)
    two = engine.step(st, residual_magnitude=0.0, turn_duration_s=2.0)
    one = engine.step(engine.step(st, residual_magnitude=0.0).state_out, residual_magnitude=0.0)
    assert math.isclose(two.state_out.toxic_load, one.state_out.toxic_load, rel_tol=1e-12)
    assert math.isclose(two.state_out.atp_stock, one.state_out.atp_stock, rel_tol=1e-12)


def test_dt_grande_relaja_y_no_diverge(engine):
    st = HomeostasisState(turn=0, atp_stock=0.05, toxic_load=0.95)
    for dt in (10.0, 600.0, MAX_TURN_DURATION_S):
        r = engine.step(st, residual_magnitude=0.0, turn_duration_s=dt)
        assert 0.0 <= r.state_out.atp_stock <= 1.0
        assert 0.0 <= r.state_out.toxic_load <= 1.0
        assert all(math.isfinite(v) for v in (r.energetic_strain, r.transcriptional_attenuation))
    long = engine.step(st, residual_magnitude=0.0, turn_duration_s=600.0)
    short = engine.step(st, residual_magnitude=0.0, turn_duration_s=1.0)
    assert long.state_out.toxic_load < short.state_out.toxic_load
    assert long.state_out.atp_stock > short.state_out.atp_stock


@pytest.mark.parametrize("dt", [0.0, -1.0, math.nan, math.inf, MAX_TURN_DURATION_S * 1.0001])
def test_dt_invalido_falla(engine, dt):
    with pytest.raises(ValueError):
        engine.step(HomeostasisState(), residual_magnitude=0.0, turn_duration_s=dt)


# --------------------------------------------------------- 4. balances cerrados
@pytest.mark.parametrize("dt", [0.37, 1.0, 2.5, 17.0])
@pytest.mark.parametrize("inputs", INPUTS)
def test_balance_cerrado_con_subpasos(engine, dt, inputs):
    st = HomeostasisState(turn=1, atp_stock=0.3, toxic_load=0.7)
    r = engine.step(st, turn_duration_s=dt, **inputs)
    atp = st.atp_stock + r.atp_synthesized - r.cost.total
    tox = st.toxic_load + r.toxic_influx - r.toxic_drained - r.toxic_overflow
    assert abs(r.state_out.atp_stock - atp) < 1e-9
    assert abs(r.state_out.toxic_load - tox) < 1e-9
    assert math.isclose(r.state_out.elapsed_s, st.elapsed_s + dt)


def test_balance_2000_turnos_con_dt_variable(engine):
    st = HomeostasisState()
    err_atp = err_tox = 0.0
    for i in range(2000):
        dt = (0.25, 1.0, 3.5, 1.0)[i % 4]
        inputs = INPUTS[i % 3]
        r = engine.step(st, turn_duration_s=dt, **inputs)
        err_atp = max(err_atp, abs(r.state_out.atp_stock - (st.atp_stock + r.atp_synthesized - r.cost.total)))
        err_tox = max(
            err_tox, abs(r.state_out.toxic_load - (st.toxic_load + r.toxic_influx - r.toxic_drained - r.toxic_overflow))
        )
        st = r.state_out
    assert err_atp < 1e-9 and err_tox < 1e-9


# ------------------------------------------------- 5. densidad y descanso
@pytest.mark.parametrize("density", [1e-6, 0.1, 0.5, 1.0])
def test_cell_density_es_neutra(engine, density):
    st = HomeostasisState(turn=2, atp_stock=0.4, toxic_load=0.5)
    base = engine.step(st, **INPUTS[1])
    r = engine.step(st, cell_density=density, **INPUTS[1])
    assert gen.serialize(r) == gen.serialize(base)
    assert r.state_out.cell_density == density


@pytest.mark.parametrize("density", [0.0, -0.1, 1.01, math.nan, math.inf])
def test_cell_density_fuera_de_rango(engine, density):
    with pytest.raises(ValueError):
        engine.step(HomeostasisState(), residual_magnitude=0.0, cell_density=density)


def test_idle_turns_solo_cuenta_descansos(engine):
    st = HomeostasisState()
    for _ in range(3):
        st = engine.step(st, residual_magnitude=0.0, rest=True).state_out
    assert st.idle_turns == 3
    # una dosis hormonal NO es descanso, aunque no haya perturbacion transcripcional
    dose = HormoneDose("insulin", 0.5, st.turn + 1, 1)
    st = engine.step(st, residual_magnitude=0.0, new_doses=[dose]).state_out
    assert st.idle_turns == 0
    st = engine.step(st, residual_magnitude=0.0, rest=True).state_out
    assert st.idle_turns == 1
    assert st.doses, "la dosis previa sigue en el estado durante el descanso"
    st = engine.step(st, **INPUTS[1]).state_out
    assert st.idle_turns == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"residual_magnitude": 1.0},
        {"residual_magnitude": 0.0, "charge_transfer_pc": 1.0},
        {"residual_magnitude": 0.0, "phototoxicity": 0.1},
        {"residual_magnitude": 0.0, "chemical_burden": 1.0},
        {"residual_magnitude": 0.0, "boss_damage": 0.1},
        {"residual_magnitude": 0.0, "new_doses": [HormoneDose("t3", 0.5, 1, 4)]},
    ],
)
def test_descanso_con_estimulo_falla(engine, bad):
    with pytest.raises(ValueError, match="descanso"):
        engine.step(HomeostasisState(), rest=True, **bad)


def test_descanso_recupera(engine):
    """Recuperacion medible: tras un turno de carga, el descanso sube el ATP y
    baja la toxina de forma monotona."""
    st = engine.step(HomeostasisState(), **INPUTS[2]).state_out
    atp, tox = [st.atp_stock], [st.toxic_load]
    for _ in range(10):
        st = engine.step(st, residual_magnitude=0.0, rest=True).state_out
        atp.append(st.atp_stock)
        tox.append(st.toxic_load)
    assert all(b >= a - 1e-12 for a, b in pairwise(atp))
    assert all(b <= a + 1e-12 for a, b in pairwise(tox))
    assert st.idle_turns == 10
