"""PR A: suelo de atenuacion (A1), dosis repetidas (A2), fototoxicidad del
combo (A3), entradas no finitas y validacion de la API (decision 7).

Incluye como regresion los hallazgos de las pruebas de estres s1-s3
(/mnt/project-files/stress-tests/). Los de SQLite (s4, s5) van con el PR C.
"""
from __future__ import annotations

import itertools
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from biolab.contracts import PlayerAction
from biolab.homeostasis import (
    ATTENUATION_FLOOR, HORMONES, CellularHomeostasisEngine, HomeostasisState, HormoneDose,
)
from game_backend.adapter_v2 import combine_phototoxicity
from game_backend.server import HOMEOSTASIS_STORE, app

PROFILE = {
    "TP53": 5.0, "MYC": 6.0, "EGFR": 4.0, "GAPDH": 9.0,
    "MT-ND1": 9.0, "MT-CO1": 9.5, "MT-ATP6": 8.5,
    "GSTM1": 5.0, "NQO1": 5.5, "SOD2": 4.5,
}
NAN, INF = float("nan"), float("inf")


@pytest.fixture(scope="module")
def engine():
    return CellularHomeostasisEngine(PROFILE)


def _doses(*specs):
    return tuple(HormoneDose(h, lvl, 0, 0) for h, lvl in specs)


# ------------------------------------------------------------ A1: suelo
def test_el_suelo_se_cumple_con_cualquier_combinacion_hormonal(engine):
    """Barrido de los tres ejes con niveles 0 / 0.3 / 1 y cortisol apilado
    (hasta 20 dosis): antes el peor caso daba 0.00023."""
    sens = []
    for combo in itertools.product([0.0, 0.3, 1.0], repeat=3):
        doses = _doses(*[(h, lvl) for h, lvl in zip(HORMONES, combo) if lvl > 0])
        sens.append(engine.resolve_hormones(HomeostasisState(doses=doses), 0).receptor_sensitivity)
    for n in (2, 5, 20):
        doses = _doses(*[("cortisol", 1.0)] * n)
        sens.append(engine.resolve_hormones(HomeostasisState(doses=doses), 0).receptor_sensitivity)
    for s in sens:
        for atp, tox, strain in itertools.product([0.0, 0.05, 1.0], [0.0, 0.95, 1.0], [0.0, 0.9, 10.0]):
            assert engine.attenuation(atp, tox, s, strain) >= ATTENUATION_FLOOR


def test_el_suelo_se_cumple_en_step_con_cortisol(engine):
    st = HomeostasisState(atp_stock=0.01, toxic_load=1.0, doses=_doses(("cortisol", 1.0)))
    r = engine.step(st, residual_magnitude=200.0, charge_transfer_pc=10_000.0)
    assert r.transcriptional_attenuation >= ATTENUATION_FLOOR


def _attenuation_main(atp, toxic, sens, strain):
    """Copia literal de la formula de main (suelo ANTES de la sensibilidad)."""
    from biolab.homeostasis import ATP_COLLAPSE, STRAIN_FREE, TOXIC_COLLAPSE
    f_atp = float(np.clip(atp / (atp + ATP_COLLAPSE), 0.0, 1.0)) / (1.0 / (1.0 + ATP_COLLAPSE))
    f_atp = max(float(np.clip(f_atp, 0.0, 1.0)), 0.05)
    f_tox = float(np.clip(1.0 - max(0.0, toxic - 0.5) / (TOXIC_COLLAPSE - 0.5 + 1e-9), 0.0, 1.0))
    f_str = 1.0
    if strain > STRAIN_FREE:
        f_str = float(np.clip(1.0 - (strain - STRAIN_FREE) / (1.0 - STRAIN_FREE), 0.05, 1.0))
    f_tox = max(f_tox, 0.05)
    return float(max(f_atp * f_tox * f_str, ATTENUATION_FLOOR) * sens)


def test_sin_hormonas_la_atenuacion_no_cambia(engine):
    """Regresion: con sensibilidad 1 mover el suelo no cambia ningun valor."""
    for atp, tox, strain in itertools.product(np.linspace(0, 1, 11), np.linspace(0, 1, 11),
                                              [0.0, 0.5, 0.8, 1.0, 5.0]):
        assert engine.attenuation(atp, tox, 1.0, strain) == pytest.approx(
            _attenuation_main(atp, tox, 1.0, strain), abs=1e-12)


# ------------------------------------------------------------ A2: dosis
@pytest.mark.parametrize("hormone", sorted(HORMONES))
def test_n_dosis_nunca_superan_una_dosis_plena(engine, hormone):
    full = engine.resolve_hormones(HomeostasisState(doses=_doses((hormone, 1.0))), 0)
    for n in range(1, 21):
        h = engine.resolve_hormones(HomeostasisState(doses=_doses(*[(hormone, 1.0)] * n)), 0)
        assert h.atp_synth_gain == pytest.approx(full.atp_synth_gain, abs=1e-12)
        assert h.cost_gain == pytest.approx(full.cost_gain, abs=1e-12)
        assert h.receptor_sensitivity == pytest.approx(full.receptor_sensitivity, abs=1e-12)
        assert h.active == (hormone,)


@pytest.mark.parametrize("level", [0.1, 0.5, 0.6, 1.0])
@pytest.mark.parametrize("hormone", sorted(HORMONES))
def test_una_dosis_da_lo_mismo_que_antes(engine, hormone, level):
    """Regresion: con una sola dosis, interpolacion lineal entre 1 y el efecto
    pleno, exactamente como en main."""
    spec = HORMONES[hormone]
    h = engine.resolve_hormones(HomeostasisState(doses=_doses((hormone, level))), 0)
    assert h.atp_synth_gain == pytest.approx(1 + level * (spec.atp_synth_gain - 1), abs=1e-12)
    assert h.cost_gain == pytest.approx(1 + level * (spec.cost_gain - 1), abs=1e-12)
    assert h.receptor_sensitivity == pytest.approx(1 + level * (spec.receptor_sensitivity - 1), abs=1e-12)


def test_dos_medias_dosis_igualan_una_plena(engine):
    h = engine.resolve_hormones(HomeostasisState(doses=_doses(("insulin", 0.5), ("insulin", 0.5))), 0)
    assert h.atp_synth_gain == pytest.approx(HORMONES["insulin"].atp_synth_gain, abs=1e-12)


def test_las_dosis_se_podan_y_las_pendientes_no(engine):
    st = HomeostasisState()
    for t in range(1, 501):
        st = engine.step(st, residual_magnitude=5.0,
                         new_doses=[HormoneDose("cortisol", 0.5, t, 2)]).state_out
    assert len(st.doses) <= 25          # antes: 500
    # una dosis con retardo largo sigue guardada aunque su peso sea 0 hoy
    st = engine.step(HomeostasisState(), residual_magnitude=0.0,
                     new_doses=[HormoneDose("t3", 1.0, 1, 12)]).state_out
    for _ in range(10):
        st = engine.step(st, residual_magnitude=0.0).state_out
    assert len(st.doses) == 1
    assert engine.resolve_hormones(st, 13).active == ("t3",)


@pytest.mark.parametrize("level", [0.0, -1.0, 1.5, 50.0, NAN, INF])
def test_hormonedose_rechaza_niveles_imposibles(level):
    with pytest.raises(ValueError):
        HormoneDose("insulin", level, 0, 0)


def test_hormonedose_rechaza_retardo_negativo():
    with pytest.raises(ValueError):
        HormoneDose("t3", 1.0, 10, -5)


# ------------------------------------------------------------ A3: fototoxicidad
def test_union_propiedades():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        ps = list(rng.uniform(0, 1, size=int(rng.integers(1, 6))))
        u = combine_phototoxicity(ps)
        assert max(ps) - 1e-12 <= u <= 1.0
        assert u <= sum(ps) + 1e-12
        assert u == pytest.approx(combine_phototoxicity(list(reversed(ps))), abs=1e-15)


def test_union_valores_de_referencia():
    assert combine_phototoxicity([]) == 0.0
    assert combine_phototoxicity([0.1, 0.1]) == pytest.approx(0.19)
    assert combine_phototoxicity([0.618, 0.618]) == pytest.approx(0.854, abs=1e-3)
    assert combine_phototoxicity([1.0, 0.3]) == 1.0
    assert combine_phototoxicity([1.2, -0.2]) == 1.0     # recorte a [0, 1]


@pytest.mark.parametrize("bad", [[NAN, 0.3], [0.3, NAN], [INF, 0.1]])
def test_union_rechaza_no_finitos(bad):
    with pytest.raises(ValueError):
        combine_phototoxicity(bad)


# ------------------------------------------------------------ valores finitos
@pytest.mark.parametrize("field", ["residual_magnitude", "charge_transfer_pc", "phototoxicity",
                                   "chemical_burden", "boss_damage"])
@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_step_rechaza_entradas_no_finitas(engine, field, bad):
    kw = {"residual_magnitude": 1.0, field: bad}
    with pytest.raises(ValueError, match="no finitas"):
        engine.step(HomeostasisState(), **kw)


@pytest.mark.parametrize("bad", [NAN, INF])
def test_step_rechaza_estado_no_finito(engine, bad):
    with pytest.raises(ValueError, match="no finitas"):
        engine.step(HomeostasisState(atp_stock=bad), residual_magnitude=1.0)
    with pytest.raises(ValueError, match="no finitas"):
        engine.step(HomeostasisState(toxic_load=bad), residual_magnitude=1.0)


# ------------------------------------------------------------ decision 7: API
def _action(**kw):
    d = dict(session_id=str(uuid4()), player_id="p", turn=1, rng_seed=1, client_version="t",
             context={"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
             perturbations=[{"gene_symbol": "TP53", "mode": "silence_full"}])
    d.update(kw)
    return d


def _endo(gene, hormone):
    return {"gene_symbol": gene, "mode": "endocrine", "endocrine": {"hormone": hormone}}


@pytest.mark.parametrize("turn", [0, -1, 10_001, 32_768, 2**40])
def test_api_rechaza_turnos_fuera_de_rango(turn):
    with pytest.raises(ValidationError):
        PlayerAction.model_validate(_action(turn=turn))


@pytest.mark.parametrize("turn", [1, 10_000])
def test_api_acepta_los_limites(turn):
    PlayerAction.model_validate(_action(turn=turn))


def test_api_rechaza_dos_dosis_de_la_misma_hormona():
    with pytest.raises(ValidationError, match="hormona repetida"):
        PlayerAction.model_validate(_action(perturbations=[_endo("AAA", "cortisol"),
                                                           _endo("BBB", "cortisol")]))
    PlayerAction.model_validate(_action(perturbations=[_endo("NR3C1", "cortisol"),
                                                       _endo("INSR", "insulin")]))


@pytest.mark.parametrize("field,value", [("player_id", ""), ("player_id", "x" * 129),
                                         ("player_id", "ñ" * 300_000),
                                         ("client_version", ""), ("client_version", "x" * 65)])
def test_api_acota_cadenas(field, value):
    with pytest.raises(ValidationError):
        PlayerAction.model_validate(_action(**{field: value}))


@pytest.mark.parametrize("turn", [0, 40_000, 2**40])
def test_endpoint_devuelve_422_y_no_500(monkeypatch, tmp_path, turn):
    """s2: turn=0 rompia la continuidad sin avisar y turn >= 32_768 daba 500."""
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path))
    HOMEOSTASIS_STORE.clear()
    body = {"action": _action(turn=turn), "outcome_label": "solved", "verified": True,
            "filter_clean": False}
    r = TestClient(app).post("/commit_solution_v2", json=body)
    assert r.status_code == 422
    assert not any(tmp_path.iterdir())
