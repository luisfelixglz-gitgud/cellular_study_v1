"""Memoria fisiologica entre turnos en /commit_solution_v2.

Antes de esto cada turno partia de una celula fresca: la toxina no acumulaba
entre turnos y una hormona con retardo >= 1 no llegaba nunca a actuar.
"""
from __future__ import annotations

from uuid import uuid4

import pyarrow.dataset as pads
import pytest
from fastapi.testclient import TestClient

from biolab.homeostasis import HomeostasisState
from game_backend.server import HOMEOSTASIS_STORE, app
from game_backend.session_state import SessionStateStore

ENV_KEYS = (
    "INFERENCE_BACKEND", "SYNTHETIC_SMOKE_TEST", "BIOLAB_DATASET_DIR",
    "BIOLAB_PLAYER_SALT", "CELLGEMMA_MODEL_ID", "CELLGEMMA_DEVICE",
)


# ------------------------------------------------------------ almacen (unidad)
def test_turno_1_parte_fresco_sin_aviso():
    st, warn = SessionStateStore().start_state("s", 1)
    assert st is None and warn is None


def test_el_turno_parte_del_estado_del_anterior():
    store = SessionStateStore()
    after_1 = HomeostasisState(turn=1, atp_stock=0.7, toxic_load=0.3)
    store.save("s", 1, after_1)
    st, warn = store.start_state("s", 2)
    assert st == after_1 and warn is None


def test_un_reintento_parte_del_mismo_estado():
    """Reenviar el turno 2 no debe encadenar sobre el estado que dejo el primer
    envio del turno 2: aplicaria la fisiologia dos veces."""
    store = SessionStateStore()
    after_1 = HomeostasisState(turn=1, atp_stock=0.7)
    store.save("s", 1, after_1)
    store.save("s", 2, HomeostasisState(turn=2, atp_stock=0.4))
    assert store.start_state("s", 2)[0] == after_1


def test_falta_el_turno_anterior_avisa():
    store = SessionStateStore()
    store.save("s", 1, HomeostasisState(turn=1))
    st, warn = store.start_state("s", 3)
    assert st is None and "turno 2" in warn


def test_las_sesiones_no_se_mezclan():
    store = SessionStateStore()
    store.save("a", 1, HomeostasisState(turn=1, atp_stock=0.5))
    assert store.start_state("b", 2)[0] is None


def test_memoria_acotada():
    store = SessionStateStore(max_sessions=2, turns_kept=2)
    for sid in ("a", "b", "c"):
        store.save(sid, 1, HomeostasisState(turn=1))
    assert len(store) == 2
    assert store.start_state("a", 2)[0] is None          # expulsada por LRU
    for t in (1, 2, 3):
        store.save("c", t, HomeostasisState(turn=t))
    assert store.start_state("c", 2)[0] is None          # turno 1 recortado
    assert store.start_state("c", 4)[0] is not None


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        SessionStateStore(max_sessions=0)


# ------------------------------------------------------------ endpoint (HTTP)
@pytest.fixture
def client(monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "solutions"))
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "test-salt")
    HOMEOSTASIS_STORE.clear()
    yield TestClient(app)
    HOMEOSTASIS_STORE.clear()


def _payload(session_id: str, turn: int, perturbations: list) -> dict:
    return {
        "action": {
            "schema_version": "1.1.0",
            "session_id": session_id,
            "player_id": "pytest-session",
            "turn": turn,
            "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
            "perturbations": perturbations,
            "horizon_steps": 8,
            "n_samples": 4,
            "rng_seed": 7,
            "client_version": "pytest",
        },
        "outcome_label": "solved",
        "reward": 1.0,
        "verified": True,
        "filter_clean": False,
    }


_OPTO = {
    "gene_symbol": "NFKB1", "mode": "optogenetic", "intensity": 1.0,
    "optics": {"wavelength_nm": 470.0, "power_mw": 80.0, "pulse_hz": 20.0,
               "duty_cycle": 0.6, "tissue_depth_mm": 0.5},
}
_DRUG = {"gene_symbol": "MTOR", "mode": "ligand", "chembl_id": "CHEMBL1431", "intensity": 0.9}


def _t3(delay: int) -> dict:
    return {"gene_symbol": "THRB", "mode": "endocrine", "intensity": 1.0,
            "endocrine": {"hormone": "t3", "level": 1.0, "delay_turns": delay}}


def _rows(tmp_path):
    return pads.dataset(tmp_path / "solutions", format="parquet",
                        partitioning="hive").to_table().to_pylist()


def test_dos_turnos_de_la_misma_sesion_comparten_estado(client, tmp_path):
    sid = str(uuid4())
    uno = client.post("/commit_solution_v2", json=_payload(sid, 1, [_OPTO, _DRUG]))
    dos = client.post("/commit_solution_v2", json=_payload(sid, 2, [_OPTO, _DRUG]))
    assert uno.status_code == 200 and dos.status_code == 200, dos.text
    assert uno.json()["homeostasis_carried"] is False
    assert dos.json()["homeostasis_carried"] is True
    assert dos.json()["homeostasis_warning"] is None

    by_turn = {r["turns_used"]: r for r in _rows(tmp_path)}
    assert by_turn[1]["toxic_load_initial"] == 0.0
    assert by_turn[2]["atp_initial"] == pytest.approx(by_turn[1]["atp_final"])
    assert by_turn[2]["toxic_load_initial"] == pytest.approx(by_turn[1]["toxic_load_final"])
    assert by_turn[2]["toxic_load_initial"] > 0.0


def test_la_hormona_con_retardo_llega_a_actuar(client, tmp_path):
    """El sintoma visible del bug: T3 con retardo 1 se quedaba en pending."""
    sid = str(uuid4())
    uno = client.post("/commit_solution_v2",
                      json=_payload(sid, 1, [_DRUG, _t3(delay=1)])).json()
    dos = client.post("/commit_solution_v2", json=_payload(sid, 2, [_DRUG])).json()
    assert uno["homeostasis_carried"] is False and dos["homeostasis_carried"] is True
    by_turn = {r["turns_used"]: r for r in _rows(tmp_path)}
    assert by_turn[1]["hormones_pending"] == ["t3"]
    assert by_turn[2]["hormones_active"] == ["t3"]
    assert by_turn[2]["thyroid_axis_mod"] > 0.0


def test_reintentar_un_turno_da_la_misma_fila(client, tmp_path):
    sid = str(uuid4())
    client.post("/commit_solution_v2", json=_payload(sid, 1, [_OPTO, _DRUG]))
    a = client.post("/commit_solution_v2", json=_payload(sid, 2, [_OPTO, _DRUG]))
    b = client.post("/commit_solution_v2", json=_payload(sid, 2, [_OPTO, _DRUG]))
    assert a.status_code == b.status_code == 200
    turno_2 = [r for r in _rows(tmp_path) if r["turns_used"] == 2]
    assert len(turno_2) == 2
    assert turno_2[0]["atp_initial"] == turno_2[1]["atp_initial"]
    assert turno_2[0]["atp_final"] == turno_2[1]["atp_final"]


def test_turno_sin_predecesor_parte_fresco_y_avisa(client, tmp_path):
    r = client.post("/commit_solution_v2", json=_payload(str(uuid4()), 5, [_OPTO, _DRUG]))
    assert r.status_code == 200
    body = r.json()
    assert body["homeostasis_carried"] is False
    assert "turno 4" in body["homeostasis_warning"]
    assert _rows(tmp_path)[0]["atp_initial"] == 1.0


def test_dos_sesiones_no_se_interfieren(client, tmp_path):
    """Criterio 4. La sesion A intercalada con B debe dar exactamente las mismas
    filas que A sola: si B tocara el estado de A, la segunda fila de A
    cambiaria."""
    leve = [_DRUG]
    dura = [_OPTO, {**_DRUG, "intensity": 1.0}]

    def estado(sid, turn):
        st, _ = HOMEOSTASIS_STORE.start_state(sid, turn + 1)
        return st

    # A sola
    HOMEOSTASIS_STORE.clear()
    sid_solo = str(uuid4())
    solo = []
    for t in (1, 2, 3):
        assert client.post("/commit_solution_v2",
                           json=_payload(sid_solo, t, leve)).status_code == 200
        solo.append(estado(sid_solo, t))

    # A intercalada con B, que gasta mucho mas
    HOMEOSTASIS_STORE.clear()
    sid_a, sid_b = str(uuid4()), str(uuid4())
    mix_a, mix_b = [], []
    for t in (1, 2, 3):
        assert client.post("/commit_solution_v2", json=_payload(sid_b, t, dura)).status_code == 200
        assert client.post("/commit_solution_v2", json=_payload(sid_a, t, leve)).status_code == 200
        mix_a.append(estado(sid_a, t))
        mix_b.append(estado(sid_b, t))

    # A no nota a B: mismo estado celular turno a turno
    for s, m in zip(solo, mix_a):
        assert (m.atp_stock, m.toxic_load, m.turn) == (s.atp_stock, s.toxic_load, s.turn)
    # y B de verdad era distinta: si no, el test no probaria nada
    assert mix_b[-1].toxic_load > mix_a[-1].toxic_load
    assert mix_b[-1].atp_stock != mix_a[-1].atp_stock


def test_el_estado_acumula_durante_toda_la_sesion(client, tmp_path):
    """Criterio 3, mas alla de dos turnos: cada turno parte exactamente de donde
    termino el anterior, sin reinicios, durante 6 turnos seguidos."""
    sid = str(uuid4())
    for t in range(1, 7):
        r = client.post("/commit_solution_v2", json=_payload(sid, t, [_OPTO, _DRUG]))
        assert r.status_code == 200
        assert r.json()["homeostasis_carried"] is (t > 1)
    by_turn = {r["turns_used"]: r for r in _rows(tmp_path)}
    for t in range(2, 7):
        assert by_turn[t]["atp_initial"] == pytest.approx(by_turn[t - 1]["atp_final"])
        assert by_turn[t]["toxic_load_initial"] == pytest.approx(by_turn[t - 1]["toxic_load_final"])
    assert by_turn[6]["toxic_load_initial"] > by_turn[2]["toxic_load_initial"]
