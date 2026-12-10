"""PR A': turno de descanso, turno solo hormonal y codigos HTTP.

- turn_kind="rest" con perturbaciones vacias -> 200, idle_turns sube.
- Turno solo hormonal -> 200 (antes 503), idle_turns vuelve a 0, la dosis queda
  en el estado con su retardo.
- Ninguno de los dos entra al dataset: reject_reason="turno_solo_fisiologia".
- Configuracion de inferencia invalida sigue siendo 503; un ValueError de la
  peticion es 422.
"""

from __future__ import annotations

from uuid import uuid4

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from biolab.contracts import PlayerAction
from game_backend.server import HOMEOSTASIS_STORE, app

ENV_KEYS = (
    "INFERENCE_BACKEND",
    "SYNTHETIC_SMOKE_TEST",
    "BIOLAB_DATASET_DIR",
    "BIOLAB_PLAYER_SALT",
    "CELLGEMMA_MODEL_ID",
    "CELLGEMMA_DEVICE",
)

OPTO = {
    "gene_symbol": "NFKB1",
    "mode": "optogenetic",
    "intensity": 1.0,
    "optics": {"wavelength_nm": 470.0, "power_mw": 15.0, "pulse_hz": 20.0, "duty_cycle": 0.25, "tissue_depth_mm": 0.5},
}
LIGAND = {"gene_symbol": "TP53", "mode": "ligand", "intensity": 0.8, "chembl_id": "CHEMBL25"}
CORTISOL = {
    "gene_symbol": "NR3C1",
    "mode": "endocrine",
    "intensity": 1.0,
    "endocrine": {"hormone": "cortisol", "level": 1.0, "delay_turns": 2},
}


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def smoke_env(monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "solutions"))
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "test-salt")
    return tmp_path / "solutions"


def _action(session, turn, perturbations, **kw) -> dict:
    a = {
        "schema_version": "1.1.0",
        "session_id": session,
        "player_id": "pytest-rest",
        "turn": turn,
        "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
        "perturbations": perturbations,
        "horizon_steps": 8,
        "n_samples": 6,
        "rng_seed": 7,
        "client_version": "pytest",
    }
    a.update(kw)
    return a


def _post(client, action):
    return client.post(
        "/commit_solution_v2",
        json={
            "action": action,
            "outcome_label": "solved",
            "reward": 1.0,
            "verified": True,
            "filter_clean": False,
        },
    )


def _state(session, last_turn):
    """Estado de salida guardado para `last_turn`."""
    st, warn = HOMEOSTASIS_STORE.start_state(session, last_turn + 1)
    assert warn is None, warn
    return st


# ----------------------------------------------------------------- contrato
def test_rest_exige_lista_vacia():
    base = _action(str(uuid4()), 1, [])
    with pytest.raises(ValidationError, match="rest no admite"):
        PlayerAction(**{**base, "turn_kind": "rest", "perturbations": [OPTO]})
    with pytest.raises(ValidationError, match="al menos una perturbacion"):
        PlayerAction(**base)  # action por defecto, vacia
    a = PlayerAction(**{**base, "turn_kind": "rest"})
    assert a.combo_key() == "rest"


@pytest.mark.parametrize("dt", [0.0, -1.0, 3600.0001, "nan", "inf"])
def test_turn_duration_fuera_de_rango(dt):
    with pytest.raises(ValidationError):
        PlayerAction(**_action(str(uuid4()), 1, [OPTO], turn_duration_s=dt))


@pytest.mark.parametrize("density", [0.0, -0.5, 1.01, "nan"])
def test_cell_density_fuera_de_rango(density):
    a = _action(str(uuid4()), 1, [OPTO])
    a["context"]["cell_density"] = density
    with pytest.raises(ValidationError):
        PlayerAction(**a)


def test_combo_key_solo_cambia_si_dt_no_es_1():
    a1 = PlayerAction(**_action(str(uuid4()), 1, [OPTO, LIGAND]))
    a1b = PlayerAction(**_action(str(uuid4()), 1, [OPTO, LIGAND], turn_duration_s=1.0))
    a5 = PlayerAction(**_action(str(uuid4()), 1, [OPTO, LIGAND], turn_duration_s=5.0))
    assert a1.combo_key() == a1b.combo_key()
    assert "@dt" not in a1.combo_key()
    assert a5.combo_key() == a1.combo_key() + "@dt5"


# ----------------------------------------------------------------- endpoint
def test_descanso_200_y_suma_idle(client, smoke_env):
    s = str(uuid4())
    assert _post(client, _action(s, 1, [OPTO, LIGAND])).status_code == 200
    for t in (2, 3, 4):
        r = _post(client, _action(s, t, [], turn_kind="rest"))
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["is_clean"] is False
        assert body["reject_reason"] == "turno_solo_fisiologia"
        assert body["homeostasis_carried"] is True
    assert _state(s, 4).idle_turns == 3


def test_turno_solo_hormonal_ya_no_es_503(client, smoke_env):
    s = str(uuid4())
    _post(client, _action(s, 1, [], turn_kind="rest"))
    assert _state(s, 1).idle_turns == 1
    r = _post(client, _action(s, 2, [CORTISOL]))
    assert r.status_code == 200, r.text
    assert r.json()["reject_reason"] == "turno_solo_fisiologia"
    st = _state(s, 2)
    assert st.idle_turns == 0, "una dosis es estimulo: reinicia idle_turns"
    assert [(d.hormone, d.applied_turn, d.delay_turns) for d in st.doses] == [("cortisol", 2, 2)]
    # la dosis sigue en retardo durante el descanso y el contador vuelve a subir
    _post(client, _action(s, 3, [], turn_kind="rest"))
    st = _state(s, 3)
    assert st.idle_turns == 1 and st.doses


def test_las_filas_de_descanso_van_al_parquet_marcadas(client, smoke_env):
    s = str(uuid4())
    _post(client, _action(s, 1, [OPTO, LIGAND], turn_duration_s=2.5))
    _post(client, _action(s, 2, [], turn_kind="rest", turn_duration_s=30.0))
    rows = sorted(pq.read_table(smoke_env).to_pylist(), key=lambda r: r["turns_used"])
    assert [r["turn_kind"] for r in rows] == ["action", "rest"]
    assert [r["turn_duration_s"] for r in rows] == [2.5, 30.0]
    assert [r["idle_turns"] for r in rows] == [0, 1]
    assert [r["elapsed_s"] for r in rows] == pytest.approx([2.5, 32.5])
    assert [r["cell_density"] for r in rows] == [0.5, 0.5]
    assert rows[1]["reject_reason"] == "turno_solo_fisiologia"
    assert rows[1]["combo_key"] == "rest@dt30"
    assert rows[1]["residual_top"] == []


def test_cell_density_viaja_hasta_el_estado(client, smoke_env):
    s = str(uuid4())
    a = _action(s, 1, [OPTO, LIGAND])
    a["context"]["cell_density"] = 0.9
    assert _post(client, a).status_code == 200
    assert _state(s, 1).cell_density == 0.9


def test_descanso_en_modo_cientifico_sin_backend_no_usa_inferencia(client, monkeypatch, tmp_path):
    """Un descanso no muestrea, asi que no necesita el backend cientifico ni
    puede caer al surrogate. La fila queda rechazada igual."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INFERENCE_BACKEND", "cellgemma")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "s"))
    r = _post(client, _action(str(uuid4()), 1, [], turn_kind="rest"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reject_reason"] == "turno_solo_fisiologia"
    assert body["inference_backend"] == "unknown"
    assert body["admits_clean"] is False


def test_configuracion_invalida_sigue_siendo_503(client, monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INFERENCE_BACKEND", "no-existe")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "s"))
    r = _post(client, _action(str(uuid4()), 1, [OPTO, LIGAND]))
    assert r.status_code == 503
    assert "configuracion de inferencia invalida" in r.json()["detail"]


def test_un_valueerror_del_motor_es_422(client, smoke_env, monkeypatch):
    import game_backend.adapter_v2 as ad

    def boom(*a, **k):
        raise ValueError("peticion incoherente para el motor")

    monkeypatch.setattr(ad, "resolve_turn_v2_with_state", boom)
    r = _post(client, _action(str(uuid4()), 1, [OPTO, LIGAND]))
    assert r.status_code == 422
    assert r.json()["detail"] == "peticion incoherente para el motor"
