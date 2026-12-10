"""PR E: estimulo > turno da 422, constantes provisionales nombradas y
directorios de ciencia y playtest que no se solapan."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import game_backend.server as srv
from biolab import homeostasis
from biolab.config import Settings
from biolab.contracts import PlayerAction

OPTO = {
    "gene_symbol": "NFKB1",
    "mode": "optogenetic",
    "intensity": 1.0,
    "optics": {"wavelength_nm": 470.0, "power_mw": 15.0, "pulse_hz": 20.0, "duty_cycle": 0.25},
}
LIGAND = {"gene_symbol": "TP53", "mode": "ligand", "intensity": 0.8, "chembl_id": "CHEMBL25"}


def _action(duration_s, turn_s=None):
    a = {
        "session_id": str(uuid4()),
        "player_id": "p",
        "turn": 1,
        "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
        "perturbations": [{**OPTO, "optics": {**OPTO["optics"], "duration_s": duration_s}}, LIGAND],
        "rng_seed": 1,
        "client_version": "t",
    }
    if turn_s is not None:
        a["turn_duration_s"] = turn_s
    return a


# --------------------------------------------------------- 2. estimulo > turno
@pytest.mark.parametrize(("dur", "turn"), [(1.0001, None), (10.0, 1.0), (60.0, 59.9), (2.0, 0.5)])
def test_estimulo_mas_largo_que_el_turno_se_rechaza(dur, turn):
    with pytest.raises(ValidationError, match="supera turn_duration_s"):
        PlayerAction(**_action(dur, turn))


@pytest.mark.parametrize(("dur", "turn"), [(1.0, None), (0.5, None), (10.0, 10.0), (60.0, 3600.0)])
def test_estimulo_dentro_del_turno_se_acepta(dur, turn):
    PlayerAction(**_action(dur, turn))


def test_estimulo_largo_da_422_en_la_api(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "sci"))
    r = TestClient(srv.app).post(
        "/commit_solution_v2", json={"action": _action(10.0), "outcome_label": "solved", "filter_clean": False}
    )
    assert r.status_code == 422
    assert not (tmp_path / "sci").exists()


# ------------------------------------------------- 3. constantes provisionales
def test_constantes_provisionales_tienen_nombre_y_valor():
    assert homeostasis.ATTENUATION_FLOOR == 0.02
    assert homeostasis.DOSE_ACTIVITY_THRESHOLD == 1e-3
    src = Path(homeostasis.__file__).read_text(encoding="utf-8")
    assert src.count("PROVISIONAL, SIN FUENTE") == 2
    assert "1e-3:" not in src  # ningun literal suelto en las comparaciones


# ------------------------------------------------------ 4. directorios aislados
@pytest.mark.parametrize(
    ("sci", "pt", "bad"),
    [
        ("data/solutions", "data/playtest", False),
        ("data/solutions", "data/solutions", True),
        ("data/solutions", "data/solutions/playtest", True),
        ("data", "data/playtest", True),
        ("data/playtest/science", "data/playtest", True),
        ("science", "sciencex", False),
    ],
)
def test_solapamiento_de_directorios(tmp_path, sci, pt, bad):
    st = Settings(dataset_dir=tmp_path / sci, playtest_dataset_dir=tmp_path / pt)
    assert (st.dataset_dirs_overlap() is not None) == bad
    assert any("no pueden coincidir" in p for p in st.validate()) == bad


def test_solapamiento_tumba_el_arranque(monkeypatch, tmp_path):
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("BIOLAB_PLAYTEST_DATASET_DIR", str(tmp_path / "d" / "pt"))
    with pytest.raises(ValueError, match="no pueden coincidir"), TestClient(srv.app):
        pass


def test_solapamiento_en_caliente_da_503_sin_escribir(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("BIOLAB_PLAYTEST_DATASET_DIR", str(tmp_path / "d"))
    r = TestClient(srv.app).post(
        "/commit_solution_v2", json={"action": _action(1.0), "outcome_label": "solved", "filter_clean": False}
    )
    assert r.status_code == 503 and "no pueden coincidir" in r.json()["detail"]
    assert not (tmp_path / "d").exists()


# ------------------------------------------- ventana optica repartida en el turno
def test_la_carga_optica_se_reparte_en_su_ventana():
    """10 s de estimulo en un turno de 10 s: antes toda la carga entraba en el
    primer segundo y se racionaba un ATP que la celula si podia pagar."""
    import json

    from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState, ensure_physiology_genes

    path = Path(homeostasis.__file__).resolve().parents[1] / "shared_data" / "basal_profiles.json"
    ensure_physiology_genes(path)
    eng = CellularHomeostasisEngine(json.loads(path.read_text(encoding="utf-8"))["HEK293T"])
    st = HomeostasisState(atp_stock=0.6, toxic_load=0.3)
    kw = dict(residual_magnitude=5.0, charge_transfer_pc=1500.0, phototoxicity=0.4, turn_duration_s=10.0)
    golpe = eng.step(st, **kw)
    ventana = eng.step(st, stimulus_duration_s=10.0, **kw)
    assert golpe.atp_deficit > 0.0
    assert ventana.atp_deficit < golpe.atp_deficit
    assert ventana.cost.ionic > golpe.cost.ionic  # se paga mas carga, no menos
    # el total que entra es el mismo; solo cambia cuando
    assert ventana.toxic_influx == pytest.approx(golpe.toxic_influx, rel=1e-12)
    for r in (golpe, ventana):
        assert abs(r.state_out.atp_stock - (st.atp_stock + r.atp_synthesized - r.cost.total)) < 1e-9
        assert (
            abs(r.state_out.toxic_load - (st.toxic_load + r.toxic_influx - r.toxic_drained - r.toxic_overflow)) < 1e-9
        )


def test_ventana_de_un_turno_de_1s_no_cambia_nada():
    import json

    from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState

    path = Path(homeostasis.__file__).resolve().parents[1] / "shared_data" / "basal_profiles.json"
    eng = CellularHomeostasisEngine(json.loads(path.read_text(encoding="utf-8"))["HEK293T"])
    st = HomeostasisState(atp_stock=0.6, toxic_load=0.3)
    kw = dict(residual_magnitude=5.0, charge_transfer_pc=150.0, phototoxicity=0.4)
    a = eng.step(st, **kw)
    for w in (0.1, 0.5, 1.0):
        b = eng.step(st, stimulus_duration_s=w, **kw)
        assert b.state_out == a.state_out and b.cost == a.cost


@pytest.mark.parametrize("w", [0.0, -1.0, 2.0, float("nan")])
def test_ventana_invalida(w):
    import json

    from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState

    path = Path(homeostasis.__file__).resolve().parents[1] / "shared_data" / "basal_profiles.json"
    eng = CellularHomeostasisEngine(json.loads(path.read_text(encoding="utf-8"))["HEK293T"])
    with pytest.raises(ValueError, match="stimulus_duration_s"):
        eng.step(HomeostasisState(), residual_magnitude=0.0, stimulus_duration_s=w)
