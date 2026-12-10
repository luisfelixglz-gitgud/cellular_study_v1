from pathlib import Path
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from server import app, PLAYER_DATASETS_PATH

client = TestClient(app)


def test_simulate_turn():
    payload = {
        "session_id": "sess-001",
        "turn": 1,
        "cell_line": "HEK293T",
        "action_type": "perturbation",
        "target": "TP53",
        "dosage": 10.0,
        "horizon": 5,
    }
    resp = client.post("/simulate_turn", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "sess-001"
    assert "residual_vector" in data and len(data["residual_vector"]) > 0
    assert "upregulated_deg" in data
    assert "downregulated_deg" in data
    assert len(data["timesfm_projection"]["point_forecast"]) == 5


def test_evaluate_boss_below_and_above_threshold():
    # Below threshold
    low_resp = client.post(
        "/evaluate_boss",
        json={
            "session_id": "sess-001",
            "residual_vector": {"TP53": 0.2, "MDM2": -0.1},
            "anomaly_threshold": 2.5,
        },
    )
    assert low_resp.status_code == 200
    assert low_resp.json()["boss_triggered"] is False
    assert low_resp.json()["boss"] is None

    # Above threshold -> triggers BossEntity with top-5 genes + protein_geometry
    high_resp = client.post(
        "/evaluate_boss",
        json={
            "session_id": "sess-001",
            "residual_vector": {
                "TP53": 3.2,
                "MDM2": -2.4,
                "CDKN1A": 1.9,
                "BAX": 1.5,
                "BCL2": -1.4,
                "EGFR": 0.3,
            },
            "anomaly_threshold": 2.5,
        },
    )
    assert high_resp.status_code == 200
    body = high_resp.json()
    assert body["boss_triggered"] is True
    boss = body["boss"]
    assert boss is not None
    assert len(boss["top_genes"]) == 5
    assert len(boss["protein_geometry"]["nodes"]) == 5
    assert boss["protein_geometry"]["hub_protein"] in {"TP53", "MDM2", "CDKN1A", "BAX", "BCL2"}


def test_commit_discovery_parquet():
    # Unstabilized should be rejected
    bad_resp = client.post(
        "/commit_discovery",
        json={
            "session_id": "sess-002",
            "player_id": "player-1",
            "cell_line": "HEK293T",
            "stabilized": False,
            "final_anomaly_score": 4.2,
            "trajectory": [
                {"turn": 1, "action_type": "perturbation", "target": "TP53", "dosage": 5.0, "anomaly_score": 4.2}
            ],
        },
    )
    assert bad_resp.status_code == 400

    # Stabilized should write to shared_data/player_datasets.parquet
    ok_resp = client.post(
        "/commit_discovery",
        json={
            "session_id": "sess-003",
            "player_id": "player-1",
            "cell_line": "HEK293T",
            "stabilized": True,
            "final_anomaly_score": 0.42,
            "trajectory": [
                {"turn": 1, "action_type": "perturbation", "target": "TP53", "dosage": 10.0, "anomaly_score": 3.8},
                {"turn": 2, "action_type": "stabilizer", "target": "MDM2", "dosage": 2.0, "anomaly_score": 0.42},
            ],
            "metadata": {"difficulty": "normal"},
        },
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["saved"] is True
    assert data["rows_committed"] == 2
    assert Path(PLAYER_DATASETS_PATH).exists()

    table = pq.read_table(PLAYER_DATASETS_PATH)
    assert table.num_rows >= 2
