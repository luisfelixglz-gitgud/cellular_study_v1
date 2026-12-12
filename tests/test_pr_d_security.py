"""PR D: identidad de red (tailscale whois), denegacion por omision a playtest y /docs oculto."""

from __future__ import annotations

import json
import subprocess
from uuid import uuid4

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

import game_backend.server as srv

OPTO = {
    "gene_symbol": "NFKB1",
    "mode": "optogenetic",
    "intensity": 1.0,
    "optics": {"wavelength_nm": 470.0, "power_mw": 15.0, "pulse_hz": 20.0, "duty_cycle": 0.25, "tissue_depth_mm": 0.5},
}
LIGAND = {"gene_symbol": "TP53", "mode": "ligand", "intensity": 0.8, "chembl_id": "CHEMBL25"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in (
        "INFERENCE_BACKEND",
        "BIOLAB_STRICT_ORIGIN",
        "BIOLAB_ALLOW_LOCAL_SCIENCE",
        "BIOLAB_SCIENCE_TOKENS",
        "BIOLAB_SCIENCE_PRINCIPALS",
        "BIOLAB_TRUST_TAILSCALE_WHOIS",
        "BIOLAB_HIDE_DOCS",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "science"))
    monkeypatch.setenv("BIOLAB_PLAYTEST_DATASET_DIR", str(tmp_path / "playtest"))
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "t")
    monkeypatch.setenv("BIOLAB_STATE_DB", str(tmp_path / "state.db"))
    return tmp_path


@pytest.fixture
def client():
    return TestClient(app=srv.app)


def _post(client, session, turn=1, headers=None, **kw):
    action = {
        "schema_version": "1.1.0",
        "session_id": session,
        "player_id": "pytest-d",
        "turn": turn,
        "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
        "perturbations": [OPTO, LIGAND],
        "horizon_steps": 8,
        "n_samples": 6,
        "rng_seed": turn,
        "client_version": "pytest",
    }
    body = {"action": action, "outcome_label": "solved", "reward": 1.0, "verified": True, "filter_clean": False}
    body.update(kw)
    return client.post("/commit_solution_v2", json=body, headers=headers or {})


def test_strict_origin_deniega_por_omision_a_playtest(client, env, monkeypatch):
    monkeypatch.setenv("BIOLAB_STRICT_ORIGIN", "1")
    r = _post(client, str(uuid4()), headers={"X-Client-Mode": "science"})
    assert r.status_code == 200
    j = r.json()
    assert j["client_origin"] == "playtest"
    assert j["is_clean"] is False
    assert j["reject_reason"] == "external_playtest"
    assert not (env / "science").exists()
    assert len(pq.read_table(env / "playtest").to_pylist()) == 1


def test_strict_origin_con_token_science_y_bajada_a_playtest(client, env, monkeypatch):
    monkeypatch.setenv("BIOLAB_STRICT_ORIGIN", "1")
    monkeypatch.setenv("BIOLAB_SCIENCE_TOKENS", "sec-token-1,sec-token-2")
    # Token valido -> science
    r_ok = _post(client, str(uuid4()), headers={"Authorization": "Bearer sec-token-1"})
    assert r_ok.status_code == 200 and r_ok.json()["client_origin"] == "science"
    # Token invalido -> playtest
    r_bad = _post(client, str(uuid4()), headers={"Authorization": "Bearer wrong"})
    assert r_bad.status_code == 200 and r_bad.json()["client_origin"] == "playtest"
    # Token valido pero cliente pide playtest -> siempre baja a playtest
    r_down = _post(
        client,
        str(uuid4()),
        headers={"Authorization": "Bearer sec-token-2", "X-Client-Mode": "playtest"},
    )
    assert r_down.status_code == 200 and r_down.json()["client_origin"] == "playtest"


def test_strict_origin_allow_local_science(client, env, monkeypatch):
    monkeypatch.setenv("BIOLAB_STRICT_ORIGIN", "1")
    monkeypatch.setenv("BIOLAB_ALLOW_LOCAL_SCIENCE", "1")
    r = _post(client, str(uuid4()))
    assert r.status_code == 200 and r.json()["client_origin"] == "science"


def test_trust_tailscale_whois_ignora_cabecera_falsificada(monkeypatch):
    monkeypatch.setenv("BIOLAB_STRICT_ORIGIN", "1")
    monkeypatch.setenv("BIOLAB_TRUST_TAILSCALE_WHOIS", "1")
    monkeypatch.setenv("BIOLAB_SCIENCE_PRINCIPALS", "tailscale:owner@example.com")

    def fake_run(cmd, **_kw):
        peer = cmd[-1]
        if peer == "100.64.0.10":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"UserProfile": {"LoginName": "Owner@Example.com"}}), stderr=""
            )
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"UserProfile": {"LoginName": "tester@example.com"}}), stderr=""
        )

    monkeypatch.setattr(srv.subprocess, "run", fake_run)

    # Tester intenta falsificar cabecera Tailscale-User-Login como owner -> ignorada
    p_tester, tok = srv.resolve_caller_identity("100.64.0.99", "owner@example.com", None)
    assert p_tester == "tailscale:tester@example.com" and tok is False
    assert (
        srv.server_origin(None, "science", principal=p_tester, has_science_token=tok, peer_host="100.64.0.99")
        == "playtest"
    )

    # Owner real verificado por whois -> science
    p_owner, tok2 = srv.resolve_caller_identity("100.64.0.10", None, None)
    assert p_owner == "tailscale:owner@example.com"
    assert (
        srv.server_origin(None, None, principal=p_owner, has_science_token=tok2, peer_host="100.64.0.10") == "science"
    )


def test_docs_ocultos_para_playtest_y_visibles_para_science(client, env, monkeypatch):
    monkeypatch.setenv("BIOLAB_STRICT_ORIGIN", "1")
    monkeypatch.setenv("BIOLAB_SCIENCE_TOKENS", "doc-secret")

    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
        assert client.get(path, headers={"Authorization": "Bearer doc-secret"}).status_code == 200

    # BIOLAB_HIDE_DOCS=1 oculta incluso para science
    monkeypatch.setenv("BIOLAB_HIDE_DOCS", "1")
    assert client.get("/docs", headers={"Authorization": "Bearer doc-secret"}).status_code == 404
