"""PR C: estado de sesion en SQLite, 409, playtest y regresiones s4/s5.

s4 (entradas raras al almacen) y s5 (concurrencia entre hilos y procesos) eran
scripts de estres; aqui quedan como tests.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

import game_backend.server as srv
from biolab.homeostasis import HomeostasisState, HormoneDose
from game_backend.session_state import (
    MAX_TTL_S,
    STATE_FORMAT_VERSION,
    SessionKey,
    SessionOwnershipError,
    SessionStateStore,
    SqliteStateStore,
    StaleTurnError,
    validate_ttl,
)

S1 = HomeostasisState(
    turn=1, atp_stock=0.7, toxic_load=0.2, doses=(HormoneDose("t3", 0.8, 1, 4),), idle_turns=2, cell_density=0.3
)
K = SessionKey("science", "local", "s")


@pytest.fixture
def db(tmp_path) -> Path:
    return tmp_path / "state.db"


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


# ------------------------------------------------------------------- s4: TTL
@pytest.mark.parametrize("ttl", [0, -1, math.nan, math.inf, 1e300, MAX_TTL_S * 2, "abc", "", None])
def test_ttl_invalido_se_rechaza_al_construir(db, ttl):
    with pytest.raises(ValueError, match="TTL"):
        SqliteStateStore(db, ttl_s=ttl)
    assert not db.exists() or db.stat().st_size == 0


@pytest.mark.parametrize("ttl", [1, 86400, "86400", MAX_TTL_S])
def test_ttl_valido(ttl):
    assert validate_ttl(ttl) == float(ttl)


def test_wal_y_busy_timeout(db):
    st = SqliteStateStore(db)
    with closing(sqlite3.connect(db)) as c, c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    c = st._connect()
    assert c.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    c.close()


# ----------------------------------------------------------- s4: ida y vuelta
@pytest.mark.parametrize("sid", ["", "ñ🧬\u0000x", "x" * 100_000, "'; DROP TABLE session_state; --"])
def test_claves_raras_ida_y_vuelta(db, sid):
    st = SqliteStateStore(db)
    key = SessionKey("science", "local", sid)
    st.save(key, 1, S1)
    got, warn = st.start_state(key, 2)
    assert warn is None and got == S1
    assert st.latest_turn(key) == 1


def test_sobrevive_a_un_reinicio(db):
    SqliteStateStore(db).save(K, 1, S1)
    got, warn = SqliteStateStore(db).start_state(K, 2)
    assert warn is None and got == S1


@pytest.mark.parametrize("turn", [2**63, -(2**63) - 1, 10**30, 1.5, True])
def test_turno_no_representable(db, turn):
    with pytest.raises(ValueError, match="turno"):
        SqliteStateStore(db).save(K, turn, S1)


def test_nan_no_se_guarda(db):
    st = SqliteStateStore(db)
    with pytest.raises(ValueError):
        st.save(K, 1, HomeostasisState(turn=1, atp_stock=math.nan))
    assert len(st) == 0


def _raw_insert(db, sid, version, saved_at, payload):
    with closing(sqlite3.connect(db)) as c, c:
        c.execute("INSERT INTO session_state VALUES ('science','local',?,1,?,?,?)", (sid, version, saved_at, payload))


@pytest.mark.parametrize(
    ("payload", "version", "age", "why"),
    [
        ("{no json", STATE_FORMAT_VERSION, 0, "corrupto"),
        (json.dumps({"turn": 1, "atp_stock": 1.0, "toxic_load": 0.0, "nope": 1, "doses": []}), 1, 0, "corrupto"),
        (json.dumps({"turn": 1, "doses": [{"hormone": "t3"}]}), STATE_FORMAT_VERSION, 0, "corrupto"),
        (None, 0, 0, "formato"),
        (None, STATE_FORMAT_VERSION, 86401, "caducada"),
    ],
)
def test_estado_ilegible_parte_de_celula_fresca_con_aviso(db, payload, version, age, why):
    clock = Clock()
    st = SqliteStateStore(db, clock=clock)
    from game_backend.session_state import _encode

    _raw_insert(db, "x", version, clock.t - age, payload if payload is not None else _encode(S1))
    got, warn = st.start_state(SessionKey("science", "local", "x"), 2)
    assert got is None
    assert why in warn and "celula fresca" in warn


def test_caducadas_se_purgan_y_no_bloquean(db):
    clock = Clock()
    st = SqliteStateStore(db, ttl_s=60, clock=clock)
    st.save(K, 5, S1)
    assert st.latest_turn(K) == 5
    clock.t += 61
    assert st.latest_turn(K) is None, "una sesion caducada no debe dar 409"
    assert st.purge_expired() == 1 and len(st) == 0


def test_solo_guarda_los_ultimos_turnos(db):
    st = SqliteStateStore(db, turns_kept=3)
    for t in range(1, 11):
        st.save(K, t, S1)
    with closing(sqlite3.connect(db)) as c, c:
        assert [r[0] for r in c.execute("SELECT turn FROM session_state ORDER BY turn")] == [8, 9, 10]


def test_aislamiento_por_origen_y_principal(db):
    st = SqliteStateStore(db)
    keys = [SessionKey(o, p, "same") for o in ("science", "playtest") for p in ("local", "alice")]
    for i, k in enumerate(keys):
        st.save(k, 1, HomeostasisState(turn=1, atp_stock=0.1 * (i + 1)))
    for i, k in enumerate(keys):
        assert st.start_state(k, 2)[0].atp_stock == pytest.approx(0.1 * (i + 1))
    assert len(st) == 4


def test_conexion_wal_con_synchronous_normal(db):
    st = SqliteStateStore(db)
    with closing(st._connect()) as c:
        assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert c.execute("PRAGMA synchronous").fetchone()[0] == 1  # 1 = NORMAL


# ------------------------------------------------------------ s5: concurrencia
N_WRITES = 150


def _writer(path: str, tag: str) -> list[str]:
    st = SqliteStateStore(path, turns_kept=10_000)
    errors: list[str] = []
    for i in range(N_WRITES):
        try:
            st.save(SessionKey("science", "local", f"{tag}-{i % 20}"), i + 1, HomeostasisState(turn=i, atp_stock=0.5))
        except sqlite3.OperationalError as exc:
            errors.append(f"{tag}#{i}: {getattr(exc, 'sqlite_errorname', '?')} {exc}")
    return errors


def test_s5_hilos_y_procesos_no_pierden_escrituras(db):
    """Antes, sin busy_timeout: 2131 de 3000 escrituras perdidas."""
    SqliteStateStore(db)
    errors: list[str] = []
    threads = [threading.Thread(target=lambda k=k: errors.extend(_writer(str(db), f"h{k}"))) for k in range(8)]
    # spawn en todas las plataformas: fork no existe en Windows y, con hilos vivos,
    # Python >=3.12 lo marca como propenso a deadlock. _writer es de nivel de modulo
    # (picklable), asi que los hijos reimportan este modulo y escriben de verdad.
    with mp.get_context("spawn").Pool(2) as pool:
        res = pool.starmap_async(_writer, [(str(db), f"p{k}") for k in range(2)])
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for proc_errors in res.get(timeout=120):
            errors.extend(proc_errors)
    assert errors == []
    with closing(sqlite3.connect(db)) as c, c:
        assert c.execute("SELECT COUNT(*) FROM session_state").fetchone()[0] == 10 * N_WRITES


# --------------------------------------------------------------- endpoint
ENV_KEYS = ("INFERENCE_BACKEND", "SYNTHETIC_SMOKE_TEST", "BIOLAB_DATASET_DIR", "BIOLAB_PLAYTEST_DATASET_DIR")
OPTO = {
    "gene_symbol": "NFKB1",
    "mode": "optogenetic",
    "intensity": 1.0,
    "optics": {"wavelength_nm": 470.0, "power_mw": 15.0, "pulse_hz": 20.0, "duty_cycle": 0.25, "tissue_depth_mm": 0.5},
}
LIGAND = {"gene_symbol": "TP53", "mode": "ligand", "intensity": 0.8, "chembl_id": "CHEMBL25"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k in ENV_KEYS:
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


def _post(client, session, turn, headers=None, **kw):
    action = {
        "schema_version": "1.1.0",
        "session_id": session,
        "player_id": "pytest-c",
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


def test_reenviar_un_turno_superado_da_409(client, env):
    s = str(uuid4())
    for t in (1, 2, 3):
        assert _post(client, s, t).status_code == 200
    r = _post(client, s, 2)
    assert r.status_code == 409
    assert "ya superado" in r.json()["detail"] and "3" in r.json()["detail"]
    # no ha escrito nada ni movido el estado
    assert srv.get_state_store().latest_turn(SessionKey("science", "local", s)) == 3


def test_reintentar_el_ultimo_turno_es_idempotente(client, env):
    s = str(uuid4())
    _post(client, s, 1)
    a = _post(client, s, 2).json()
    b = _post(client, s, 2).json()
    assert a["homeostasis_carried"] and b["homeostasis_carried"]
    rows = [r for r in pq.read_table(env / "science").to_pylist() if r["session_id"] == s and r["turns_used"] == 2]
    assert len(rows) == 2
    assert rows[0]["atp_final"] == rows[1]["atp_final"]
    assert rows[0]["toxic_load_final"] == rows[1]["toxic_load_final"]


def test_el_estado_sobrevive_a_reiniciar_el_servidor(client, env):
    s = str(uuid4())
    _post(client, s, 1)
    srv._STATE_STORES.clear()  # como un proceso nuevo
    r = _post(client, s, 2).json()
    assert r["homeostasis_carried"] is True and r["homeostasis_warning"] is None


@pytest.mark.parametrize(
    ("headers", "body"),
    [({"X-Client-Mode": "playtest"}, {}), ({}, {"client_mode": "playtest"}), ({"X-Client-Mode": "PlayTest"}, {})],
)
def test_playtest_se_marca_y_va_a_su_directorio(client, env, headers, body):
    s = str(uuid4())
    r = _post(client, s, 1, headers=headers, **body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["client_origin"] == "playtest"
    assert j["is_clean"] is False and j["reject_reason"] == "external_playtest"
    assert j["dataset_root"] == str(env / "playtest")
    rows = pq.read_table(env / "playtest").to_pylist()
    assert [r["client_origin"] for r in rows] == ["playtest"]
    assert not (env / "science").exists(), "el parquet cientifico no se toca"


def test_playtest_gana_aunque_otra_senal_diga_science(client, env):
    r = _post(client, str(uuid4()), 1, headers={"X-Client-Mode": "science"}, client_mode="playtest")
    assert r.json()["client_origin"] == "playtest"
    r = _post(client, str(uuid4()), 1, headers={"X-Client-Mode": "playtest"}, client_mode="science")
    assert r.json()["client_origin"] == "playtest"


def test_playtest_se_guarda_aunque_filter_clean(client, env):
    _post(client, str(uuid4()), 1, headers={"X-Client-Mode": "playtest"}, filter_clean=True)
    assert len(pq.read_table(env / "playtest").to_pylist()) == 1


def test_playtest_persiste_estado_aparte(client, env):
    s = str(uuid4())
    _post(client, s, 1, headers={"X-Client-Mode": "playtest"})
    r = _post(client, s, 2, headers={"X-Client-Mode": "playtest"}).json()
    assert r["homeostasis_carried"] is True
    # la misma session_id en ciencia no ve el estado del playtest
    r = _post(client, s, 2).json()
    assert r["homeostasis_carried"] is False and "celula fresca" in r["homeostasis_warning"]


def test_cabecera_desconocida_da_422(client, env):
    r = _post(client, str(uuid4()), 1, headers={"X-Client-Mode": "admin"})
    assert r.status_code == 422


def test_ciencia_lleva_client_origin(client, env):
    _post(client, str(uuid4()), 1)
    rows = pq.read_table(env / "science").to_pylist()
    assert [r["client_origin"] for r in rows] == ["science"]
    assert rows[0]["reject_reason"] == "synthetic_smoke_test"


@pytest.mark.parametrize("ttl", ["0", "-5", "nan", "86400000"])
def test_ttl_invalido_tumba_el_arranque(monkeypatch, tmp_path, ttl):
    monkeypatch.setenv("BIOLAB_STATE_DB", str(tmp_path / "x.db"))
    monkeypatch.setenv("BIOLAB_STATE_TTL_S", ttl)
    with pytest.raises(ValueError, match="TTL"), TestClient(srv.app):
        pass


# ------------------------------------------------------------ 409 atomico
def test_save_rechaza_turno_superado_en_sqlite(db):
    clock = Clock()
    st = SqliteStateStore(db, ttl_s=60, clock=clock)
    s2 = HomeostasisState(turn=2, atp_stock=0.6)
    s3 = HomeostasisState(turn=3, atp_stock=0.5)
    st.save(K, 2, s2)
    st.save(K, 3, s3)
    with pytest.raises(StaleTurnError) as exc_info:
        st.save(K, 2, HomeostasisState(turn=2, atp_stock=0.1))
    assert exc_info.value.turn == 2 and exc_info.value.latest == 3
    # el estado del turno 2 no se sobreescribio
    assert st.start_state(K, 3)[0] == s2
    # reintentar el mismo ultimo turno sigue siendo valido
    s3_retry = HomeostasisState(turn=3, atp_stock=0.55)
    st.save(K, 3, s3_retry)
    assert st.start_state(K, 4)[0] == s3_retry
    # si la sesion caduca, un turno menor ya no choca con el pasado
    clock.t += 61
    st.save(K, 1, S1)
    assert st.latest_turn(K) == 1


def test_save_rechaza_turno_superado_en_memoria():
    st = SessionStateStore()
    s2 = HomeostasisState(turn=2, atp_stock=0.6)
    st.save(K, 2, s2)
    st.save(K, 3, HomeostasisState(turn=3, atp_stock=0.5))
    with pytest.raises(StaleTurnError) as exc_info:
        st.save(K, 2, HomeostasisState(turn=2, atp_stock=0.1))
    assert exc_info.value.turn == 2 and exc_info.value.latest == 3
    assert st.start_state(K, 3)[0] == s2
    st.save(K, 3, HomeostasisState(turn=3, atp_stock=0.55))


def test_carrera_con_turno_posterior_da_409_atomico(client, env, monkeypatch):
    """Turno 2 pasa el chequeo previo con latest=1, se queda en inferencia mientras
    turno 3 termina y guarda; al intentar guardar turno 2, la transaccion atomica
    devuelve 409 y no escribe fila en Parquet."""
    import game_backend.adapter_v2 as adapter_v2

    s = str(uuid4())
    assert _post(client, s, 1).status_code == 200

    orig = adapter_v2.resolve_turn_v2_with_state
    t2_in_flight = threading.Event()
    t3_saved = threading.Event()

    def racing_resolve(action, state=None):
        res = orig(action, state=state)
        if action.turn == 2:
            t2_in_flight.set()
            assert t3_saved.wait(timeout=10), "turno 3 no completo a tiempo"
        return res

    monkeypatch.setattr(adapter_v2, "resolve_turn_v2_with_state", racing_resolve)

    results: dict[int, object] = {}

    def run_t2():
        results[2] = _post(client, s, 2)

    th = threading.Thread(target=run_t2)
    th.start()
    assert t2_in_flight.wait(timeout=10)
    results[3] = _post(client, s, 3)
    t3_saved.set()
    th.join(timeout=10)

    assert results[3].status_code == 200
    assert results[2].status_code == 409
    assert "ya superado" in results[2].json()["detail"] and "3" in results[2].json()["detail"]
    assert srv.get_state_store().latest_turn(SessionKey("science", "local", s)) == 3
    rows = [r for r in pq.read_table(env / "science").to_pylist() if r["session_id"] == s]
    assert sorted(r["turns_used"] for r in rows) == [1, 3]


# ------------------------------------------------------------ principal y 403
def test_owner_y_check_owner_en_sqlite(db):
    clock = Clock()
    st = SqliteStateStore(db, ttl_s=60, clock=clock)
    alice = SessionKey("science", "tailscale:alice@example.com", "sess-1")
    bob = SessionKey("science", "tailscale:bob@example.com", "sess-1")
    assert st.owner("science", "sess-1") is None
    st.save(alice, 1, S1, check_owner=True)
    assert st.owner("science", "sess-1") == "tailscale:alice@example.com"
    with pytest.raises(SessionOwnershipError) as exc_info:
        st.save(bob, 2, S1, check_owner=True)
    assert exc_info.value.owner == "tailscale:alice@example.com"
    assert exc_info.value.caller == "tailscale:bob@example.com"
    # otro origen puede usar el mismo session_id sin chocar
    bob_playtest = SessionKey("playtest", "tailscale:bob@example.com", "sess-1")
    st.save(bob_playtest, 1, S1, check_owner=True)
    # al caducar TTL, la propiedad se libera
    clock.t += 61
    assert st.owner("science", "sess-1") is None
    st.save(bob, 1, S1, check_owner=True)
    assert st.owner("science", "sess-1") == "tailscale:bob@example.com"


def test_owner_y_check_owner_en_memoria():
    st = SessionStateStore()
    alice = SessionKey("science", "tailscale:alice@example.com", "sess-1")
    bob = SessionKey("science", "tailscale:bob@example.com", "sess-1")
    st.save(alice, 1, S1, check_owner=True)
    assert st.owner("science", "sess-1") == "tailscale:alice@example.com"
    with pytest.raises(SessionOwnershipError):
        st.save(bob, 2, S1, check_owner=True)


def test_otro_principal_recibe_403_en_endpoint(client, env):
    s = str(uuid4())
    r1 = _post(client, s, 1, headers={"Tailscale-User-Login": "Alice@Example.com"})
    assert r1.status_code == 200
    # Bob intenta usar la misma sesion -> 403
    r_bob = _post(client, s, 2, headers={"Tailscale-User-Login": "bob@example.com"})
    assert r_bob.status_code == 403
    assert "pertenece a otro principal" in r_bob.json()["detail"]
    # Sin cabecera ("local") tampoco puede tomar la sesion de Alice
    r_local = _post(client, s, 2)
    assert r_local.status_code == 403
    # Alice si puede continuar su propia sesion (case-insensitive)
    r2 = _post(client, s, 2, headers={"Tailscale-User-Login": "alice@example.com"})
    assert r2.status_code == 200 and r2.json()["homeostasis_carried"] is True


def test_principal_por_bearer_token_hasheado_y_401_si_malformado(client, env):
    s = str(uuid4())
    r_bad = _post(client, s, 1, headers={"Authorization": "Basic abc123"})
    assert r_bad.status_code == 401
    secret = "super-secret-token-xyz"
    r1 = _post(client, s, 1, headers={"Authorization": f"Bearer {secret}"})
    assert r1.status_code == 200
    owner = srv.get_state_store().owner("science", s)
    assert owner is not None and owner.startswith("token:") and secret not in owner
    # Otro token recibe 403
    r_other = _post(client, s, 2, headers={"Authorization": "Bearer other-token"})
    assert r_other.status_code == 403
    # El mismo token continua
    r2 = _post(client, s, 2, headers={"Authorization": f"Bearer {secret}"})
    assert r2.status_code == 200 and r2.json()["homeostasis_carried"] is True


def test_carrera_de_dos_principals_en_sesion_nueva_da_403_atomico(client, env, monkeypatch):
    """Bob y Alice pasan el pre-chequeo de owner cuando la sesion aun no existe;
    Alice guarda primero y Bob recibe 403 atomico sin escribir en Parquet."""
    import game_backend.adapter_v2 as adapter_v2

    s = str(uuid4())
    orig = adapter_v2.resolve_turn_v2_with_state
    bob_in_flight = threading.Event()
    alice_saved = threading.Event()

    def racing_resolve(action, state=None):
        res = orig(action, state=state)
        if action.player_id == "bob":
            bob_in_flight.set()
            assert alice_saved.wait(timeout=10), "alice no completo a tiempo"
        return res

    monkeypatch.setattr(adapter_v2, "resolve_turn_v2_with_state", racing_resolve)

    results: dict[str, object] = {}

    def run_bob():
        body_action = {
            "schema_version": "1.1.0",
            "session_id": s,
            "player_id": "bob",
            "turn": 1,
            "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
            "perturbations": [OPTO, LIGAND],
            "horizon_steps": 8,
            "n_samples": 6,
            "rng_seed": 1,
            "client_version": "pytest",
        }
        results["bob"] = client.post(
            "/commit_solution_v2",
            json={
                "action": body_action,
                "outcome_label": "solved",
                "reward": 1.0,
                "verified": True,
                "filter_clean": False,
            },
            headers={"Tailscale-User-Login": "bob@example.com"},
        )

    th = threading.Thread(target=run_bob)
    th.start()
    assert bob_in_flight.wait(timeout=10)
    results["alice"] = _post(client, s, 1, headers={"Tailscale-User-Login": "alice@example.com"})
    alice_saved.set()
    th.join(timeout=10)

    assert results["alice"].status_code == 200
    assert results["bob"].status_code == 403
    assert srv.get_state_store().owner("science", s) == "tailscale:alice@example.com"
    rows = [r for r in pq.read_table(env / "science").to_pylist() if r["session_id"] == s]
    assert len(rows) == 1


def test_degenerate_scale_error_devuelve_500_y_no_422(client, env, monkeypatch):
    import game_backend.adapter_v2 as adapter_v2
    from biolab.boss import DegenerateScaleError

    def boom(action, state=None):
        raise DegenerateScaleError("escala robusta nula")

    monkeypatch.setattr(adapter_v2, "resolve_turn_v2_with_state", boom)
    r = _post(client, str(uuid4()), 1)
    assert r.status_code == 500
    assert "escala robusta degenerada" in r.json()["detail"]


def test_semaforo_gpu_devuelve_429_con_retry_after_y_libera_al_terminar(client, env, monkeypatch):
    import game_backend.adapter_v2 as adapter_v2

    monkeypatch.setenv("BIOLAB_MAX_CONCURRENT_INFERENCE", "1")
    monkeypatch.setenv("BIOLAB_RETRY_AFTER_S", "7")
    srv._INFERENCE_SEMAPHORES.clear()

    orig = adapter_v2.resolve_turn_v2_with_state
    in_flight = threading.Event()
    release = threading.Event()

    def slow_resolve(action, state=None):
        if action.turn == 1 and not in_flight.is_set():
            in_flight.set()
            assert release.wait(timeout=10), "peticion 1 no se libero a tiempo"
        return orig(action, state=state)

    monkeypatch.setattr(adapter_v2, "resolve_turn_v2_with_state", slow_resolve)

    out: dict[str, object] = {}

    def run_first():
        out["first"] = _post(client, str(uuid4()), 1)

    th = threading.Thread(target=run_first)
    th.start()
    assert in_flight.wait(timeout=10)

    r_busy = _post(client, str(uuid4()), 1)
    assert r_busy.status_code == 429
    assert r_busy.headers.get("Retry-After") == "7"

    release.set()
    th.join(timeout=10)
    assert out["first"].status_code == 200
    # tras liberar, una nueva peticion entra normal
    assert _post(client, str(uuid4()), 1).status_code == 200


def test_semaforo_gpu_libera_slot_si_inferencia_falla(client, env, monkeypatch):
    import game_backend.adapter_v2 as adapter_v2

    monkeypatch.setenv("BIOLAB_MAX_CONCURRENT_INFERENCE", "1")
    srv._INFERENCE_SEMAPHORES.clear()

    orig = adapter_v2.resolve_turn_v2_with_state
    called = {"n": 0}

    def fail_once(action, state=None):
        called["n"] += 1
        if called["n"] == 1:
            raise ValueError("fallo simulado")
        return orig(action, state=state)

    monkeypatch.setattr(adapter_v2, "resolve_turn_v2_with_state", fail_once)
    assert _post(client, str(uuid4()), 1).status_code == 422
    assert _post(client, str(uuid4()), 1).status_code == 200
