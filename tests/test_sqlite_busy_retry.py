"""SQLITE_BUSY que el busy handler no cubre: SqliteStateStore reintenta la
transaccion completa hasta agotar busy_timeout_ms.

Deterministas y sin hilos: el choque real solo se reproduce en Windows y de forma
intermitente (test_s5); aqui se inyecta el BUSY en _connect.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from biolab.homeostasis import HomeostasisState
from game_backend.session_state import SessionKey, SqliteStateStore

KEY = SessionKey("science", "local", "s1")


def _err(code: int, msg: str = "database is locked") -> sqlite3.OperationalError:
    exc = sqlite3.OperationalError(msg)
    exc.sqlite_errorcode = code
    return exc


def _flaky_connect(st: SqliteStateStore, monkeypatch, fails: int, code: int = 5) -> list[int]:
    """Las primeras `fails` llamadas a _connect lanzan el error; despues conecta."""
    real = st._connect
    calls: list[int] = []

    def connect(**kw):
        calls.append(1)
        if len(calls) <= fails:
            raise _err(code)
        return real(**kw)

    monkeypatch.setattr(st, "_connect", connect)
    return calls


@pytest.mark.parametrize("code", [5, 5 | (2 << 8), 5 | (1 << 8)])  # BUSY, BUSY_SNAPSHOT, BUSY_RECOVERY
def test_save_reintenta_busy_y_no_pierde_la_escritura(tmp_path, monkeypatch, code):
    st = SqliteStateStore(tmp_path / "s.db")
    calls = _flaky_connect(st, monkeypatch, fails=3, code=code)
    st.save(KEY, 1, HomeostasisState(turn=1, atp_stock=0.5))
    assert len(calls) == 4
    assert st.start_state(KEY, 2)[0].atp_stock == pytest.approx(0.5)


def test_lectura_reintenta_busy(tmp_path, monkeypatch):
    st = SqliteStateStore(tmp_path / "s.db")
    st.save(KEY, 1, HomeostasisState(turn=1))
    calls = _flaky_connect(st, monkeypatch, fails=2)
    assert st.latest_turn(KEY) == 1
    assert len(calls) == 3


def test_busy_persistente_agota_busy_timeout_y_se_propaga(tmp_path, monkeypatch):
    st = SqliteStateStore(tmp_path / "s.db", busy_timeout_ms=200)
    calls = _flaky_connect(st, monkeypatch, fails=10**9)
    t0 = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        st.save(KEY, 1, HomeostasisState(turn=1))
    elapsed = time.monotonic() - t0
    assert 0.15 <= elapsed < 2.0  # respeta el presupuesto, no se cuelga
    assert len(calls) > 1


def test_busy_timeout_cero_no_reintenta(tmp_path, monkeypatch):
    st = SqliteStateStore(tmp_path / "s.db", busy_timeout_ms=0)
    calls = _flaky_connect(st, monkeypatch, fails=1)
    with pytest.raises(sqlite3.OperationalError):
        st.save(KEY, 1, HomeostasisState(turn=1))
    assert len(calls) == 1


@pytest.mark.parametrize("code", [1, 6, 8])  # ERROR, LOCKED (shared cache), READONLY
def test_errores_que_no_son_busy_no_se_reintentan(tmp_path, monkeypatch, code):
    st = SqliteStateStore(tmp_path / "s.db")
    calls = _flaky_connect(st, monkeypatch, fails=1, code=code)
    with pytest.raises(sqlite3.OperationalError):
        st.save(KEY, 1, HomeostasisState(turn=1))
    assert len(calls) == 1


def test_busy_real_con_lock_de_escritura_tomado(tmp_path):
    """BUSY de verdad (no inyectado): otro proceso/conexion tiene BEGIN IMMEDIATE.
    Con busy_timeout corto se propaga en ~el presupuesto; al soltarlo, guarda."""
    path = tmp_path / "s.db"
    st = SqliteStateStore(path, busy_timeout_ms=150)
    holder = sqlite3.connect(path, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError) as ei:
            st.save(KEY, 1, HomeostasisState(turn=1))
        assert ei.value.sqlite_errorcode & 0xFF == 5
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    st.save(KEY, 1, HomeostasisState(turn=1))
    assert st.latest_turn(KEY) == 1
