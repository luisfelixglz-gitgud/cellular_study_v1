"""Memoria fisiologica de la partida: HomeostasisState por sesion, en el servidor.

Sin esto, /commit_solution_v2 resolvia cada turno desde una celula fresca
(ATP = 1, toxina = 0, sin dosis previas): la espiral ATP <-> detox no podia
acumularse y una hormona con retardo >= 1 se quedaba para siempre en `pending`,
porque la dosis no sobrevivia al turno en que se aplico.

Decisiones:

- La clave es (SessionKey, turn) y se guarda el estado DE SALIDA de cada turno.
  El turno t parte del estado guardado para t-1. Asi un reintento del mismo turno
  (timeout del cliente, doble clic) parte del mismo estado y da la misma fila, en
  vez de aplicar la fisiologia dos veces.
- SessionKey = (origin, principal, session_id) desde el principio: un probador
  no puede leer ni pisar la sesion de otro adivinando su session_id, y la tabla
  no habra que migrarla cuando el servidor derive origin y principal (PR D).
- Si falta el estado de t-1 (servidor reiniciado, turno saltado, sesion
  expirada o corrupta) NO se inventa: se parte de una celula fresca y se avisa.
- Dos backends con la misma interfaz:
  * SqliteStateStore (por defecto): sobrevive a reinicios y lo comparten varios
    workers. WAL + synchronous=NORMAL + busy_timeout 5 s: sin busy_timeout, con 8 hilos y 2 procesos
    escribiendo, se perdia el 71% de las escrituras ("database is locked").
  * SessionStateStore: en memoria y por proceso, para tests y desarrollo.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple, Protocol

from biolab.homeostasis import HomeostasisState, HormoneDose

MAX_SESSIONS = 10_000
TURNS_KEPT = 4
DEFAULT_TTL_S = 24 * 3600.0
DEFAULT_BUSY_TIMEOUT_MS = 5000
# SQLITE_BUSY. Los codigos extendidos (BUSY_RECOVERY, BUSY_SNAPSHOT, BUSY_TIMEOUT)
# comparten el byte bajo, asi que se compara con `& 0xFF`.
_SQLITE_BUSY = 5


def _is_busy(exc: sqlite3.Error) -> bool:
    """SQLITE_BUSY, por codigo y, si falta, por mensaje.

    `sqlite_errorcode` existe desde Python 3.11 y el modulo lo pone en todo error
    que venga de SQLite: verificado en el camino real que falla, el PRAGMA de
    `_connect` (ver tests/test_sqlite_busy_retry.py). El respaldo por mensaje esta
    para que un error sin el atributo (un envoltorio de terceros, una build donde
    no se rellene) no desactive el reintento EN SILENCIO, que es el modo de fallo
    peor: el arreglo parece estar y no actua."""
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) == _SQLITE_BUSY
    return "is locked" in str(exc) or "is busy" in str(exc)


# Cota de cordura, no de diseno: un TTL de mas de un ano casi seguro es un error
# de unidades (milisegundos donde se esperaban segundos).
MAX_TTL_S = 365 * 24 * 3600.0
# Formato del payload JSON. Si HomeostasisState cambia de campos de forma
# incompatible, se sube y las filas viejas se tratan como ausentes (con aviso).
STATE_FORMAT_VERSION = 1
# INTEGER de SQLite: 64 bits con signo.
_SQLITE_INT_MAX = 2**63 - 1

ORIGINS = ("science", "playtest")


class SessionKey(NamedTuple):
    origin: str
    principal: str
    session_id: str


class StaleTurnError(Exception):
    """Se intento guardar un turno anterior al ultimo turno vigente de la sesion."""

    def __init__(self, turn: int, latest: int):
        self.turn = turn
        self.latest = latest
        super().__init__(f"turno {turn} ya superado: el ultimo turno guardado de esta sesion es {latest}")


class SessionOwnershipError(Exception):
    """Otro principal intento usar una sesion vigente que ya pertenece a otro usuario."""

    def __init__(self, session_id: str, owner: str, caller: str):
        self.session_id = session_id
        self.owner = owner
        self.caller = caller
        super().__init__(f"sesion {session_id!r} pertenece a otro principal")


def _fresh_warning(turn: int, why: str) -> str:
    return f"sin estado homeostatico del turno {turn - 1} para esta sesion ({why}): el turno parte de una celula fresca"


class StateBackend(Protocol):
    def start_state(self, key: Hashable, turn: int) -> tuple[HomeostasisState | None, str | None]: ...
    def save(self, key: Hashable, turn: int, state: HomeostasisState, *, check_owner: bool = False) -> None: ...
    def latest_turn(self, key: Hashable) -> int | None: ...
    def owner(self, origin: str, session_id: str) -> str | None: ...
    def clear(self) -> None: ...
    def __len__(self) -> int: ...


def _key(key: Hashable) -> SessionKey:
    if isinstance(key, SessionKey):
        return key
    if isinstance(key, str):
        # compatibilidad: una clave suelta es una sesion local de ciencia
        return SessionKey("science", "local", key)
    raise TypeError(f"clave de sesion no soportada: {type(key).__name__}")


# ------------------------------------------------------------------ memoria
class SessionStateStore:
    """Almacen en memoria, seguro entre hilos, de HomeostasisState por sesion."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, turns_kept: int = TURNS_KEPT):
        if max_sessions < 1 or turns_kept < 1:
            raise ValueError("max_sessions y turns_kept deben ser >= 1")
        self._max_sessions = max_sessions
        self._turns_kept = turns_kept
        self._data: OrderedDict[SessionKey, OrderedDict[int, HomeostasisState]] = OrderedDict()
        self._lock = threading.Lock()

    def start_state(self, session_id: Hashable, turn: int) -> tuple[HomeostasisState | None, str | None]:
        """Estado de partida del turno `turn` y, si no lo hay, el motivo.

        Devuelve (None, None) en el turno 1: una celula fresca es lo correcto.
        Devuelve (None, aviso) si el turno > 1 y falta el estado de turn-1.
        """
        if turn <= 1:
            return None, None
        session_id = _key(session_id)
        with self._lock:
            turns = self._data.get(session_id)
            prev = turns.get(turn - 1) if turns is not None else None
            if prev is not None:
                self._data.move_to_end(session_id)
                return prev, None
        return None, _fresh_warning(turn, "servidor reiniciado, turno saltado o sesion expulsada del almacen")

    def owner(self, origin: str, session_id: str) -> str | None:
        with self._lock:
            for k, turns in self._data.items():
                if turns and k.origin == origin and k.session_id == session_id:
                    return k.principal
        return None

    def save(self, session_id: Hashable, turn: int, state: HomeostasisState, *, check_owner: bool = False) -> None:
        k = _key(session_id)
        with self._lock:
            if check_owner:
                for existing, existing_turns in self._data.items():
                    if (
                        existing_turns
                        and existing.origin == k.origin
                        and existing.session_id == k.session_id
                        and existing.principal != k.principal
                    ):
                        raise SessionOwnershipError(k.session_id, existing.principal, k.principal)
            turns = self._data.get(k)
            if turns is not None and turns:
                latest = max(turns)
                if turn < latest:
                    raise StaleTurnError(turn, latest)
            if turns is None:
                turns = OrderedDict()
                self._data[k] = turns
            turns[turn] = state
            turns.move_to_end(turn)
            while len(turns) > self._turns_kept:
                turns.popitem(last=False)
            self._data.move_to_end(k)
            while len(self._data) > self._max_sessions:
                self._data.popitem(last=False)

    def latest_turn(self, session_id: Hashable) -> int | None:
        session_id = _key(session_id)
        with self._lock:
            turns = self._data.get(session_id)
            return max(turns) if turns else None

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


# ------------------------------------------------------------------ SQLite
def validate_ttl(ttl_s: float) -> float:
    """Se llama al ARRANCAR: un TTL mal puesto debe tumbar el proceso, no
    descubrirse cuando las sesiones empiezan a caducar al segundo o nunca."""
    try:
        ttl = float(ttl_s)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"TTL de estado no numerico: {ttl_s!r}") from exc
    if not (math.isfinite(ttl) and 0.0 < ttl <= MAX_TTL_S):
        raise ValueError(f"TTL de estado fuera de (0, {MAX_TTL_S:g}] s: {ttl_s!r}")
    return ttl


def _encode(state: HomeostasisState) -> str:
    # allow_nan=False: un NaN no se guarda; se rechaza al escribir, no al leer
    return json.dumps(asdict(state), allow_nan=False, separators=(",", ":"))


def _decode(payload: str) -> HomeostasisState:
    d = json.loads(payload)
    d["doses"] = tuple(HormoneDose(**x) for x in d["doses"])
    return HomeostasisState(**d)


def _check_turn(turn: int) -> int:
    if not isinstance(turn, int) or isinstance(turn, bool) or not -_SQLITE_INT_MAX <= turn <= _SQLITE_INT_MAX:
        raise ValueError(f"turno no representable en SQLite: {turn!r}")
    return turn


class SqliteStateStore:
    """Estado por sesion en SQLite. Una conexion por operacion: sqlite3 no
    comparte conexiones entre hilos y abrir una cuesta microsegundos."""

    def __init__(
        self,
        path: str | Path,
        *,
        ttl_s: float = DEFAULT_TTL_S,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        turns_kept: int = TURNS_KEPT,
        clock=time.time,
    ):
        self.ttl_s = validate_ttl(ttl_s)
        if not isinstance(busy_timeout_ms, int) or busy_timeout_ms < 0:
            raise ValueError(f"busy_timeout_ms debe ser un entero >= 0: {busy_timeout_ms!r}")
        if turns_kept < 1:
            raise ValueError("turns_kept debe ser >= 1")
        self.path = Path(path)
        self.busy_timeout_ms = busy_timeout_ms
        self.turns_kept = turns_kept
        self._clock = clock
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def init(c: sqlite3.Connection) -> None:
            mode = c.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise RuntimeError(f"SQLite no acepto WAL en {self.path} (modo {mode})")
            c.execute(
                "CREATE TABLE IF NOT EXISTS session_state ("
                " origin TEXT NOT NULL, principal TEXT NOT NULL, session_id TEXT NOT NULL,"
                " turn INTEGER NOT NULL, format_version INTEGER NOT NULL,"
                " saved_at REAL NOT NULL, payload TEXT NOT NULL,"
                " PRIMARY KEY (origin, principal, session_id, turn))"
            )

        self._run(init)
        self.purge_expired()

    def _connect(self, *, isolation_level: str | None = "") -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000.0, isolation_level=isolation_level)
        c.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)}")
        # NORMAL en WAL: el commit no hace fsync (solo el checkpoint). La base no se
        # corrompe; tras un corte de luz o caida del SO puede perderse el ultimo
        # turno guardado, y el siguiente parte de celula fresca con aviso. Con FULL,
        # en Windows cada commit hace FlushFileBuffers, el lock de escritura dura
        # mas y con 10 escritores concurrentes alguno superaba busy_timeout.
        c.execute("PRAGMA synchronous=NORMAL")
        return c

    def _retry_busy(self, op):
        """Reintenta la operacion COMPLETA (abrir, transaccion, cerrar) si SQLite
        devuelve SQLITE_BUSY, hasta agotar busy_timeout_ms contado desde el primer
        intento.

        busy_timeout no cubre todos los SQLITE_BUSY: en WAL, abrir la base (cargar
        el esquema, reconstruir el indice -shm tras el checkpoint del ultimo que
        cerro) puede devolver BUSY sin pasar por el busy handler. Con una conexion
        por operacion y 10 escritores eso ocurre en Windows (bloqueos obligatorios,
        borrado/creacion de -wal mas lentos): ~4% de las corridas de CI caian en
        test_s5 con "database is locked" en el PRAGMA de _connect o en la 3a
        escritura. Reintentar la transaccion entera es seguro: o hizo commit o no
        dejo nada (rollback/cierre)."""
        if self.busy_timeout_ms == 0:
            return op()
        deadline = time.monotonic() + self.busy_timeout_ms / 1000.0
        delay = 0.005
        while True:
            try:
                return op()
            except sqlite3.OperationalError as exc:
                if not _is_busy(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                # jitter: que los escritores que chocaron no reintenten a la vez
                time.sleep(min(remaining, delay * (0.5 + random.random())))
                delay = min(delay * 2, 0.1)

    def _run(self, fn):
        return self._retry_busy(lambda: self._run_once(fn))

    def _run_once(self, fn):
        c = self._connect()
        try:
            with c:  # transaccion: commit o rollback
                return fn(c)
        finally:
            c.close()

    def _run_immediate(self, fn):
        """Transaccion BEGIN IMMEDIATE: toma el lock de escritura antes de leer
        para que comprobar y guardar sean atomicos entre hilos y procesos."""
        return self._retry_busy(lambda: self._run_immediate_once(fn))

    def _run_immediate_once(self, fn):
        c = self._connect(isolation_level=None)
        try:
            c.execute("BEGIN IMMEDIATE")
            try:
                res = fn(c)
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise
            c.execute("COMMIT")
            return res
        finally:
            c.close()

    # -- interfaz
    def start_state(self, key: Hashable, turn: int) -> tuple[HomeostasisState | None, str | None]:
        if turn <= 1:
            return None, None
        k = _key(key)
        prev = _check_turn(turn - 1)
        row = self._run(
            lambda c: c.execute(
                "SELECT format_version, saved_at, payload FROM session_state"
                " WHERE origin=? AND principal=? AND session_id=? AND turn=?",
                (*k, prev),
            ).fetchone()
        )
        if row is None:
            return None, _fresh_warning(turn, "servidor reiniciado, turno saltado o sesion no encontrada")
        version, saved_at, payload = row
        if version != STATE_FORMAT_VERSION:
            return None, _fresh_warning(turn, f"formato {version} != {STATE_FORMAT_VERSION}")
        if self._clock() - saved_at > self.ttl_s:
            return None, _fresh_warning(turn, f"sesion caducada, TTL {self.ttl_s:g} s")
        try:
            return _decode(payload), None
        except (ValueError, TypeError, KeyError) as exc:
            return None, _fresh_warning(turn, f"estado guardado corrupto: {type(exc).__name__}")

    def owner(self, origin: str, session_id: str) -> str | None:
        """Principal dueno de una sesion vigente en `origin`, o None si no existe o caduco."""
        row = self._run(
            lambda c: c.execute(
                "SELECT principal FROM session_state WHERE origin=? AND session_id=? AND saved_at>=?"
                " ORDER BY saved_at DESC LIMIT 1",
                (origin, session_id, self._clock() - self.ttl_s),
            ).fetchone()
        )
        return None if row is None else str(row[0])

    def save(self, key: Hashable, turn: int, state: HomeostasisState, *, check_owner: bool = False) -> None:
        k = _key(key)
        t = _check_turn(turn)
        payload = _encode(state)  # ValueError con NaN/inf, antes de tocar la base

        def tx(c: sqlite3.Connection) -> None:
            now = self._clock()
            cutoff = now - self.ttl_s
            if check_owner:
                other = c.execute(
                    "SELECT principal FROM session_state"
                    " WHERE origin=? AND session_id=? AND principal!=? AND saved_at>=? LIMIT 1",
                    (k.origin, k.session_id, k.principal, cutoff),
                ).fetchone()
                if other is not None:
                    raise SessionOwnershipError(k.session_id, str(other[0]), k.principal)
            row = c.execute(
                "SELECT MAX(turn) FROM session_state WHERE origin=? AND principal=? AND session_id=? AND saved_at>=?",
                (*k, cutoff),
            ).fetchone()
            if row is not None and row[0] is not None and t < int(row[0]):
                raise StaleTurnError(t, int(row[0]))
            c.execute(
                "INSERT OR REPLACE INTO session_state VALUES (?,?,?,?,?,?,?)",
                (*k, t, STATE_FORMAT_VERSION, now, payload),
            )
            c.execute(
                "DELETE FROM session_state WHERE origin=? AND principal=? AND session_id=?"
                " AND turn NOT IN (SELECT turn FROM session_state"
                "  WHERE origin=? AND principal=? AND session_id=? ORDER BY turn DESC LIMIT ?)",
                (*k, *k, self.turns_kept),
            )

        self._run_immediate(tx)

    def latest_turn(self, key: Hashable) -> int | None:
        """Ultimo turno guardado y AUN VIGENTE. Una sesion caducada no bloquea
        con 409: se trata como nueva."""
        k = _key(key)
        row = self._run(
            lambda c: c.execute(
                "SELECT MAX(turn) FROM session_state WHERE origin=? AND principal=? AND session_id=? AND saved_at>=?",
                (*k, self._clock() - self.ttl_s),
            ).fetchone()
        )
        return None if row is None or row[0] is None else int(row[0])

    def purge_expired(self) -> int:
        cutoff = self._clock() - self.ttl_s
        return self._run(lambda c: c.execute("DELETE FROM session_state WHERE saved_at<?", (cutoff,)).rowcount)

    def clear(self) -> None:
        self._run(lambda c: c.execute("DELETE FROM session_state"))

    def __len__(self) -> int:
        row = self._run(
            lambda c: c.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT origin, principal, session_id FROM session_state)"
            ).fetchone()
        )
        return int(row[0])
