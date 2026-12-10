"""Memoria fisiologica de la partida: HomeostasisState por sesion, en el servidor.

Sin esto, /commit_solution_v2 resolvia cada turno desde una celula fresca
(ATP = 1, toxina = 0, sin dosis previas): la espiral ATP <-> detox no podia
acumularse y una hormona con retardo >= 1 se quedaba para siempre en `pending`,
porque la dosis no sobrevivia al turno en que se aplico.

Decisiones:

- La clave es (session_id, turn) y se guarda el estado DE SALIDA de cada turno.
  El turno t parte del estado guardado para t-1. Asi un reintento del mismo turno
  (timeout del cliente, doble clic) parte del mismo estado y da la misma fila, en
  vez de aplicar la fisiologia dos veces.
- Si falta el estado de t-1 (servidor reiniciado, turno saltado, sesion
  expulsada) NO se inventa: se parte de una celula fresca y se avisa. Reconstruir
  rejugando turnos exigiria guardar las acciones, que hoy no se guardan.
- Memoria acotada: LRU de sesiones y solo los ultimos turnos de cada una. Un
  proceso con varios workers (uvicorn --workers N) NO comparte este almacen; para
  eso hace falta un backend externo (Redis, SQLite) detras de la misma interfaz.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Optional, Tuple

from biolab.homeostasis import HomeostasisState

MAX_SESSIONS = 10_000
TURNS_KEPT = 4


class SessionStateStore:
    """Almacen en memoria, seguro entre hilos, de HomeostasisState por sesion."""

    def __init__(self, max_sessions: int = MAX_SESSIONS, turns_kept: int = TURNS_KEPT):
        if max_sessions < 1 or turns_kept < 1:
            raise ValueError("max_sessions y turns_kept deben ser >= 1")
        self._max_sessions = max_sessions
        self._turns_kept = turns_kept
        self._data: "OrderedDict[str, OrderedDict[int, HomeostasisState]]" = OrderedDict()
        self._lock = threading.Lock()

    def start_state(self, session_id: str, turn: int) -> Tuple[Optional[HomeostasisState], Optional[str]]:
        """Estado de partida del turno `turn` y, si no lo hay, el motivo.

        Devuelve (None, None) en el turno 1: una celula fresca es lo correcto.
        Devuelve (None, aviso) si el turno > 1 y falta el estado de turn-1.
        """
        if turn <= 1:
            return None, None
        with self._lock:
            turns = self._data.get(session_id)
            prev = turns.get(turn - 1) if turns is not None else None
            if prev is not None:
                self._data.move_to_end(session_id)
                return prev, None
        return None, (
            f"sin estado homeostatico del turno {turn - 1} para esta sesion: "
            "el turno parte de una celula fresca (servidor reiniciado, turno "
            "saltado o sesion expulsada del almacen)"
        )

    def save(self, session_id: str, turn: int, state: HomeostasisState) -> None:
        with self._lock:
            turns = self._data.get(session_id)
            if turns is None:
                turns = OrderedDict()
                self._data[session_id] = turns
            turns[turn] = state
            turns.move_to_end(turn)
            while len(turns) > self._turns_kept:
                turns.popitem(last=False)
            self._data.move_to_end(session_id)
            while len(self._data) > self._max_sessions:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
