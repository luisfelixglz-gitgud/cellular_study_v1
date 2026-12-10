"""Configuracion comun de pytest.

Los tests no deben depender de la red: STRING-db puede estar caido, lento o
bloqueado en el runner, y entonces el resultado depende del dia. Por defecto se
apunta STRING_API_URL a un puerto cerrado de localhost, lo que fuerza el
fallback local determinista al instante. BIOLAB_ALLOW_NETWORK=1 lo desactiva.
"""

from __future__ import annotations

import os
import sys
import tempfile

import pytest

# El estado de sesion va a SQLite por defecto (<repo>/data/state). Los tests no
# deben escribir en el repo: una base temporal por ejecucion.
os.environ.setdefault("BIOLAB_STATE_DB", os.path.join(tempfile.mkdtemp(prefix="biolab-state-"), "sessions.db"))

_UNREACHABLE = "http://127.0.0.1:9/api/json/network"


@pytest.fixture(autouse=True)
def _sin_red_hacia_string_db(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get("BIOLAB_ALLOW_NETWORK") == "1":
        return
    # game_backend/test_server.py importa `server` y el resto `game_backend.server`:
    # son dos objetos de modulo distintos, hay que parchear ambos.
    for name in ("server", "game_backend.server"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "STRING_API_URL"):
            monkeypatch.setattr(module, "STRING_API_URL", _UNREACHABLE)
