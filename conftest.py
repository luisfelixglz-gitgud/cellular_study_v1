"""Configuracion comun de pytest."""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("BIOLAB_STATE_DB", os.path.join(tempfile.mkdtemp(prefix="biolab-state-"), "sessions.db"))
