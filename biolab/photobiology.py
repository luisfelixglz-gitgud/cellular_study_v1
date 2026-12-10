"""Puente de importacion a 05_photobiology_engine/photon_physics.py.

El directorio pedido empieza por digito, asi que NO es un identificador Python
valido: `import 05_photobiology_engine.photon_physics` es un SyntaxError, y
ningun `sys.path` lo arregla. En vez de duplicar el modulo (dos fuentes de
verdad que se desincronizan en una semana) se carga por ruta con importlib y se
reexporta. El codigo real vive solo en 05_photobiology_engine/photon_physics.py.

Si algun dia se renombra el directorio a `photobiology_engine`, este archivo se
reduce a un `from photobiology_engine.photon_physics import *`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "05_photobiology_engine" / "photon_physics.py"
_MODNAME = "biolab._photon_physics"

if _MODNAME in sys.modules:
    photon_physics = sys.modules[_MODNAME]
else:
    if not _PATH.exists():
        raise ImportError(f"no encuentro el motor de fotobiologia en {_PATH}")
    _spec = importlib.util.spec_from_file_location(_MODNAME, _PATH)
    if _spec is None or _spec.loader is None:
        raise ImportError(f"no puedo cargar {_PATH}")
    photon_physics = importlib.util.module_from_spec(_spec)
    sys.modules[_MODNAME] = photon_physics  # antes de exec: permite recursion
    _spec.loader.exec_module(photon_physics)

BioluminescentEmission = photon_physics.BioluminescentEmission
OPSINS = photon_physics.OPSINS
OPTICS_COLUMNS = photon_physics.OPTICS_COLUMNS
Opsin = photon_physics.Opsin
OpsinResponse = photon_physics.OpsinResponse
PhotobiologyReadout = photon_physics.PhotobiologyReadout
TISSUE_OPTICS = photon_physics.TISSUE_OPTICS
action_spectrum = photon_physics.action_spectrum
bioluminescent_emission = photon_physics.bioluminescent_emission
effective_irradiance = photon_physics.effective_irradiance
mu_effective = photon_physics.mu_effective
photon_flux = photon_physics.photon_flux
simulate_chr2 = photon_physics.simulate_chr2
solve_photobiology = photon_physics.solve_photobiology
DEFAULT_OPSIN = photon_physics.DEFAULT_OPSIN
DT = photon_physics.DT
V_REST = photon_physics.V_REST

__all__ = [
    "BioluminescentEmission",
    "DEFAULT_OPSIN",
    "DT",
    "OPSINS",
    "OPTICS_COLUMNS",
    "Opsin",
    "OpsinResponse",
    "PhotobiologyReadout",
    "TISSUE_OPTICS",
    "V_REST",
    "action_spectrum",
    "bioluminescent_emission",
    "effective_irradiance",
    "mu_effective",
    "photon_flux",
    "simulate_chr2",
    "solve_photobiology",
]
