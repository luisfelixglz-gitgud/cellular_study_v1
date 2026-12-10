"""scripts/gpu_first_load.py sin GPU: lo que se puede probar en CI es que falla
ruidoso, nunca cae al surrogate y respeta la puerta M >= 5."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from biolab.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("gpu_first_load", REPO_ROOT / "scripts" / "gpu_first_load.py")
gfl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gfl)


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNTHETIC_SMOKE_TEST", raising=False)
    # setenv (no delenv): asi monkeypatch restaura el valor que main() sobrescribe
    monkeypatch.setenv("INFERENCE_BACKEND", "surrogate")
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "t")
    return tmp_path


def test_rechaza_menos_de_cinco_replicas(env):
    with pytest.raises(SystemExit) as e:
        gfl.main(["--samples", "4", "--out", str(env / "r.json")])
    assert e.value.code == 2  # argparse


def test_rechaza_el_smoke_test_sintetico(env, monkeypatch):
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    with pytest.raises(SystemExit):
        gfl.main(["--out", str(env / "r.json")])


def test_rechaza_linaje_sin_perfil_basal(env):
    with pytest.raises(SystemExit):
        gfl.main(["--cell-line", "Jurkat", "--out", str(env / "r.json")])


def test_sin_torch_falla_ruidoso_con_codigo_de_entorno(env, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    out = env / "r.json"
    assert gfl.main(["--out", str(out)]) == gfl.EXIT_ENV
    assert out.is_file()  # el informe se escribe tambien en fallo
    import os

    assert os.environ["INFERENCE_BACKEND"] == "cellgemma"  # nunca surrogate


@pytest.mark.parametrize(
    ("msg", "needle"),
    [
        ("ModuleNotFoundError: No module named 'torch'", "cu128"),
        ("GatedRepoError: 401 Client Error", "acceso restringido"),
        ("RepositoryNotFoundError: 404", "no existe"),
        ("ValueError: The checkpoint you are trying to load has model type `x`", "arquitectura"),
        ("OutOfMemoryError: CUDA out of memory", "memoria de GPU"),
        ("RuntimeError: no kernel image is available", "sm_120"),
        ("InferenceUnavailable: replica mal formada: 3 valores para 29 genes", "R0"),
    ],
)
def test_diagnostico_de_fallos(msg, needle):
    assert needle in gfl.diagnose(RuntimeError(msg))
