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
        (
            "InferenceUnavailable: no se pudo cargar 'google/cellgemma-e4b': ValueError: Some modules are "
            "dispatched on the CPU or the disk. Make sure you have enough GPU RAM to fit the quantized model.",
            "CELLGEMMA_CPU_OFFLOAD",
        ),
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


# ------------------------------------------------------------ offload a CPU
def test_device_map_offload_solo_lo_pedido():
    from biolab.inference import device_map_from_names

    names = [
        "model.embed_tokens.weight",
        "model.embed_tokens_per_layer.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.layer_scalar",  # tensor propio en un modulo con hijos
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    ]
    dmap = device_map_from_names(names, ["embed_tokens_per_layer"])
    assert dmap["model.embed_tokens_per_layer"] == "cpu"
    assert dmap["model.embed_tokens"] == 0
    assert dmap["model.layers.0.layer_scalar"] == 0  # por tensor: no tapa a los hijos
    assert "model.layers.0" not in dmap
    assert set(dmap.values()) <= {0, "cpu"}  # nunca disco


def test_device_map_patron_sin_coincidencias_falla():
    from biolab.inference import InferenceConfigError, device_map_from_names

    with pytest.raises(InferenceConfigError):
        device_map_from_names(["model.norm.weight"], ["embed_tokens_per_leyer"])


def test_cpu_offload_vacio_por_defecto_y_lista_por_entorno(monkeypatch):
    from biolab.config import load_settings

    monkeypatch.delenv("CELLGEMMA_CPU_OFFLOAD", raising=False)
    assert load_settings().cpu_offload == ()
    monkeypatch.setenv("CELLGEMMA_CPU_OFFLOAD", " embed_tokens_per_layer , ,altup ")
    assert load_settings().cpu_offload == ("embed_tokens_per_layer", "altup")


def test_grupos_y_heuristica_4bit():
    assert gfl._group("model.layers.12.mlp.up_proj.weight") == "model.layers.N.mlp.up_proj"
    assert gfl._is_4bit("model.layers.0.mlp.up_proj.weight", 2)
    assert not gfl._is_4bit("model.embed_tokens_per_layer.weight", 2)
    assert not gfl._is_4bit("model.norm.weight", 1)


def test_local_shards_lee_el_index_y_no_exige_snapshot_completo(monkeypatch, tmp_path):
    """Bug real: snapshot_download(local_files_only=True) daba
    IncompleteSnapshotError con los pesos ya descargados."""
    import json
    import types

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "m-00001.safetensors", "b": "m-00002.safetensors", "c": "m-00001.safetensors"}})
    )
    calls = []

    def fake_download(repo, filename, local_files_only):
        assert local_files_only is True
        calls.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    shards = gfl._local_shards("x/y")
    assert [p.name for p in shards] == ["m-00001.safetensors", "m-00002.safetensors"]
    assert calls[0] == "model.safetensors.index.json"


def test_sin_offload_todo_en_gpu0_nunca_auto(monkeypatch):
    """'auto' planifica offload a CPU/disco por su cuenta: sin offload pedido, el
    mapa es la GPU 0 entera y si no cabe, OOM ruidoso."""
    from biolab.config import load_settings
    from biolab.inference import CellGemmaSampler

    monkeypatch.delenv("CELLGEMMA_CPU_OFFLOAD", raising=False)
    smp = CellGemmaSampler(load_settings())
    assert smp._device_map("cuda", None) == {"": 0}
    assert smp._device_map("cpu", None) is None
