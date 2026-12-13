"""Tests del arranque de Colab (notebooks/colab_cpu.py).

No hay red, ni Drive, ni GPU: todo lo que sale de la maquina se sustituye. Lo
que se comprueba es lo que ya nos fallo en Colab: que un paso que falla corte
con su codigo real en vez de seguir, que una descarga truncada no se renombre
como valida, y que los argumentos lleguen tal cual a los dos scripts.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cargar():
    ruta = REPO_ROOT / "notebooks" / "colab_cpu.py"
    spec = importlib.util.spec_from_file_location("colab_cpu", ruta)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_cpu"] = mod
    spec.loader.exec_module(mod)
    return mod


colab_cpu = _cargar()


def test_paso_corta_con_el_codigo_real_y_no_sigue(capsys, monkeypatch):
    def falso(cmd, cwd=None, capture_output=False, text=False):
        return SimpleNamespace(returncode=7, stdout="salida parcial", stderr="traza")

    monkeypatch.setattr(colab_cpu.subprocess, "run", falso)
    with pytest.raises(SystemExit) as e:
        colab_cpu.paso("prueba", ["cualquiera"])
    assert "7" in str(e.value)
    salida = capsys.readouterr()
    # El fallo del 2026-12-12 fue invisible porque la salida del hijo no se
    # imprimia: aqui se exige que este, en exito y en fallo.
    assert "salida parcial" in salida.out
    assert "traza" in salida.err


def test_paso_imprime_la_salida_cuando_todo_va_bien(capsys, monkeypatch):
    monkeypatch.setattr(
        colab_cpu.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="ok", stderr="")
    )
    colab_cpu.paso("prueba", ["cualquiera"])
    assert "ok" in capsys.readouterr().out


class _Resp:
    """Lo minimo de urlopen: gestor de contexto con read()."""

    def __init__(self, data: bytes):
        self._b = io.BytesIO(data)

    def __enter__(self):
        return self._b

    def __exit__(self, *a):
        return False


def test_no_usa_requests_porque_no_esta_en_el_venv():
    """Medido el 2026-12-13: lanzado con `uv run`, `import requests` moria con
    ModuleNotFoundError. Este arranque tiene que correr con cualquier interprete."""
    assert "import requests" not in (REPO_ROOT / "notebooks" / "colab_cpu.py").read_text(encoding="utf-8")


def test_bajar_verdad_rechaza_una_descarga_truncada(tmp_path, monkeypatch):
    meta = json.dumps({"files": [{"name": colab_cpu.TRUTH_NAME, "size": 1000, "download_url": "https://x/y"}]})
    monkeypatch.setattr(
        colab_cpu.urllib.request,
        "urlopen",
        lambda url, **k: _Resp(meta.encode() if "api.figshare" in url else b"corto"),
    )
    with pytest.raises(SystemExit) as e:
        colab_cpu.bajar_verdad(tmp_path)
    assert "truncada" in str(e.value)
    # Lo importante: no queda un archivo con el nombre definitivo que luego
    # parezca una verdad valida.
    assert not (tmp_path / colab_cpu.TRUTH_NAME).exists()
    assert not list(tmp_path.glob("*.part"))


def test_bajar_verdad_no_vuelve_a_bajar_lo_que_ya_esta(tmp_path, monkeypatch):
    path = tmp_path / colab_cpu.TRUTH_NAME
    path.write_bytes(b"x" * 10)

    def prohibido(*a, **k):
        raise AssertionError("no deberia tocar la red")

    monkeypatch.setattr(colab_cpu.urllib.request, "urlopen", prohibido)
    assert colab_cpu.bajar_verdad(tmp_path) == path


def test_bajar_verdad_escribe_el_fichero_cuando_el_tamano_cuadra(tmp_path, monkeypatch):
    datos = b"z" * 64
    meta = json.dumps({"files": [{"name": colab_cpu.TRUTH_NAME, "size": len(datos), "download_url": "https://x/y"}]})
    monkeypatch.setattr(
        colab_cpu.urllib.request,
        "urlopen",
        lambda url, **k: _Resp(meta.encode() if "api.figshare" in url else datos),
    )
    destino = colab_cpu.bajar_verdad(tmp_path)
    assert destino.read_bytes() == datos
    assert not list(tmp_path.glob("*.part"))


def test_main_aborta_si_no_esta_montado_el_lote(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_cpu, "paso", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e:
        colab_cpu.main(["--run-dir", str(tmp_path / "no-existe"), "--skip-env"])
    assert "monta Drive" in str(e.value)


def test_main_pasa_las_rutas_a_los_dos_scripts(tmp_path, monkeypatch):
    run_dir = tmp_path / "lote"
    run_dir.mkdir()
    verdad = tmp_path / "verdad.h5ad"
    llamadas: list[list[str]] = []
    monkeypatch.setattr(colab_cpu, "paso", lambda nombre, cmd, cwd=None: llamadas.append(cmd))
    monkeypatch.setattr(colab_cpu, "bajar_verdad", lambda destino: verdad)
    monkeypatch.setattr(colab_cpu, "preparar_entorno", lambda repo: llamadas.append(["entorno"]))

    assert (
        colab_cpu.main(
            [
                "--run-dir",
                str(run_dir),
                "--out-dir",
                str(tmp_path / "salida"),
                "--hf-home",
                str(tmp_path / "hf"),
            ]
        )
        == 0
    )

    assert llamadas[0] == ["entorno"]
    consistencia, recovery = llamadas[1], llamadas[2]
    assert "scripts/replicate_consistency.py" in consistencia
    assert str(run_dir) in consistencia
    assert "scripts/normalized_recovery.py" in recovery
    assert "--truth-bulk" in recovery and str(verdad) in recovery
    # HF_HOME nunca en Drive: la cache de 15,5 GB se corrompe ahi.
    assert colab_cpu.os.environ["HF_HOME"] == str(tmp_path / "hf")


def test_skip_recovery_no_baja_la_verdad(tmp_path, monkeypatch):
    run_dir = tmp_path / "lote"
    run_dir.mkdir()
    llamadas: list[str] = []
    monkeypatch.setattr(colab_cpu, "paso", lambda nombre, cmd, cwd=None: llamadas.append(nombre))
    monkeypatch.setattr(colab_cpu, "bajar_verdad", lambda destino: pytest.fail("no deberia bajarla"))
    assert colab_cpu.main(["--run-dir", str(run_dir), "--skip-env", "--skip-recovery"]) == 0
    assert llamadas == ["consistencia entre replicas"]


def test_only_truth_baja_la_verdad_y_sale_sin_tocar_el_lote(tmp_path, monkeypatch):
    """En un runtime nuevo de GPU hace falta la verdad para seleccionar dianas,
    y todavia no hay lote que medir: exigir --run-dir ahi seria un muro."""
    verdad = tmp_path / "verdad.h5ad"
    monkeypatch.setattr(colab_cpu, "bajar_verdad", lambda destino: verdad)
    monkeypatch.setattr(colab_cpu, "paso", lambda *a, **k: pytest.fail("no deberia correr ninguna medida"))
    assert colab_cpu.main(["--only-truth", "--run-dir", str(tmp_path / "no-existe"), "--hf-home", "/content/hf"]) == 0
