"""Arranque de Colab (CPU) para las medidas que no necesitan GPU.

Una sola fuente de verdad, en vez de una celda copiada en el chat que se queda
vieja. La celda del cuaderno se reduce a montar Drive, clonar o actualizar el
repositorio y llamar a este archivo.

Lo que hace, en orden, y todo es idempotente:

1. Prepara el entorno: `uv sync --locked --inexact` (que trae numpy, pyarrow,
   anndata, huggingface_hub y safetensors) y la rueda de CPU de torch, que no
   esta en el lock porque es pila GPU. Despues comprueba los cuatro imports:
   medio segundo aqui vale mas que un codigo de salida opaco veinte minutos
   despues, que es lo que paso el 2026-12-12 con huggingface_hub y safetensors.
2. Baja la verdad genome-wide de Replogle (figshare 20029387) FUERA de Drive,
   comprobando el tamano antes de renombrar: un corte de red da un error claro y
   no un fallo de HDF5 incomprensible mas tarde. Escribir 0,37 GB en el montaje
   de Drive ya nos corrompio la cache de HF.
3. Corre `scripts/replicate_consistency.py` (reproducibilidad) y
   `scripts/normalized_recovery.py` (acierto contra la verdad). Los informes van
   a Drive, que sobrevive al reciclado de /content.

Uso, desde una celda del cuaderno:

    from google.colab import drive; drive.mount("/content/drive")
    !python /content/cellular_study_v1/notebooks/colab_cpu.py

Solo depende de la BIBLIOTECA ESTANDAR, nada mas. Dos razones: tiene que poder
correr ANTES de que exista el entorno del proyecto, y tiene que dar igual con
que interprete se lance. La primera version usaba `requests`, que Colab trae en
su Python del sistema pero NO esta en el `.venv` del repositorio: lanzado con
`uv run` moria con ModuleNotFoundError (medido 2026-12-13 02:46Z).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGSHARE_ARTICLE = 20029387
TRUTH_NAME = "K562_gwps_raw_bulk_01.h5ad"
IMPORTS = "import torch, safetensors, huggingface_hub, anndata; print('imports ok', torch.__version__)"


def paso(nombre: str, cmd: list[str], cwd: Path | None = None) -> None:
    """Ejecuta y corta con el codigo real. Imprime siempre, falle o no."""
    print(f"\n=== {nombre}", flush=True)
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode:
        print(r.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"{nombre} fallo con codigo {r.returncode}")


def preparar_entorno(repo: Path) -> None:
    paso("instalar uv", [sys.executable, "-m", "pip", "install", "-q", "uv"])
    paso("uv sync", ["uv", "sync", "--locked", "--inexact", "--quiet"], cwd=repo)
    paso(
        "torch CPU",
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--python",
            ".venv/bin/python",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch",
        ],
        cwd=repo,
    )
    paso("comprobar imports", ["uv", "run", "--no-sync", "python", "-c", IMPORTS], cwd=repo)


def _get_json(url: str, timeout: int = 60) -> dict:
    """GET que devuelve JSON, con urllib. urlopen lanza en 4xx/5xx por si solo."""
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - URL fija de figshare
        return json.loads(r.read().decode("utf-8"))


def bajar_verdad(destino: Path) -> Path:
    """Descarga la verdad genome-wide si no esta. Devuelve su ruta."""
    path = destino / TRUTH_NAME
    if path.exists():
        print(f"verdad ya presente: {path} ({path.stat().st_size / 1e9:.2f} GB)")
        return path
    destino.mkdir(parents=True, exist_ok=True)
    meta = _get_json(f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE}")
    fichero = next(x for x in meta["files"] if x["name"] == TRUTH_NAME)
    parcial = path.with_suffix(".part")
    with urllib.request.urlopen(fichero["download_url"], timeout=300) as r, open(parcial, "wb") as out:  # noqa: S310
        shutil.copyfileobj(r, out, 1 << 22)
    real, esperado = parcial.stat().st_size, fichero["size"]
    if real != esperado:
        parcial.unlink(missing_ok=True)
        raise SystemExit(f"descarga truncada: {real} de {esperado} bytes")
    parcial.replace(path)
    print(f"verdad bajada: {path} ({path.stat().st_size / 1e9:.2f} GB)")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=REPO_ROOT)
    ap.add_argument("--run-dir", default="/content/drive/MyDrive/cellgemma/holdout_k562")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/cellgemma")
    ap.add_argument("--truth-dir", type=Path, default=Path("/content/truth_gwps"))
    ap.add_argument("--hf-home", default="/content/hf", help="NUNCA en Drive: la cache se corrompe")
    ap.add_argument("--skip-env", action="store_true", help="el entorno ya esta preparado")
    ap.add_argument("--skip-recovery", action="store_true", help="solo la consistencia, sin bajar la verdad")
    ap.add_argument(
        "--only-truth",
        action="store_true",
        help="solo baja la verdad y sale. Para un runtime nuevo (de GPU, por ejemplo) donde hace "
        "falta la verdad para seleccionar dianas pero no hay lote que medir todavia",
    )
    a = ap.parse_args(argv)

    os.environ["HF_HOME"] = a.hf_home
    if a.only_truth:
        print(f"verdad en {bajar_verdad(a.truth_dir)}")
        return 0
    if not Path(a.run_dir).is_dir():
        raise SystemExit(f"no existe el lote {a.run_dir}: monta Drive antes de llamar a este script")
    if not a.skip_env:
        preparar_entorno(a.repo)

    paso(
        "consistencia entre replicas",
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "scripts/replicate_consistency.py",
            "--run-dir",
            a.run_dir,
            "--out",
            f"{a.out_dir}/replicate_consistency.json",
        ],
        cwd=a.repo,
    )
    if not a.skip_recovery:
        verdad = bajar_verdad(a.truth_dir)
        paso(
            "normalized recovery",
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "scripts/normalized_recovery.py",
                "--run-dir",
                a.run_dir,
                "--truth-bulk",
                str(verdad),
                "--out",
                f"{a.out_dir}/normalized_recovery_gwps.json",
            ],
            cwd=a.repo,
        )
    print(f"\nLISTO. Informes en {a.out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
