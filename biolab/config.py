"""Configuracion unica del proyecto. Ninguna ruta absoluta, ningun separador de
Windows, nada que dependa de donde este clonado el repositorio.

Todo se resuelve en este orden:
  1. variable de entorno, si esta;
  2. respaldo relativo a la raiz del repositorio, calculada desde este fichero.

REPO_ROOT se deduce de __file__ y no de os.getcwd(): el cwd cambia segun quien
lance el proceso (pytest, uvicorn, docker, un cron de Codespaces) y usarlo como
ancla es el motivo clasico de que algo funcione en local y no en la nube.

Variables reconocidas
---------------------
BIOLAB_DATA_DIR       directorio de datos compartidos   (def. <repo>/shared_data)
BIOLAB_BASAL_PROFILES perfil basal                      (def. <data>/basal_profiles.json)
BIOLAB_DATASET_DIR    raiz del parquet de soluciones     (def. <repo>/data/solutions)
BIOLAB_PLAYTEST_DATASET_DIR filas de playtest, nunca ciencia (def. <repo>/data/playtest)
BIOLAB_STATE_BACKEND  "sqlite" | "memory"                (def. sqlite)
BIOLAB_STATE_DB       estado de sesion en SQLite         (def. <repo>/data/state/sessions.db)
BIOLAB_STATE_TTL_S    caducidad del estado de sesion, s  (def. 86400; se valida al arrancar)
BIOLAB_CACHE_DIR      cachés del proyecto               (def. <repo>/.cache)
HF_HOME               cache de pesos de modelos          (def. <cache>/huggingface)
BIOLAB_PLAYER_SALT    sal del seudonimo de jugador       (sin defecto en produccion)
INFERENCE_BACKEND     "cellgemma" | "surrogate"          (def. surrogate)
SYNTHETIC_SMOKE_TEST  "1" para la prueba de tuberia      (def. 0)
CELLGEMMA_MODEL_ID    id del checkpoint                  (def. google/cellgemma-e4b)
CELLGEMMA_LOAD_4BIT   "1" para NF4                       (def. 1)
CELLGEMMA_TEMPERATURE temperatura de muestreo            (def. 0.7)
CELLGEMMA_N_GENES     genes del Source a modelar         (def. 1000)
CELLGEMMA_DEVICE      "cuda" | "cpu" | "auto"            (def. auto)
CELLGEMMA_CPU_OFFLOAD modulos a CPU, separados por comas (def. vacio = todo en GPU)
STRING_API_URL        endpoint de la red PPI             (def. el publico)
STRING_CACHE_DIR      cache del contexto PPI             (def. <cache>/string)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

# <repo>/biolab/config.py -> <repo>
REPO_ROOT = Path(__file__).resolve().parents[1]


def _path(env: str, default: Path) -> Path:
    raw = os.environ.get(env, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


def _flag(env: str, default: bool = False) -> bool:
    raw = os.environ.get(env, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{env}={raw!r} no es un booleano reconocible")


def _float(env: str, default: float) -> float:
    raw = os.environ.get(env, "").strip()
    return float(raw) if raw else default


def _int(env: str, default: int) -> int:
    raw = os.environ.get(env, "").strip()
    return int(raw) if raw else default


Backend = Literal["cellgemma", "surrogate"]


@dataclass(frozen=True)
class Settings:
    # --- rutas
    repo_root: Path = REPO_ROOT
    data_dir: Path = field(default_factory=lambda: _path("BIOLAB_DATA_DIR", REPO_ROOT / "shared_data"))
    cache_dir: Path = field(default_factory=lambda: _path("BIOLAB_CACHE_DIR", REPO_ROOT / ".cache"))
    dataset_dir: Path = field(default_factory=lambda: _path("BIOLAB_DATASET_DIR", REPO_ROOT / "data" / "solutions"))
    playtest_dataset_dir: Path = field(
        default_factory=lambda: _path("BIOLAB_PLAYTEST_DATASET_DIR", REPO_ROOT / "data" / "playtest")
    )

    # --- estado de sesion
    state_backend: str = field(default_factory=lambda: os.environ.get("BIOLAB_STATE_BACKEND", "sqlite").strip().lower())
    state_db: Path = field(
        default_factory=lambda: _path("BIOLAB_STATE_DB", REPO_ROOT / "data" / "state" / "sessions.db")
    )
    state_ttl_s: str = field(default_factory=lambda: os.environ.get("BIOLAB_STATE_TTL_S", "86400").strip())

    # --- inferencia
    backend: Backend = field(default_factory=lambda: os.environ.get("INFERENCE_BACKEND", "surrogate").strip().lower())  # type: ignore[assignment]
    synthetic_smoke_test: bool = field(default_factory=lambda: _flag("SYNTHETIC_SMOKE_TEST", False))
    model_id: str = field(default_factory=lambda: os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b").strip())
    load_4bit: bool = field(default_factory=lambda: _flag("CELLGEMMA_LOAD_4BIT", True))
    temperature: float = field(default_factory=lambda: _float("CELLGEMMA_TEMPERATURE", 0.7))
    n_genes: int = field(default_factory=lambda: _int("CELLGEMMA_N_GENES", 1000))
    device: str = field(default_factory=lambda: os.environ.get("CELLGEMMA_DEVICE", "auto").strip())
    # Subcadenas de nombre de modulo que se cargan en CPU (fp32) en vez de en GPU.
    # Vacio por defecto: si el modelo no cabe, la carga FALLA; el offload hay que
    # pedirlo a sabiendas (cuesta latencia). scripts/gpu_first_load.py dice que
    # modulos pesan mas.
    cpu_offload: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            s.strip() for s in os.environ.get("CELLGEMMA_CPU_OFFLOAD", "").split(",") if s.strip()
        )
    )

    # --- red PPI
    string_api_url: str = field(
        default_factory=lambda: os.environ.get("STRING_API_URL", "https://string-db.org/api/json/network").strip()
    )

    # --- privacidad
    player_salt: str | None = field(default_factory=lambda: os.environ.get("BIOLAB_PLAYER_SALT") or None)

    # ---------------------------------------------------------------- derivadas
    @property
    def basal_profiles(self) -> Path:
        return _path("BIOLAB_BASAL_PROFILES", self.data_dir / "basal_profiles.json")

    @property
    def hf_home(self) -> Path:
        return _path("HF_HOME", self.cache_dir / "huggingface")

    @property
    def string_cache_dir(self) -> Path:
        return _path("STRING_CACHE_DIR", self.cache_dir / "string")

    # ------------------------------------------------------------------ chequeo
    def validate(self) -> tuple[str, ...]:
        """Problemas de configuracion, como texto. No lanza: el proceso debe poder
        arrancar y poder DECIR que esta mal configurado, en vez de morir al
        importar y dejar al cliente sin diagnostico.

        Nota: exponerlo en /health requiere una linea en game_backend/server.py
        (devolver load_settings().as_dict()); no se ha tocado ese fichero, asi que
        hoy lo consumen los tests y la procedencia del parquet.
        """
        problems: list[str] = []
        if self.backend not in ("cellgemma", "surrogate"):
            problems.append(f"INFERENCE_BACKEND={self.backend!r} no reconocido")
        if self.backend == "cellgemma" and self.synthetic_smoke_test:
            problems.append("INFERENCE_BACKEND=cellgemma y SYNTHETIC_SMOKE_TEST=1 son excluyentes")
        if not 0.0 < self.temperature <= 2.0:
            problems.append(f"CELLGEMMA_TEMPERATURE={self.temperature} fuera de (0, 2]")
        if self.state_backend not in ("sqlite", "memory"):
            problems.append(f"BIOLAB_STATE_BACKEND={self.state_backend!r} no reconocido")
        overlap = self.dataset_dirs_overlap()
        if overlap:
            problems.append(overlap)
        if self.n_genes < 1:
            problems.append(f"CELLGEMMA_N_GENES={self.n_genes} debe ser >= 1")
        if self.player_salt is None:
            problems.append(
                "BIOLAB_PLAYER_SALT sin definir: los seudonimos de jugador no son "
                "estables entre despliegues y el dataset no se puede deduplicar por jugador"
            )
        return tuple(problems)

    def dataset_dirs_overlap(self) -> str | None:
        """Ciencia y playtest no pueden coincidir NI estar uno dentro del otro:
        pyarrow lee un dataset de forma recursiva, asi que con
        BIOLAB_PLAYTEST_DATASET_DIR=data/solutions/playtest una lectura del
        parquet cientifico arrastraria las filas de playtest."""
        sci = self.dataset_dir.resolve()
        pt = self.playtest_dataset_dir.resolve()
        if sci == pt or sci in pt.parents or pt in sci.parents:
            return (
                f"BIOLAB_DATASET_DIR ({sci}) y BIOLAB_PLAYTEST_DATASET_DIR ({pt}) "
                "no pueden coincidir ni estar uno dentro del otro"
            )
        return None

    def ensure_dirs(self) -> None:
        """Crea solo lo que el proyecto escribe. No toca HF_HOME: eso lo gestiona
        la libreria de modelos, y crearlo aqui enmascara un HF_HOME mal apuntado."""
        for p in (self.data_dir, self.cache_dir, self.dataset_dir, self.string_cache_dir):
            p.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        """Para diagnostico y procedencia. Sin secretos: la sal se reporta como
        presente/ausente, NUNCA su valor."""
        return {
            "repo_root": str(self.repo_root),
            "data_dir": str(self.data_dir),
            "dataset_dir": str(self.dataset_dir),
            "playtest_dataset_dir": str(self.playtest_dataset_dir),
            "state_backend": self.state_backend,
            "state_db": str(self.state_db),
            "state_ttl_s": self.state_ttl_s,
            "basal_profiles": str(self.basal_profiles),
            "cache_dir": str(self.cache_dir),
            "hf_home": str(self.hf_home),
            "backend": self.backend,
            "synthetic_smoke_test": self.synthetic_smoke_test,
            "model_id": self.model_id,
            "load_4bit": self.load_4bit,
            "temperature": self.temperature,
            "n_genes": self.n_genes,
            "device": self.device,
            "cpu_offload": list(self.cpu_offload),
            "player_salt_set": self.player_salt is not None,
            "problems": list(self.validate()),
        }


def load_settings() -> Settings:
    """Lee el entorno ahora. Llamala en lugar de cachear: los tests cambian
    variables de entorno y un singleton congelado al importar los haria mentir."""
    return Settings()


settings = load_settings()
