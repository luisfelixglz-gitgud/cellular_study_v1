"""Integracion de POST /commit_solution_v2 por HTTP.

Dos propiedades se prueban aqui y en ningun otro sitio:

1. En modo Prueba de Tuberia la fila llega al parquet **marcada**: is_clean=False
   y reject_reason="synthetic_smoke_test". El esquema se ejercita de punta a
   punta (Pydantic -> adapter -> pyarrow -> disco -> relectura) sin que una sola
   fila pueda confundirse con dato de entrenamiento.
2. Pedir el modo Cientifico sin sus dependencias devuelve 503 con el motivo.
   NUNCA 200 con un muestreo sintetico por debajo: un respaldo silencioso meteria
   ruido de nuestras propias formulas en el dataset marcado como dato valido.

Tambien se prueba que los endpoints legados siguen intactos, porque el valor de
esta ruta esta en convivir, no en sustituir.
"""

from __future__ import annotations

import importlib.util
from uuid import uuid4

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from biolab.inference import CellGemmaSampler, InferenceUnavailable
from game_backend.server import PLAYER_DATASETS_PATH, app

TORCH_PRESENTE = importlib.util.find_spec("torch") is not None

ENV_KEYS = (
    "INFERENCE_BACKEND",
    "SYNTHETIC_SMOKE_TEST",
    "BIOLAB_DATASET_DIR",
    "BIOLAB_PLAYER_SALT",
    "CELLGEMMA_MODEL_ID",
    "CELLGEMMA_DEVICE",
)


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def smoke_env(monkeypatch, tmp_path):
    """Modo Prueba de Tuberia, con el dataset en un directorio temporal.

    El entorno se limpia entero: una variable heredada de otra prueba cambiaria
    el modo de inferencia y la asercion mediria otra cosa.
    """
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "solutions"))
    monkeypatch.setenv("BIOLAB_PLAYER_SALT", "test-salt")
    return tmp_path / "solutions"


def _action(**kw) -> dict:
    """PlayerAction v2 con optica y eje endocrino: ejercita las tres familias de
    columnas (base, fisica, fisiologica) en una sola peticion."""
    base = {
        "schema_version": "1.1.0",
        "session_id": str(uuid4()),
        "player_id": "pytest-v2",
        "turn": 1,
        "context": {"cell_type": "CL:0000057", "baseline_id": "HEK293T"},
        "perturbations": [
            {
                "gene_symbol": "NFKB1",
                "mode": "optogenetic",
                "intensity": 1.0,
                "optics": {
                    "wavelength_nm": 470.0,
                    "power_mw": 15.0,
                    "pulse_hz": 20.0,
                    "duty_cycle": 0.25,
                    "tissue_depth_mm": 0.5,
                },
            },
            {
                "gene_symbol": "NR3C1",
                "mode": "endocrine",
                "intensity": 1.0,
                "endocrine": {"hormone": "cortisol", "level": 1.0, "delay_turns": 0},
            },
        ],
        "horizon_steps": 8,
        "n_samples": 6,
        "rng_seed": 42,
        "client_version": "pytest",
    }
    base.update(kw)
    return base


def _ko_k562_action(**kw) -> dict:
    """La UNICA forma de jugada que el contrato oficial sabe expresar hoy: un
    knockdown CRISPRi sobre K562 (`biolab/cellgemma.resolve_dataset`). Cualquier
    otra combinacion de modo y linaje la rechaza el contrato con 422 antes de
    tocar la GPU, asi que para probar el fallo por falta de dependencias hay que
    usar esta."""
    base = {
        "schema_version": "1.1.0",
        "session_id": str(uuid4()),
        "player_id": "pytest-v2",
        "turn": 1,
        "context": {"cell_type": "CL:0000057", "baseline_id": "K562"},
        "perturbations": [{"gene_symbol": "MYC", "mode": "silence_full", "intensity": 1.0}],
        "horizon_steps": 8,
        "n_samples": 6,
        "rng_seed": 42,
        "client_version": "pytest",
    }
    base.update(kw)
    return base


def _payload(**kw) -> dict:
    body = {
        "action": _action(),
        "outcome_label": "solved",
        "reward": 1.0,
        "verified": True,
        "filter_clean": False,
    }
    body.update(kw)
    return body


# --------------------------------------------------- modo prueba de tuberia
def test_la_ruta_v2_marca_la_fila_del_modo_smoke(client, smoke_env):
    r = client.post("/commit_solution_v2", json=_payload())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["is_clean"] is False
    assert body["reject_reason"] == "synthetic_smoke_test"
    assert body["inference_backend"] == "surrogate-smoke"
    assert body["snr_provenance"] == "synthetic_smoke"
    assert body["admits_clean"] is False
    assert body["n_replicates"] == 6
    assert body["rows_written"] == 1
    assert body["rejected"] == {"synthetic_smoke_test": 1}
    assert body["schema_columns"] == 97


def test_el_parquet_en_disco_lleva_el_veredicto(client, smoke_env):
    """Lo que importa no es la respuesta HTTP, es lo que queda escrito."""
    assert client.post("/commit_solution_v2", json=_payload()).status_code == 200
    t = pq.ParquetDataset(str(smoke_env)).read()
    assert t.num_rows == 1
    assert t.num_columns == 97
    assert t.column("is_clean").to_pylist() == [False]
    assert t.column("reject_reason").to_pylist() == ["synthetic_smoke_test"]
    assert t.column("snr_provenance").to_pylist() == ["synthetic_smoke"]
    assert t.column("admits_clean").to_pylist() == [False]


def test_las_tres_familias_de_columnas_viajan_llenas(client, smoke_env):
    """Una fila con optica y endocrino debe traer fisica Y fisiologia, no NULL."""
    assert client.post("/commit_solution_v2", json=_payload()).status_code == 200
    t = pq.ParquetDataset(str(smoke_env)).read()
    assert t.column("opt_modality").to_pylist() == ["optogenetic"]
    assert t.column("opt_irradiance_eff_mw_mm2")[0].as_py() > 0.0
    assert t.column("atp_final")[0].as_py() is not None
    # el eje del cortisol lleva senal donde el escalar se cancela
    assert t.column("cortisol_axis_mod")[0].as_py() == pytest.approx(1.0)
    assert t.column("receptor_sensitivity")[0].as_py() < 1.0
    assert t.column("hormone_modifier")[0].as_py() == pytest.approx(1.0, abs=0.01)


def test_en_produccion_el_modo_smoke_no_escribe_nada(client, smoke_env):
    """filter_clean=True es el camino de produccion: ni una fila sintetica."""
    r = client.post("/commit_solution_v2", json=_payload(filter_clean=True))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["rows_written"] == 0
    assert body["rejected"] == {"synthetic_smoke_test": 1}
    assert not smoke_env.exists() or list(smoke_env.rglob("*.parquet")) == []


def test_el_veredicto_no_depende_de_outcome_ni_de_reward(client, smoke_env):
    """La regla del muestreo es la PRIMERA y manda sobre todo lo demas: una
    partida perfecta y verificada sigue fuera si las replicas no son reales."""
    r = client.post("/commit_solution_v2", json=_payload(outcome_label="solved", reward=1.0, verified=True))
    assert r.json()["reject_reason"] == "synthetic_smoke_test"


def test_cada_peticion_relee_el_entorno(client, monkeypatch, tmp_path):
    """Un singleton de configuracion congelado al importar haria que el modo no
    cambiase nunca en caliente, y este test es lo que lo detecta."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    uno = client.post("/commit_solution_v2", json=_payload()).json()
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "b"))
    dos = client.post("/commit_solution_v2", json=_payload()).json()
    assert uno["dataset_root"] != dos["dataset_root"]
    assert (tmp_path / "a").is_dir() and (tmp_path / "b").is_dir()


# ------------------------------------------------- rechazo del modo cientifico
def test_el_contrato_dice_que_solo_el_cientifico_admite_limpio():
    """La propiedad estructural, sin depender del entorno."""
    assert CellGemmaSampler.admits_clean is True
    from biolab.inference import SyntheticSmokeSampler

    assert SyntheticSmokeSampler.admits_clean is False


def test_el_503_propaga_el_motivo_verbatim(client, monkeypatch, tmp_path):
    """Determinista: la causa se inyecta, lo que se prueba es que el endpoint la
    traduce a 503 con el texto intacto y NO la convierte en un 500 opaco ni la
    silencia con un 200."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    import game_backend.adapter_v2 as av

    motivo = (
        "backend cellgemma pedido pero falta una dependencia: marcador. "
        "NO se cae al surrogate: eso contaminaria el dataset."
    )

    def explota(*a, **kw):
        raise InferenceUnavailable(motivo)

    monkeypatch.setattr(av, "resolve_turn_v2_with_state", explota)
    r = client.post("/commit_solution_v2", json=_payload())
    assert r.status_code == 503
    assert r.json()["detail"] == motivo
    # y nada se escribio
    assert not (tmp_path / "ds").exists() or list((tmp_path / "ds").rglob("*.parquet")) == []


@pytest.mark.skipif(
    TORCH_PRESENTE,
    reason="torch instalado: la carga real del checkpoint no se ejercita en la suite",
)
def test_el_modo_cientifico_sin_gpu_devuelve_503_real(client, monkeypatch, tmp_path):
    """Sin mocks: se pide el backend cientifico de verdad y debe fallar ruidoso.

    Este test es el que de verdad protege el dataset. Si algun dia alguien
    introduce un respaldo al surrogate, aqui saldria 200 con is_clean=True.
    """
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INFERENCE_BACKEND", "cellgemma")
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "0")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    r = client.post("/commit_solution_v2", json=_payload(action=_ko_k562_action()))
    assert r.status_code == 503, f"esperaba 503, salio {r.status_code}: {r.text}"
    detalle = r.json()["detail"].lower()
    assert "dependencia" in detalle
    assert "surrogate" in detalle  # dice explicitamente que no degrada
    assert not (tmp_path / "ds").exists() or list((tmp_path / "ds").rglob("*.parquet")) == []


def test_los_modos_excluyentes_devuelven_503(client, monkeypatch, tmp_path):
    """Una configuracion imposible se para en el arranque de la peticion, no en
    la fila 40.000."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INFERENCE_BACKEND", "cellgemma")
    monkeypatch.setenv("SYNTHETIC_SMOKE_TEST", "1")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    r = client.post("/commit_solution_v2", json=_payload())
    assert r.status_code == 503
    assert "excluyentes" in r.json()["detail"]


def test_un_backend_desconocido_devuelve_503(client, monkeypatch, tmp_path):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("INFERENCE_BACKEND", "gpt-casero")
    monkeypatch.setenv("BIOLAB_DATASET_DIR", str(tmp_path / "ds"))
    r = client.post("/commit_solution_v2", json=_payload())
    assert r.status_code == 503
    assert "no reconocido" in r.json()["detail"]


# ----------------------------------------------------- validacion de contrato
def test_una_accion_incoherente_se_rechaza_con_422(client, smoke_env):
    """Modo optico sin parametros opticos: lo para Pydantic antes de llegar al
    motor, asi que nunca produce una fila a medias."""
    mala = _action(perturbations=[{"gene_symbol": "NFKB1", "mode": "optogenetic"}])
    r = client.post("/commit_solution_v2", json=_payload(action=mala))
    assert r.status_code == 422
    assert "optics" in r.text
    assert not smoke_env.exists() or list(smoke_env.rglob("*.parquet")) == []


def test_un_outcome_label_invalido_se_rechaza_con_422(client, smoke_env):
    r = client.post("/commit_solution_v2", json=_payload(outcome_label="ganado"))
    assert r.status_code == 422


# ------------------------------------------------- convivencia con lo legado
def test_la_ruta_v2_no_toca_el_parquet_legado(client, smoke_env):
    antes = PLAYER_DATASETS_PATH.stat().st_mtime if PLAYER_DATASETS_PATH.exists() else None
    assert client.post("/commit_solution_v2", json=_payload()).status_code == 200
    despues = PLAYER_DATASETS_PATH.stat().st_mtime if PLAYER_DATASETS_PATH.exists() else None
    assert antes == despues


def test_el_contrato_legado_de_simulate_turn_sigue_intacto(client):
    """Regresion real: el mismo cuerpo que aceptaba antes de la ruta v2 debe
    seguir devolviendo 200 y su esquema de respuesta propio. Los campos son los
    del PlayerAction legado (sin player_id, con action_type de su propio Literal),
    que la ruta v2 no comparte."""
    assert client.get("/health").status_code == 200
    legado = {
        "session_id": "s-legacy",
        "cell_line": "HEK293T",
        "action_type": "perturbation",
        "target": "TP53",
        "dosage": 0.5,
        "turn": 1,
        "horizon": 8,
    }
    r = client.post("/simulate_turn", json=legado)
    assert r.status_code == 200, r.text
    cuerpo = r.json()
    for clave in ("anomaly_score", "residual_vector", "upregulated_deg", "downregulated_deg", "timesfm_projection"):
        assert clave in cuerpo, f"falta {clave}: {list(cuerpo)}"
    # su propio esquema, intacto: nada de la procedencia v2
    for intrusa in ("is_clean", "reject_reason", "snr_provenance", "admits_clean"):
        assert intrusa not in cuerpo, intrusa


def test_las_cuatro_rutas_coexisten(client):
    rutas = {r.path for r in app.routes if hasattr(r, "path")}
    for esperada in ("/simulate_turn", "/evaluate_boss", "/commit_discovery", "/commit_solution_v2", "/health"):
        assert esperada in rutas, esperada
