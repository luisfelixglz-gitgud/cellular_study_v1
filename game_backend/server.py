"""
BioLab InSilico — Game Backend API (FastAPI)

Endpoints:
  - POST /simulate_turn: Loads basal profile from shared_data/, runs quantized
    CellGemma + ExpressionDecoder inference, and returns residual genes (+DEG/-DEG)
    along with a TimesFM trajectory projection.
  - POST /evaluate_boss: Checks if the residual vector exceeds the anomaly threshold;
    if so, queries STRING-db for the top-5 genes and returns a BossEntity with its
    associated 3D protein geometry.
  - POST /commit_discovery: Persists stabilized player trajectories into
    shared_data/player_datasets.parquet.
  - POST /commit_solution_v2: Ruta v2. Delega en game_backend.adapter_v2 y
    escribe el SOLUTION_SCHEMA de biolab.dataset (96 columnas, particionado).
    Convive con los endpoints legados sin tocarlos: ni comparten modelo de
    peticion, ni esquema, ni fichero de salida.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import subprocess
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# --- contratos y persistencia v2 -------------------------------------------
# Seguros a nivel de modulo: el paquete biolab no importa game_backend (solo
# biolab.inference lo hace, y de forma perezosa). game_backend.adapter_v2 si
# importa de ESTE modulo, asi que su import va dentro del handler: a nivel de
# modulo seria un ciclo.
from biolab.boss import DegenerateScaleError
from biolab.config import load_settings
from biolab.contracts import PlayerAction as PlayerActionV2
from biolab.dataset import SOLUTION_SCHEMA, build_row, write_solutions
from biolab.inference import InferenceConfigError, InferenceUnavailable
from game_backend.session_state import (
    SessionKey,
    SessionOwnershipError,
    SessionStateStore,
    SqliteStateStore,
    StaleTurnError,
    StateBackend,
    validate_ttl,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SHARED_DATA_DIR = BASE_DIR / "shared_data"
BASAL_PROFILES_PATH = SHARED_DATA_DIR / "basal_profiles.json"
PLAYER_DATASETS_PATH = SHARED_DATA_DIR / "player_datasets.parquet"

# Estado homeostatico por sesion para /commit_solution_v2. Se construye desde la
# configuracion en el primer uso (y al arrancar, para que un TTL invalido tumbe
# el proceso): SQLite por defecto, en memoria con BIOLAB_STATE_BACKEND=memory.
_STATE_STORES: dict[tuple, StateBackend] = {}
_STATE_LOCK = threading.Lock()


def get_state_store(settings=None) -> StateBackend:
    """Un almacen por configuracion (backend, ruta, TTL). Releer la configuracion
    en cada peticion permite a los tests cambiar de base sin reiniciar."""
    st = settings or load_settings()
    if st.state_backend == "memory":
        cfg: tuple = ("memory",)
    elif st.state_backend == "sqlite":
        cfg = ("sqlite", str(st.state_db), validate_ttl(st.state_ttl_s))
    else:
        raise InferenceConfigError(f"BIOLAB_STATE_BACKEND={st.state_backend!r} no reconocido")
    with _STATE_LOCK:
        store = _STATE_STORES.get(cfg)
        if store is None:
            store = SessionStateStore() if cfg[0] == "memory" else SqliteStateStore(cfg[1], ttl_s=cfg[2])
            _STATE_STORES[cfg] = store
        return store


# Semaforo de inferencia (pieza del PR D): protege la GPU (RTX 5070) frente a
# concurrencia simultanea devolviendo HTTP 429 + Retry-After sin bloquear el hilo.
# Por defecto 1 en backend `cellgemma` y 0 (sin limite) en smoke test sintetico,
# salvo que BIOLAB_MAX_CONCURRENT_INFERENCE fije un valor explicito.
_INFERENCE_SEMAPHORES: dict[int, threading.BoundedSemaphore] = {}
_INFERENCE_SEMAPHORE_LOCK = threading.Lock()
DEFAULT_RETRY_AFTER_S = 5


def _inference_concurrency_limit(settings) -> int:
    raw = os.environ.get("BIOLAB_MAX_CONCURRENT_INFERENCE")
    if raw is not None and raw.strip() != "":
        try:
            limit = int(raw)
        except ValueError as exc:
            raise InferenceConfigError(f"BIOLAB_MAX_CONCURRENT_INFERENCE invalido: {raw!r}") from exc
        if limit < 0:
            raise InferenceConfigError(f"BIOLAB_MAX_CONCURRENT_INFERENCE debe ser >= 0: {limit}")
        return limit
    return 1 if settings.backend == "cellgemma" else 0


def _retry_after_s() -> int:
    raw = os.environ.get("BIOLAB_RETRY_AFTER_S")
    if raw is None or raw.strip() == "":
        return DEFAULT_RETRY_AFTER_S
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_RETRY_AFTER_S
    return max(1, val)


def _get_inference_semaphore(limit: int) -> threading.BoundedSemaphore:
    with _INFERENCE_SEMAPHORE_LOCK:
        sem = _INFERENCE_SEMAPHORES.get(limit)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _INFERENCE_SEMAPHORES[limit] = sem
        return sem


STRING_API_URL = "https://string-db.org/api/json/network"
DEFAULT_DEG_THRESHOLD = 0.5
DEFAULT_ANOMALY_THRESHOLD = 2.5

DEFAULT_GENES = [
    "TP53",
    "MDM2",
    "CDKN1A",
    "BAX",
    "BCL2",
    "EGFR",
    "KRAS",
    "MYC",
    "STAT3",
    "AKT1",
    "MAPK1",
    "MTOR",
    "PTEN",
    "BRCA1",
    "CDK2",
    "IL6",
    "TNF",
    "NFKB1",
    "VEGFA",
    "HIF1A",
]

# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class PlayerAction(BaseModel):
    session_id: str = Field(..., description="Unique game session identifier")
    turn: int = Field(default=1, ge=1, description="Current simulation turn")
    cell_line: str = Field(default="HEK293T", description="Basal cell line / tissue profile key")
    action_type: Literal["perturbation", "compound", "crispr_ko", "cytokine", "stabilizer"] = Field(
        default="perturbation",
        description="Type of biological intervention applied by the player",
    )
    target: str = Field(..., description="Target gene, compound, or cytokine name (e.g. TP53, Doxorubicin)")
    dosage: float = Field(default=1.0, ge=0.0, le=100.0, description="Intervention intensity / concentration")
    horizon: int = Field(default=6, ge=1, le=24, description="TimesFM forecast horizon in turns")
    deg_threshold: float = Field(default=DEFAULT_DEG_THRESHOLD, ge=0.0, description="Threshold for +DEG / -DEG")
    history: list[float] = Field(
        default_factory=list,
        description="Optional history of prior anomaly scores for TimesFM context",
    )


class GeneDelta(BaseModel):
    gene: str
    basal: float
    predicted: float
    residual: float


class TimesFMProjection(BaseModel):
    model: str = "timesfm-2.0-quantized"
    horizon: int
    point_forecast: list[float]
    p10: list[float]
    p50: list[float]
    p90: list[float]
    predicted_stabilization_turn: int | None = None


class SimulateTurnResponse(BaseModel):
    session_id: str
    turn: int
    cell_line: str
    anomaly_score: float
    residual_vector: dict[str, float]
    upregulated_deg: list[GeneDelta] = Field(..., description="+DEG genes (residual >= threshold)")
    downregulated_deg: list[GeneDelta] = Field(..., description="-DEG genes (residual <= -threshold)")
    timesfm_projection: TimesFMProjection


class EvaluateBossRequest(BaseModel):
    session_id: str
    residual_vector: dict[str, float] = Field(..., min_length=1)
    anomaly_threshold: float = Field(default=DEFAULT_ANOMALY_THRESHOLD, gt=0.0)
    species: int = Field(default=9606, description="NCBI taxonomy ID (9606 = Homo sapiens)")


class StringInteraction(BaseModel):
    protein_a: str
    protein_b: str
    score: float


class ProteinNodeGeometry(BaseModel):
    gene: str
    residual: float
    position: list[float] = Field(..., min_length=3, max_length=3, description="[x, y, z] 3D coordinates")
    radius: float
    color_hex: str


class ProteinGeometry(BaseModel):
    hub_protein: str
    bounding_radius: float
    topology: str
    nodes: list[ProteinNodeGeometry]
    edges: list[dict[str, Any]]
    alphafold_ref: str


class BossEntity(BaseModel):
    boss_id: str
    name: str
    threat_level: Literal["MODERATE", "HIGH", "CRITICAL"]
    anomaly_score: float
    top_genes: list[dict[str, Any]]
    string_interactions: list[StringInteraction]
    protein_geometry: ProteinGeometry
    source: Literal["string-db", "local-fallback"]


class EvaluateBossResponse(BaseModel):
    session_id: str
    boss_triggered: bool
    anomaly_score: float
    threshold: float
    boss: BossEntity | None = None


class TrajectoryStep(BaseModel):
    turn: int
    action_type: str
    target: str
    dosage: float
    anomaly_score: float
    top_deg: dict[str, float] = Field(default_factory=dict)


class CommitDiscoveryRequest(BaseModel):
    session_id: str
    player_id: str
    cell_line: str = "HEK293T"
    stabilized: bool = Field(..., description="Whether the player achieved system stabilization")
    final_anomaly_score: float = Field(..., ge=0.0)
    trajectory: list[TrajectoryStep] = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CommitDiscoveryResponse(BaseModel):
    saved: bool
    rows_committed: int
    total_rows: int
    dataset_path: str
    message: str


# ---------------------------------------------------------------------------
# Basal Profile Store (shared_data/)
# ---------------------------------------------------------------------------


def ensure_shared_data() -> None:
    """Ensure shared_data/ and a default basal_profiles.json exist."""
    SHARED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not BASAL_PROFILES_PATH.exists():
        rng = np.random.default_rng(42)
        profiles: dict[str, dict[str, float]] = {}
        for cell_line, base_shift in [("HEK293T", 5.0), ("HeLa", 5.4), ("K562", 4.7), ("A549", 5.1)]:
            values = np.round(rng.uniform(2.0, 8.0, size=len(DEFAULT_GENES)) + (base_shift - 5.0), 4)
            profiles[cell_line] = {g: float(v) for g, v in zip(DEFAULT_GENES, values, strict=True)}
        BASAL_PROFILES_PATH.write_text(json.dumps(profiles, indent=2), encoding="utf-8")


def load_basal_profile(cell_line: str) -> dict[str, float]:
    """Load the basal expression profile for a cell line from shared_data/."""
    ensure_shared_data()
    profiles = json.loads(BASAL_PROFILES_PATH.read_text(encoding="utf-8"))
    if cell_line in profiles:
        return profiles[cell_line]
    # Fallback to first available profile if unknown cell line is requested
    first_key = next(iter(profiles))
    return profiles[first_key]


# ---------------------------------------------------------------------------
# Quantized CellGemma + ExpressionDecoder Engine
# ---------------------------------------------------------------------------


class CommitSolutionV2Request(BaseModel):
    """Peticion de la ruta v2. `action` es el PlayerAction v2 completo (optica,
    endocrino, n_samples, rng_seed); el resto es el veredicto de la partida, que
    el servidor no puede inferir."""

    action: PlayerActionV2
    outcome_label: Literal["solved", "partial", "failed"]
    reward: float = Field(0.0, ge=-1.0, le=1.0)
    verified: bool = False
    turns_used: int | None = Field(None, ge=1)
    verifier: str | None = None
    filter_clean: bool = Field(
        True,
        description=(
            "True (produccion): solo se escriben filas admitidas. False: se "
            "escriben tambien las rechazadas, marcadas con is_clean=False y su "
            "reject_reason, para inspeccionar la tuberia sin contaminar nada. "
            "No aplica a playtest: esas filas se guardan siempre, en su directorio."
        ),
    )
    # Solo puede BAJAR a playtest. Hoy, sin token, todo lo que no lo pida es
    # ciencia; derivar el origen en el servidor (denegar por defecto) es el PR D,
    # y es requisito antes de abrir el servidor a terceros.
    client_mode: Literal["science", "playtest"] | None = None


class CommitSolutionV2Response(BaseModel):
    """El veredicto viaja en la respuesta, no solo en el parquet: el cliente del
    juego necesita saber si su hallazgo entro al dataset y por que no."""

    is_clean: bool
    reject_reason: str | None
    rows_written: int
    rejected: dict[str, int]
    dataset_root: str
    schema_columns: int
    # procedencia del muestreo: lo que decide si la fila es valida
    inference_backend: str
    snr_provenance: str
    admits_clean: bool
    n_replicates: int
    snr_median: float
    # lo que el cliente pinta en pantalla
    boss_triggered: bool
    boss_severity: float
    boss_reason: str
    homeostatic_collapse: bool | None = None
    cell_danger_response: bool | None = None
    # memoria fisiologica entre turnos: True si el turno partio del estado que
    # dejo el turno anterior de la misma sesion
    homeostasis_carried: bool = False
    homeostasis_warning: str | None = None
    # science | playtest: de donde se considera que viene la partida
    client_origin: str = "science"


class QuantizedCellGemmaEngine:
    """
    Lightweight INT8-quantized surrogate for CellGemma + ExpressionDecoder.
    Uses deterministic int8 weight matrices + dequantization scales so inference
    is fast, reproducible, and ready to be swapped with a GGUF/ONNX checkpoint.
    """

    def __init__(self, latent_dim: int = 32, seed: int = 1337) -> None:
        self.latent_dim = latent_dim
        rng = np.random.default_rng(seed)
        # Quantized INT8 encoder/decoder weights + scales
        self._enc_w_q = rng.integers(-127, 128, size=(latent_dim, latent_dim), dtype=np.int8)
        self._enc_scale = np.float32(0.015)

    @staticmethod
    def _action_embedding(action: PlayerAction, dim: int) -> np.ndarray:
        key = f"{action.action_type}:{action.target.upper()}:{action.cell_line.upper()}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim).astype(np.float32)
        norm = np.linalg.norm(vec) + 1e-8
        return (vec / norm) * np.float32(math.log1p(action.dosage))

    def infer(
        self,
        basal_profile: dict[str, float],
        action: PlayerAction,
    ) -> dict[str, float]:
        """Run quantized CellGemma latent transform + ExpressionDecoder."""
        genes = list(basal_profile.keys())
        basal_vec = np.array([basal_profile[g] for g in genes], dtype=np.float32)
        n_genes = len(genes)

        # 1. Quantized CellGemma latent state
        act_emb = self._action_embedding(action, self.latent_dim)
        latent_fp = (act_emb @ self._enc_w_q.astype(np.float32)) * self._enc_scale
        latent_act = np.tanh(latent_fp)

        # 2. Quantized ExpressionDecoder projection to gene space
        dec_rng = np.random.default_rng(2026 + n_genes)
        dec_w_q = dec_rng.integers(-127, 128, size=(self.latent_dim, n_genes), dtype=np.int8)
        dec_scale = np.float32(0.025)
        delta = (latent_act @ dec_w_q.astype(np.float32)) * dec_scale

        # Direct target modulation if target matches a known gene
        target_upper = action.target.upper()
        for idx, gene in enumerate(genes):
            if gene.upper() == target_upper:
                sign = -1.0 if action.action_type in ("crispr_ko", "stabilizer") else 1.0
                delta[idx] += sign * float(1.5 * math.log1p(action.dosage))

        # Stabilizer dampens overall perturbation
        if action.action_type == "stabilizer":
            delta *= 0.35

        predicted = np.clip(basal_vec + delta, 0.0, None)
        return {g: round(float(p), 4) for g, p in zip(genes, predicted, strict=True)}


# ---------------------------------------------------------------------------
# TimesFM Trajectory Projector
# ---------------------------------------------------------------------------


class TimesFMProjector:
    """Projects future anomaly trajectory over a horizon using damped AR dynamics."""

    @staticmethod
    def project(current_anomaly: float, history: list[float], horizon: int) -> TimesFMProjection:
        series = list(history) + [current_anomaly]
        if len(series) >= 2:
            trend = float(series[-1] - series[-2]) * 0.45
        else:
            trend = -0.08 * current_anomaly

        point_forecast: list[float] = []
        p10: list[float] = []
        p50: list[float] = []
        p90: list[float] = []
        stab_turn: int | None = None

        val = float(current_anomaly)
        for step in range(1, horizon + 1):
            # Mean-reverting biological damping
            val = max(0.0, val * 0.92 + trend * (0.75**step))
            spread = 0.12 * math.sqrt(step) * max(val, 0.5)
            pf = round(val, 4)
            point_forecast.append(pf)
            p50.append(pf)
            p10.append(round(max(0.0, val - 1.28 * spread), 4))
            p90.append(round(val + 1.28 * spread, 4))
            if stab_turn is None and pf < 1.0:
                stab_turn = step

        return TimesFMProjection(
            horizon=horizon,
            point_forecast=point_forecast,
            p10=p10,
            p50=p50,
            p90=p90,
            predicted_stabilization_turn=stab_turn,
        )


# ---------------------------------------------------------------------------
# STRING-db Client & BossEntity Builder
# ---------------------------------------------------------------------------


async def query_string_db(
    genes: list[str], species: int = 9606
) -> tuple[list[StringInteraction], Literal["string-db", "local-fallback"]]:
    """Query STRING-db REST API for protein-protein interactions among top genes."""
    params = {
        "identifiers": "\r".join(genes),
        "species": species,
        "caller_identity": "BioLab_InSilico",
    }
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(STRING_API_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
            interactions = [
                StringInteraction(
                    protein_a=item.get("preferredName_A", item.get("stringId_A", "")),
                    protein_b=item.get("preferredName_B", item.get("stringId_B", "")),
                    score=round(float(item.get("score", 0.0)), 4),
                )
                for item in payload
            ]
            return interactions, "string-db"
    except Exception:
        # Deterministic local fallback if offline or STRING-db is unreachable
        fallback: list[StringInteraction] = []
        for i in range(len(genes)):
            for j in range(i + 1, len(genes)):
                score = round(0.55 + 0.35 * ((i + j) % 3) / 2.0, 4)
                fallback.append(StringInteraction(protein_a=genes[i], protein_b=genes[j], score=score))
        return fallback, "local-fallback"


def build_protein_geometry(
    top_genes: list[tuple[str, float]],
    interactions: list[StringInteraction],
) -> ProteinGeometry:
    """Generate 3D protein complex geometry metadata for the game client."""
    degree: dict[str, int] = {g: 0 for g, _ in top_genes}
    for edge in interactions:
        if edge.protein_a in degree:
            degree[edge.protein_a] += 1
        if edge.protein_b in degree:
            degree[edge.protein_b] += 1

    hub_protein = max(degree.items(), key=lambda kv: (kv[1], abs(dict(top_genes).get(kv[0], 0.0))))[0]

    nodes: list[ProteinNodeGeometry] = []
    n = len(top_genes)
    for idx, (gene, residual) in enumerate(top_genes):
        angle = (2.0 * math.pi * idx) / max(n, 1)
        is_hub = gene == hub_protein
        r_orbit = 0.0 if is_hub else 2.5 + 0.4 * abs(residual)
        x = round(r_orbit * math.cos(angle), 4)
        y = round(r_orbit * math.sin(angle), 4)
        z = round(0.6 * residual, 4)
        nodes.append(
            ProteinNodeGeometry(
                gene=gene,
                residual=round(residual, 4),
                position=[x, y, z],
                radius=round(0.65 + min(abs(residual) * 0.25, 1.2), 4),
                color_hex="#E63946" if residual >= 0 else "#457B9D",
            )
        )

    edges = [{"source": e.protein_a, "target": e.protein_b, "weight": e.score} for e in interactions]
    max_dist = max((math.sqrt(sum(c * c for c in node.position)) + node.radius for node in nodes), default=1.0)
    topology = "dense-complex" if len(edges) >= n else "star-hub"

    return ProteinGeometry(
        hub_protein=hub_protein,
        bounding_radius=round(max_dist, 4),
        topology=topology,
        nodes=nodes,
        edges=edges,
        alphafold_ref=f"https://alphafold.ebi.ac.uk/search/text/{hub_protein}",
    )


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Valida el TTL y abre (o crea) la base de estado al ARRANCAR: un TTL de 0,
    # negativo o en milisegundos tumba el proceso aqui, no a mitad de partida.
    # Lo mismo si ciencia y playtest comparten directorio o uno contiene al otro.
    st = load_settings()
    overlap = st.dataset_dirs_overlap()
    if overlap:
        raise ValueError(overlap)
    get_state_store(st)
    yield


app = FastAPI(
    title="BioLab InSilico — Game Backend API",
    version="0.1.0",
    description="FastAPI backend for CellGemma + ExpressionDecoder simulation, STRING-db Boss evaluation, and discovery persistence.",
    lifespan=_lifespan,
)

cellgemma_engine = QuantizedCellGemmaEngine()
timesfm_projector = TimesFMProjector()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/simulate_turn", response_model=SimulateTurnResponse)
async def simulate_turn(action: PlayerAction) -> SimulateTurnResponse:
    basal_profile = load_basal_profile(action.cell_line)
    predicted_profile = cellgemma_engine.infer(basal_profile, action)

    residual_vector: dict[str, float] = {}
    upregulated: list[GeneDelta] = []
    downregulated: list[GeneDelta] = []

    for gene, basal_val in basal_profile.items():
        pred_val = predicted_profile[gene]
        res = round(pred_val - basal_val, 4)
        residual_vector[gene] = res
        delta_obj = GeneDelta(gene=gene, basal=basal_val, predicted=pred_val, residual=res)
        if res >= action.deg_threshold:
            upregulated.append(delta_obj)
        elif res <= -action.deg_threshold:
            downregulated.append(delta_obj)

    upregulated.sort(key=lambda g: g.residual, reverse=True)
    downregulated.sort(key=lambda g: g.residual)

    anomaly_score = round(float(np.linalg.norm(list(residual_vector.values()))), 4)
    projection = timesfm_projector.project(
        current_anomaly=anomaly_score,
        history=action.history,
        horizon=action.horizon,
    )

    return SimulateTurnResponse(
        session_id=action.session_id,
        turn=action.turn,
        cell_line=action.cell_line,
        anomaly_score=anomaly_score,
        residual_vector=residual_vector,
        upregulated_deg=upregulated,
        downregulated_deg=downregulated,
        timesfm_projection=projection,
    )


@app.post("/evaluate_boss", response_model=EvaluateBossResponse)
async def evaluate_boss(request: EvaluateBossRequest) -> EvaluateBossResponse:
    anomaly_score = round(float(np.linalg.norm(list(request.residual_vector.values()))), 4)

    if anomaly_score <= request.anomaly_threshold:
        return EvaluateBossResponse(
            session_id=request.session_id,
            boss_triggered=False,
            anomaly_score=anomaly_score,
            threshold=request.anomaly_threshold,
            boss=None,
        )

    top_5 = sorted(
        request.residual_vector.items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:5]
    top_gene_names = [g for g, _ in top_5]

    interactions, source = await query_string_db(top_gene_names, species=request.species)
    geometry = build_protein_geometry(top_5, interactions)

    if anomaly_score >= request.anomaly_threshold * 2.0:
        threat_level: Literal["MODERATE", "HIGH", "CRITICAL"] = "CRITICAL"
    elif anomaly_score >= request.anomaly_threshold * 1.4:
        threat_level = "HIGH"
    else:
        threat_level = "MODERATE"

    boss_id = f"BOSS-{geometry.hub_protein}-{hashlib.md5(request.session_id.encode()).hexdigest()[:6].upper()}"
    boss = BossEntity(
        boss_id=boss_id,
        name=f"Aberrant {geometry.hub_protein} Complex",
        threat_level=threat_level,
        anomaly_score=anomaly_score,
        top_genes=[{"gene": g, "residual": round(v, 4)} for g, v in top_5],
        string_interactions=interactions,
        protein_geometry=geometry,
        source=source,
    )

    return EvaluateBossResponse(
        session_id=request.session_id,
        boss_triggered=True,
        anomaly_score=anomaly_score,
        threshold=request.anomaly_threshold,
        boss=boss,
    )


@app.post("/commit_discovery", response_model=CommitDiscoveryResponse)
async def commit_discovery(request: CommitDiscoveryRequest) -> CommitDiscoveryResponse:
    if not request.stabilized:
        raise HTTPException(
            status_code=400,
            detail="Trajectory was not stabilized; only stabilized trajectories can be committed to player_datasets.parquet.",
        )

    SHARED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    committed_at = datetime.now(UTC).isoformat()

    rows = [
        {
            "session_id": request.session_id,
            "player_id": request.player_id,
            "cell_line": request.cell_line,
            "stabilized": request.stabilized,
            "final_anomaly_score": float(request.final_anomaly_score),
            "turn": step.turn,
            "action_type": step.action_type,
            "target": step.target,
            "dosage": float(step.dosage),
            "step_anomaly_score": float(step.anomaly_score),
            "top_deg_json": json.dumps(step.top_deg),
            "metadata_json": json.dumps(request.metadata),
            "committed_at": committed_at,
        }
        for step in request.trajectory
    ]

    new_table = pa.Table.from_pylist(rows)

    if PLAYER_DATASETS_PATH.exists():
        existing_table = pq.read_table(PLAYER_DATASETS_PATH)
        combined_table = pa.concat_tables([existing_table, new_table])
    else:
        combined_table = new_table

    pq.write_table(combined_table, PLAYER_DATASETS_PATH)

    return CommitDiscoveryResponse(
        saved=True,
        rows_committed=len(rows),
        total_rows=combined_table.num_rows,
        dataset_path=str(PLAYER_DATASETS_PATH),
        message="Stabilized discovery trajectory committed successfully.",
    )


def client_origin(body_mode: str | None, header_mode: str | None) -> str:
    """Origen de la partida segun lo que DECLARA el cliente.

    Solo sirve para bajar a playtest: cualquiera de las dos senales lo pide y
    gana. Un valor de cabecera desconocido es un error de la peticion (422), no
    se adivina. Mientras no exista el PR D (origen derivado en el servidor con
    token e identidad de Tailscale), un cliente que no declara nada cuenta como
    ciencia: el servidor solo debe escuchar en 127.0.0.1.
    """
    header = None
    if header_mode is not None:
        header = header_mode.strip().lower()
        if header not in ("science", "playtest"):
            raise HTTPException(status_code=422, detail=f"X-Client-Mode desconocido: {header_mode!r}")
    if "playtest" in (body_mode, header):
        return "playtest"
    return "science"


_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})
_LOCAL_PEERS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _csv_set(name: str, *, lower: bool = False) -> set[str]:
    raw = os.environ.get(name, "")
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return {x.lower() for x in items} if lower else set(items)


def resolve_tailscale_peer(peer_host: str | None) -> str | None:
    """Resuelve la identidad del par desde la conexion via `tailscale whois --json`.

    Solo se llama cuando BIOLAB_TRUST_TAILSCALE_WHOIS=1. Nunca confia en cabeceras
    enviadas por el cliente.
    """
    if not peer_host or peer_host in _LOCAL_PEERS:
        return None
    try:
        proc = subprocess.run(
            ["tailscale", "whois", "--json", peer_host],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return None
    login = (data.get("UserProfile") or {}).get("LoginName")
    if isinstance(login, str) and login.strip():
        return f"tailscale:{login.strip().lower()}"
    return None


def _bearer_token(authorization: str | None) -> str | None:
    if authorization is None or not authorization.strip():
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(
            status_code=401,
            detail="cabecera Authorization invalida: se esperaba 'Bearer <token>'",
        )
    return parts[1].strip()


def client_principal(tailscale_login: str | None, authorization: str | None) -> str:
    """Identidad del llamante para aislar sesiones (primera pieza del PR D).

    Prioridad:
    1. `Tailscale-User-Login` (inyectada por `tailscale serve`, que limpia la del cliente).
    2. `Authorization: Bearer <token>` (se guarda solo un prefijo SHA-256, nunca el secreto).
    3. `"local"` en 127.0.0.1 sin cabeceras de identidad.
    """
    if tailscale_login is not None and tailscale_login.strip():
        return f"tailscale:{tailscale_login.strip().lower()}"
    token = _bearer_token(authorization)
    if token is not None:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        return f"token:{digest}"
    return "local"


def resolve_caller_identity(
    peer_host: str | None,
    tailscale_login: str | None,
    authorization: str | None,
) -> tuple[str, bool]:
    """Deriva `(principal, has_science_token)` desde la conexion y/o token.

    Si BIOLAB_TRUST_TAILSCALE_WHOIS=1, la identidad Tailscale sale de `tailscale whois`
    sobre la IP del par y se ignora la cabecera `Tailscale-User-Login`.
    """
    token = _bearer_token(authorization)
    has_science_token = False
    if token is not None:
        allowed_tokens = _csv_set("BIOLAB_SCIENCE_TOKENS")
        has_science_token = any(hmac.compare_digest(token, allowed) for allowed in allowed_tokens)

    if _env_truthy("BIOLAB_TRUST_TAILSCALE_WHOIS"):
        ts_peer = resolve_tailscale_peer(peer_host)
        if ts_peer is not None:
            return ts_peer, has_science_token
        if token is not None:
            digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"token:{digest}", has_science_token
        return "local", has_science_token

    principal = client_principal(tailscale_login, authorization)
    return principal, has_science_token


def server_origin(
    body_mode: str | None,
    header_mode: str | None,
    *,
    principal: str,
    has_science_token: bool,
    peer_host: str | None,
) -> str:
    """Decide `science` vs `playtest` en el servidor (PR D).

    - `client_mode` / `X-Client-Mode` solo puede bajar a `playtest`, nunca subir a `science`.
    - Con `BIOLAB_STRICT_ORIGIN=1` (exposicion en red): por omision se deniega (`playtest`),
      y solo cuenta como `science` un token valido en `BIOLAB_SCIENCE_TOKENS`, un principal
      listado en `BIOLAB_SCIENCE_PRINCIPALS`, o `local` en loopback con `BIOLAB_ALLOW_LOCAL_SCIENCE=1`.
    """
    requested = client_origin(body_mode, header_mode)
    if requested == "playtest":
        return "playtest"
    if not _env_truthy("BIOLAB_STRICT_ORIGIN"):
        return "science"
    if has_science_token:
        return "science"
    allowed_principals = _csv_set("BIOLAB_SCIENCE_PRINCIPALS", lower=True)
    if principal.lower() in allowed_principals:
        return "science"
    if principal == "local" and peer_host in _LOCAL_PEERS and _env_truthy("BIOLAB_ALLOW_LOCAL_SCIENCE"):
        return "science"
    return "playtest"


@app.middleware("http")
async def hide_docs_for_playtest(request: Request, call_next):
    """Oculta /docs, /redoc y /openapi.json para playtest o cuando BIOLAB_HIDE_DOCS=1."""
    if request.url.path in _DOCS_PATHS:
        if _env_truthy("BIOLAB_HIDE_DOCS"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        if _env_truthy("BIOLAB_STRICT_ORIGIN"):
            peer_host = request.client.host if request.client else None
            try:
                principal, has_token = resolve_caller_identity(
                    peer_host,
                    request.headers.get("Tailscale-User-Login"),
                    request.headers.get("Authorization"),
                )
                origin = server_origin(
                    None,
                    request.headers.get("X-Client-Mode"),
                    principal=principal,
                    has_science_token=has_token,
                    peer_host=peer_host,
                )
            except HTTPException:
                origin = "playtest"
            if origin != "science":
                return JSONResponse({"detail": "Not Found"}, status_code=404)
    return await call_next(request)


@app.post("/commit_solution_v2", response_model=CommitSolutionV2Response)
async def commit_solution_v2(
    request: CommitSolutionV2Request,
    http_request: Request,
    x_client_mode: str | None = Header(None, alias="X-Client-Mode"),
    tailscale_user_login: str | None = Header(None, alias="Tailscale-User-Login"),
    authorization: str | None = Header(None, alias="Authorization"),
) -> CommitSolutionV2Response:
    """Resuelve un turno v2 y persiste la fila en el SOLUTION_SCHEMA.

    No toca /simulate_turn ni /commit_discovery: esta ruta tiene su propio modelo
    de peticion, su propio esquema y su propio fichero de salida
    (BIOLAB_DATASET_DIR, particionado), de modo que el cliente legado sigue
    funcionando sin cambios.

    El import de adapter_v2 es perezoso porque adapter_v2 importa de este modulo:
    a nivel de modulo seria un ciclo. Tambien difiere al primer uso la extension
    idempotente del panel fisiologico del Source, que adapter_v2 hace al
    importarse.

    Fallos: un backend mal configurado o una dependencia ausente devuelven 503 con
    el motivo. NUNCA se degrada a un muestreo sintetico de forma silenciosa: eso
    contaminaria el dataset con ruido de nuestras propias formulas marcado como
    dato valido.
    """
    from game_backend.adapter_v2 import resolve_turn_v2_with_state

    settings = load_settings()
    overlap = settings.dataset_dirs_overlap()
    if overlap:
        raise HTTPException(status_code=503, detail=f"directorios de dataset mal configurados: {overlap}")
    peer_host = http_request.client.host if http_request.client else None
    principal, has_science_token = resolve_caller_identity(peer_host, tailscale_user_login, authorization)
    origin = server_origin(
        request.client_mode,
        x_client_mode,
        principal=principal,
        has_science_token=has_science_token,
        peer_host=peer_host,
    )
    try:
        store = get_state_store(settings)
    except ValueError as exc:  # TTL o backend de estado mal configurados
        raise HTTPException(status_code=503, detail=f"almacen de estado mal configurado: {exc}") from exc
    session_id = str(request.action.session_id)
    owner = store.owner(origin, session_id)
    if owner is not None and owner != principal:
        raise HTTPException(status_code=403, detail=f"sesion {session_id!r} pertenece a otro principal")
    session_key = SessionKey(origin, principal, session_id)
    turn = request.action.turn
    latest = store.latest_turn(session_key)
    if latest is not None and turn < latest:
        # Reenviar un turno ya superado reescribiria el pasado de la celula y
        # dejaria el estado guardado incoherente con el ultimo turno jugado.
        # Reenviar el MISMO ultimo turno si se permite: es un reintento y parte
        # del mismo estado (t-1), asi que da la misma fila.
        raise HTTPException(
            status_code=409,
            detail=f"turno {turn} ya superado: el ultimo turno guardado de esta sesion es {latest}",
        )
    start, carry_warning = store.start_state(session_key, turn)
    try:
        limit = _inference_concurrency_limit(settings)
    except InferenceConfigError as exc:
        raise HTTPException(status_code=503, detail=f"configuracion de inferencia invalida: {exc}") from exc
    sem = _get_inference_semaphore(limit) if limit > 0 else None
    if sem is not None and not sem.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="servidor ocupado: inferencia en curso, reintenta mas tarde",
            headers={"Retry-After": str(_retry_after_s())},
        )
    try:
        state, encounter, state_out = resolve_turn_v2_with_state(request.action, state=start)
    except InferenceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except InferenceConfigError as exc:  # modos excluyentes, backend desconocido
        raise HTTPException(status_code=503, detail=f"configuracion de inferencia invalida: {exc}") from exc
    except DegenerateScaleError as exc:
        # Fallo interno de escala robusta nula: nunca disfrazarlo de 422 (error del cliente).
        raise HTTPException(status_code=500, detail=f"escala robusta degenerada en el motor: {exc}") from exc
    except ValueError as exc:
        # Peticion valida en el contrato pero incoherente para el motor. Antes
        # cualquier ValueError salia como 503 "configuracion invalida", incluido un
        # turno solo hormonal: el cliente leia un fallo del servidor donde habia
        # un problema de la peticion.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if sem is not None:
            sem.release()

    # Se guarda en cuanto el turno se resuelve, antes de escribir la fila: la
    # celula vivio el turno aunque la fila no pase el filtro de limpieza.
    if state_out is not None:
        try:
            store.save(session_key, turn, state_out, check_owner=True)
        except SessionOwnershipError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except StaleTurnError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if carry_warning is not None:
        state = state.model_copy(update={"warnings": [*state.warnings, carry_warning]})

    row = build_row(
        request.action,
        state,
        encounter,
        outcome_label=request.outcome_label,
        reward=request.reward,
        verified=request.verified,
        turns_used=request.turns_used or request.action.turn,
        verifier=request.verifier,
        player_salt=settings.player_salt or "rotate-me",
        client_origin=origin,
    )
    # Doble barrera para playtest: la regla cero de is_clean() la rechaza Y va a
    # otro directorio, asi que el parquet cientifico ni se abre. Se guarda
    # siempre (sirve para analizar la experiencia de juego), sin filter_clean.
    if origin == "playtest":
        target = settings.playtest_dataset_dir
        result = write_solutions([row], target, filter_clean=False)
    else:
        target = settings.dataset_dir
        result = write_solutions([row], target, filter_clean=request.filter_clean)

    physiology = state.physiology
    sampling = state.sampling
    return CommitSolutionV2Response(
        is_clean=bool(row["is_clean"]),
        reject_reason=row["reject_reason"],
        rows_written=result["written"],
        rejected=result["rejected"],
        dataset_root=str(target),
        schema_columns=len(SOLUTION_SCHEMA),
        inference_backend=sampling.backend if sampling else "unknown",
        snr_provenance=sampling.snr_provenance if sampling else "approximated",
        admits_clean=bool(sampling.admits_clean) if sampling else False,
        n_replicates=sampling.n_replicates if sampling else 1,
        snr_median=sampling.snr_median if sampling else 0.0,
        boss_triggered=encounter.triggered,
        boss_severity=float(encounter.severity),
        boss_reason=encounter.reason,
        homeostatic_collapse=physiology.homeostatic_collapse if physiology else None,
        cell_danger_response=physiology.cell_danger_response if physiology else None,
        homeostasis_carried=start is not None,
        homeostasis_warning=carry_warning,
        client_origin=origin,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
