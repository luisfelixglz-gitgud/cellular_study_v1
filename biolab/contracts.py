"""Contrato juego <-> backend de simulacion (BioLab InSilico).

Fuente unica de verdad: de estos modelos se generan los JSON Schema que consume
el cliente (scripts/export_json_schema.py).

Convenciones numericas:
- Expresion en log1p(CPM). Todo delta es log-fold frente al perfil de referencia.
- El cliente nunca recibe el vector completo de genes: recibe top-K esparso.
- Genes identificados por simbolo HGNC y, opcionalmente, Ensembl ID.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.1.0"
SUPPORTED_SCHEMA_VERSIONS = ("1.0.0", "1.1.0")


# --------------------------------------------------------------- 1. PlayerAction
class PerturbMode(str, Enum):
    """Modos de perturbacion in silico expuestos como "cartas" al jugador."""

    SILENCE_FULL = "silence_full"  # perdida total de funcion simulada
    SILENCE_PARTIAL = "silence_partial"  # perdida parcial, usa intensity
    AMPLIFY = "amplify"  # ganancia de funcion simulada
    LIGAND = "ligand"  # modulador externo; target via ChEMBL
    OPTOGENETIC = "optogenetic"  # opsina + luz externa (fibra/LED)
    MECHANO_BIOLUMINESCENT = "mechano_bioluminescent"  # luz interna por estres mecanico
    ENDOCRINE = "endocrine"  # modulador sistemico con retardo de k turnos


OPTICAL_MODES = frozenset({PerturbMode.OPTOGENETIC, PerturbMode.MECHANO_BIOLUMINESCENT})
# modos que NO actuan sobre un gen concreto sino sobre el estado fisiologico global
SYSTEMIC_MODES = frozenset({PerturbMode.ENDOCRINE})


class EndocrineParams(BaseModel):
    """Modulador endocrino. El retardo es el parametro interesante: un eje que
    corrige con k turnos de desfase sobrepasa el objetivo y oscila."""

    hormone: Literal["cortisol", "insulin", "t3"]
    level: float = Field(1.0, gt=0.0, le=1.0)
    delay_turns: int | None = Field(
        default=None,
        ge=0,
        le=12,
        description="None = retardo por defecto de la hormona (cortisol 2, insulina 1, T3 4)",
    )


class OpticalParams(BaseModel):
    """Parametros fisicos de la modalidad optica/mecanica.

    Los rangos no son decorativos: acotan el espacio donde el motor de
    fotobiologia es valido. Fuera de 350-750 nm no hay tabla optica de tejido;
    por encima de 500 mW se entra en ablacion termica, que no esta modelada.
    """

    opsin: Literal["chr2_h134r", "chrimson", "nphr_580"] = "chr2_h134r"
    wavelength_nm: float = Field(470.0, ge=350.0, le=750.0, description="470 ChR2, 580 inhibicion, 625 Chrimson")
    power_mw: float = Field(0.0, ge=0.0, le=500.0, description="potencia en la punta de fibra")
    pulse_hz: float = Field(0.0, ge=0.0, le=1000.0, description="0 = continuo")
    duty_cycle: float = Field(1.0, ge=0.0, le=1.0)
    tissue_depth_mm: float = Field(0.0, ge=0.0, le=20.0)
    mechano_shear_stress: float = Field(0.0, ge=0.0, le=200.0, description="dyn/cm^2")
    luciferin_conc: float = Field(0.0, ge=0.0, le=1000.0, description="uM")
    duration_s: float = Field(1.0, gt=0.0, le=60.0, description="ventana de estimulo del turno")

    # cuantizacion para la memoizacion: la fisica es continua, la cache no puede
    # serlo. Los pasos son mas finos que la resolucion que el jugador percibe,
    # asi que no se nota, y el hit rate pasa de ~0% a util.
    _QUANT = {
        "wavelength_nm": 5.0,
        "power_mw": 0.1,
        "pulse_hz": 0.5,
        "duty_cycle": 0.01,
        "tissue_depth_mm": 0.05,
        "mechano_shear_stress": 0.5,
        "luciferin_conc": 5.0,
        "duration_s": 0.05,
    }

    def cache_key(self) -> tuple:
        """Clave discretizada y hashable para lru_cache."""
        vals = [self.opsin]
        for name, step in self._QUANT.items():
            vals.append(round(getattr(self, name) / step) * step)
        return tuple(vals)


class Perturbation(BaseModel):
    gene_symbol: str = Field(pattern=r"^[A-Z0-9\-\.]{1,20}$")
    ensembl_id: str | None = Field(default=None, pattern=r"^ENSG\d{11}$")
    mode: PerturbMode
    intensity: float = Field(1.0, ge=0.0, le=1.0, description="fraccion de efecto aplicada")
    chembl_id: str | None = Field(default=None, pattern=r"^CHEMBL\d+$")
    optics: OpticalParams | None = Field(
        default=None,
        description="obligatorio en modos opticos; el gen es el que cuelga del promotor",
    )
    endocrine: EndocrineParams | None = Field(
        default=None,
        description="obligatorio en mode=endocrine; el gen es el receptor diana",
    )

    @model_validator(mode="after")
    def _coherence(self):
        if self.mode is PerturbMode.SILENCE_FULL:
            self.intensity = 1.0
        if self.mode is PerturbMode.LIGAND and not self.chembl_id:
            raise ValueError("mode=ligand requiere chembl_id")

        if self.mode in OPTICAL_MODES:
            if self.optics is None:
                raise ValueError(f"mode={self.mode.value} requiere optics")
            o = self.optics
            if self.mode is PerturbMode.OPTOGENETIC and o.power_mw <= 0.0:
                raise ValueError("mode=optogenetic requiere power_mw > 0")
            if self.mode is PerturbMode.MECHANO_BIOLUMINESCENT:
                # sin laser por definicion: la luz la genera el propio tejido
                if o.luciferin_conc <= 0.0 or o.mechano_shear_stress <= 0.0:
                    raise ValueError(
                        "mode=mechano_bioluminescent requiere luciferin_conc > 0 y mechano_shear_stress > 0"
                    )
            if o.pulse_hz > 0.0 and o.duty_cycle <= 0.0:
                raise ValueError("duty_cycle = 0 con pulse_hz > 0 no entrega luz")
        elif self.optics is not None:
            raise ValueError(f"mode={self.mode.value} no admite optics")

        if self.mode in SYSTEMIC_MODES:
            if self.endocrine is None:
                raise ValueError(f"mode={self.mode.value} requiere endocrine")
        elif self.endocrine is not None:
            raise ValueError(f"mode={self.mode.value} no admite endocrine")
        return self


class CellContext(BaseModel):
    cell_type: str = Field(description="termino Cell Ontology, p.ej. CL:0000236")
    tissue: str | None = Field(default=None, description="UBERON")
    disease: str | None = Field(default=None, description="MONDO")
    organism: Literal["homo_sapiens", "mus_musculus"] = "homo_sapiens"
    baseline_id: str = Field(description="id del perfil de referencia en el atlas del servidor")
    # Metadato del cultivo. Se registra en el estado y en el parquet SIN efecto en
    # la dinamica: no hay constante de inhibicion por contacto calibrada todavia.
    cell_density: float = Field(0.5, gt=0.0, le=1.0, description="confluencia, fraccion en (0, 1]")


class PlayerAction(BaseModel):
    """Lo que el jugador manipula en un turno. Es el unico input del solver."""

    schema_version: Literal["1.0.0", "1.1.0"] = SCHEMA_VERSION
    action_id: UUID = Field(default_factory=uuid4)
    session_id: UUID
    player_id: str = Field(min_length=1, max_length=128, description="seudonimo estable; nunca PII")
    # 1..10_000: turn=0 rompia la continuidad del estado sin avisar y un turno
    # >= 32_768 desbordaba la columna int16 turns_used (error 500)
    turn: int = Field(ge=1, le=10_000)
    context: CellContext
    # "rest": turno de descanso, sin perturbaciones (lista vacia). Avanza la
    # fisiologia y suma idle_turns. No se llama `mode` porque ese nombre queda
    # para el origen del cliente (playtest), que es ortogonal: un probador
    # tambien descansa.
    turn_kind: Literal["action", "rest"] = "action"
    # Segundos fisiologicos que dura el turno. Las tasas estan calibradas a 1 s;
    # 1.0 reproduce main bit a bit. La cota superior es de computo (subpasos de
    # 1 s), no fisica.
    turn_duration_s: float = Field(1.0, gt=0.0, le=3600.0)
    # 1 = efecto simple; 2-3 = combinatorio (requisito para medir epistasis).
    # Vacia solo en turn_kind="rest".
    perturbations: list[Perturbation] = Field(default_factory=list, max_length=3)
    horizon_steps: int = Field(12, ge=1, le=128, description="pasos proyectados por el forecaster")
    n_samples: int = Field(8, ge=4, le=32, description="muestras estocasticas, para SNR")
    rng_seed: int = Field(ge=0, lt=2**32)
    client_version: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _unique_targets(self):
        if self.turn_kind == "rest" and self.perturbations:
            raise ValueError("turn_kind=rest no admite perturbaciones")
        if self.turn_kind == "action" and not self.perturbations:
            raise ValueError("un turno de accion necesita al menos una perturbacion; para descansar usa turn_kind=rest")
        # El estimulo optico ocurre DENTRO del turno: una ventana de 10 s en un
        # turno de 1 s es fisicamente incoherente (la carga de 10 s entraria en el
        # primer subpaso de 1 s). Se rechaza; para estimular mas tiempo, alarga el
        # turno con turn_duration_s.
        for p in self.perturbations:
            if p.optics is not None and p.optics.duration_s > self.turn_duration_s:
                raise ValueError(
                    f"{p.gene_symbol}: optics.duration_s={p.optics.duration_s:g} s supera "
                    f"turn_duration_s={self.turn_duration_s:g} s"
                )
        genes = [p.gene_symbol for p in self.perturbations]
        if len(genes) != len(set(genes)):
            raise ValueError("gen repetido en perturbations")
        # una dosis por hormona y turno: con genes inventados se podian apilar
        # tres dosis de cortisol en el mismo turno
        hormones = [p.endocrine.hormone for p in self.perturbations if p.endocrine is not None]
        if len(hormones) != len(set(hormones)):
            raise ValueError("hormona repetida en el mismo turno: una dosis por hormona y turno")
        return self

    def combo_key(self) -> str:
        """Clave canonica independiente del orden: base de dedup y de split sin fuga.

        turn_duration_s entra SOLO si no es 1.0: con otra duracion la fisiologia
        (y por tanto el residual atenuado) cambia, es otro experimento. Con 1.0 la
        clave es la de siempre y ninguna fila historica cambia de split."""
        if self.turn_kind == "rest":
            return "rest" if self.turn_duration_s == 1.0 else f"rest@dt{self.turn_duration_s:g}"
        parts = []
        for p in self.perturbations:
            tag = f"{p.gene_symbol}:{p.mode.value}:{p.intensity:.2f}"
            if p.endocrine is not None:
                e = p.endocrine
                tag += f"|{e.hormone}:{e.level:.2f}:k{e.delay_turns if e.delay_turns is not None else -1}"
            if p.optics is not None:
                # la fisica entra en la clave: dos protocolos opticos distintos sobre
                # el mismo gen son experimentos distintos, no replicas
                o = p.optics
                tag += (
                    f"|{o.opsin}:{o.wavelength_nm:.0f}:{o.power_mw:.2f}"
                    f":{o.pulse_hz:.1f}:{o.duty_cycle:.2f}:{o.tissue_depth_mm:.2f}"
                    f":{o.mechano_shear_stress:.1f}:{o.luciferin_conc:.0f}"
                )
            parts.append(tag)
        key = "+".join(sorted(parts))
        return key if self.turn_duration_s == 1.0 else f"{key}@dt{self.turn_duration_s:g}"


# ------------------------------------------------------ 2. SimulationState
class GeneResidual(BaseModel):
    """Una fila por gen en el top-K residual. El residual es la senal de interes:
    lo que el modelo combinatorio hace y la suma de efectos simples no explica."""

    gene_symbol: str
    delta_combo: float  # delta observado del combo (log-fold)
    delta_additive: float  # suma de deltas de los efectos simples = hipotesis nula
    residual: float  # delta_combo - delta_additive
    robust_z: float  # (r - median) / (1.4826 * MAD) sobre el vector completo
    snr: float = Field(ge=0, description="|mean(r)| / sd(r) sobre n_samples")
    network_degree: float = Field(ge=0, le=1, description="grado normalizado en la subred PPI")
    embed_cluster: int = Field(ge=0, description="cluster del embedding de secuencia -> 'elemento' del boss")


class PPIEdge(BaseModel):
    a: str
    b: str
    network_score: float = Field(ge=0, le=1, description="score combinado STRING / 1000")
    embed_cosine: float | None = Field(default=None, ge=-1, le=1, description="prior para pares sin evidencia")


class Forecast(BaseModel):
    """Serie pluricelular proyectada, con cuantiles. Un objeto por observable."""

    series_id: str = Field(description="p.ej. viability, prolif_score, frac_CL:0000236")
    history: list[float] = Field(min_length=8)
    quantile_levels: list[float] = Field(default=[0.1, 0.5, 0.9])
    quantiles: list[list[float]] = Field(description="matriz [horizon][len(quantile_levels)]")
    critical_threshold: float = Field(description="umbral de colapso o explosion del observable")
    threshold_direction: Literal["above", "below"] = "below"
    absorbing: bool = Field(
        True,
        description=(
            "True: cruzar el umbral es irreversible (muerte celular, apoptosis) -> el riesgo "
            "es max_t p_t. False: el observable puede recuperarse (score de anomalia que "
            "revierte a la media) -> el riesgo es p en el horizonte, o sea NO recuperarse."
        ),
    )

    @model_validator(mode="after")
    def _shape(self):
        if self.quantile_levels != sorted(self.quantile_levels):
            raise ValueError("quantile_levels deben ir ordenados")
        if any(len(row) != len(self.quantile_levels) for row in self.quantiles):
            raise ValueError("quantiles mal formados: ancho != len(quantile_levels)")
        return self

    def median_idx(self) -> int:
        return min(range(len(self.quantile_levels)), key=lambda i: abs(self.quantile_levels[i] - 0.5))


class OpticsReadout(BaseModel):
    """Resumen fisico del estimulo optico, para HUD y para el parquet.
    Opcional: un payload 1.0.0 sin optica sigue validando."""

    modality: Literal["optogenetic", "mechano_bioluminescent"]
    opsin: str
    wavelength_nm: float
    irradiance_eff_mw_mm2: float = Field(ge=0, description="externa, ya atenuada por el tejido")
    irradiance_total_mw_mm2: float = Field(ge=0, description="externa + bioluminiscente")
    spectral_efficiency: float = Field(ge=0, le=1)
    peak_current_pa: float
    charge_transfer_pc: float = Field(ge=0)
    delta_vm_mv: float = Field(description="signo conservado: negativo = hiperpolariza")
    spike_threshold_crossed: bool
    peak_open_fraction: float = Field(ge=0, le=1)
    desens_fraction: float = Field(ge=0, le=1)
    phototoxicity: float = Field(ge=0, le=1)
    thermal_delta_k: float = Field(ge=0)
    activation_drive: float = Field(ge=0, le=1, description="dosis equivalente que consume el motor")
    bl_irradiance_mw_mm2: float | None = Field(default=None, ge=0)
    bl_activates_opsin: bool | None = None
    bl_deficit_log10: float | None = Field(
        default=None, description="ordenes de magnitud que faltan para activar la opsina"
    )


class PhysiologyReadout(BaseModel):
    """Estado de la capa fisiologica tras resolver el turno."""

    atp_initial: float = Field(ge=0, le=1)
    atp_final: float = Field(ge=0, le=1)
    atp_synthesized: float = Field(ge=0)
    synthesis_gain: float = Field(0.0, ge=0, le=1, description="ganancia del control de sintesis")
    cost_ionic: float = Field(ge=0, description="ATP gastado en reequilibrar la carga ionica")
    cost_synthesis: float = Field(ge=0, description="ATP gastado en sintesis proteica")
    cost_detox: float = Field(ge=0, description="ATP gastado en bombeo de detoxificacion")
    toxic_load_initial: float = Field(ge=0, le=1)
    toxic_load_final: float = Field(ge=0, le=1)
    detox_rate: float = Field(ge=0)
    mito_capacity: float = Field(ge=0, description="derivada de los genes MT-* del Source")
    antiox_capacity: float = Field(ge=0, description="derivada de GSTM1/NQO1/SOD2")
    hormone_modifier: float = Field(
        gt=0,
        description=(
            "CON PERDIDA, solo HUD: se cancela para el cortisol (1.25*0.80 -> 1.0). "
            "Para entrenar usa los tres ejes y los gains mecanisticos."
        ),
    )
    cortisol_axis_mod: float = Field(0.0, ge=0, le=1, description="ocupacion del eje")
    insulin_axis_mod: float = Field(0.0, ge=0, le=1)
    thyroid_axis_mod: float = Field(0.0, ge=0, le=1)
    receptor_sensitivity: float = Field(1.0, ge=0, description="gain mecanistico del receptor")
    cost_gain: float = Field(1.0, ge=0, description="gain mecanistico sobre los costes")
    hormones_active: list[str] = Field(default_factory=list)
    hormones_pending: list[str] = Field(default_factory=list, description="aun en el retardo")
    cell_danger_response: bool = False
    homeostatic_collapse: bool = False
    transcriptional_attenuation: float = Field(1.0, ge=0, description="factor aplicado a la respuesta")
    energetic_strain: float = Field(0.0, ge=0, description="coste del turno / capacidad de sintesis")
    synthesis_capacity: float = Field(0.0, ge=0, description="equivalentes de pool por turno")
    cytokine_gain: float = Field(1.0, ge=0)
    survival_penalty: float = Field(0.0, ge=0, le=1)
    idle_turns: int = Field(0, ge=0, description="turnos de descanso consecutivos")
    cell_density: float = Field(0.5, gt=0, le=1, description="metadato, sin efecto en la dinamica")
    elapsed_s: float = Field(0.0, ge=0, description="tiempo fisiologico acumulado de la sesion")


class SamplingReadout(BaseModel):
    """De donde salieron las replicas. Decide si la fila puede entrar al dataset.

    `admits_clean` es la bandera que la puerta de admision obedece: ningun ajuste
    de configuracion la pone a True para un backend sintetico.
    """

    backend: str
    snr_provenance: Literal["empirical", "synthetic_smoke", "approximated"]
    # SOBRE QUE se mide el SNR, que no es lo mismo que de donde vienen las
    # replicas. En un combo es el residual r = delta(AB) - [delta(A)+delta(B)];
    # en una perturbacion simple ese residual es cero por construccion y se mide
    # la dispersion del propio delta. Las dos clases NO son comparables y no se
    # agregan juntas en un analisis (ver R12).
    snr_basis: Literal["residual_combo", "delta_simple"] = "residual_combo"
    admits_clean: bool
    n_replicates: int = Field(ge=1)
    snr_median: float = Field(ge=0)


class Provenance(BaseModel):
    cell_model: str = Field(description="repo@revision del modelo de perturbacion")
    embed_model: str = Field(description="repo@revision del modelo de secuencia")
    forecast_model: str = Field(description="repo@revision del forecaster")
    network_release: str = Field(description="version del snapshot PPI")
    compute_ms: int = Field(ge=0)
    deterministic: bool = Field(description="True si rng_seed fija la salida bit a bit")


class SimulationState(BaseModel):
    """Lo que el backend devuelve al cliente tras resolver un PlayerAction."""

    schema_version: Literal["1.0.0", "1.1.0"] = SCHEMA_VERSION
    action_id: UUID
    status: Literal["ok", "degraded", "failed"] = "ok"
    residual_degs: list[GeneResidual] = Field(default_factory=list, description="top-K ordenado por |robust_z|")
    ppi_subnetwork: list[PPIEdge] = Field(default_factory=list)
    forecasts: list[Forecast] = Field(default_factory=list)
    # escalares para HUD
    epistasis_index: float = Field(0.0, ge=0, description="norma del residual / norma aditiva")
    instability_index: float = Field(0.0, ge=0, le=1, description="prob. de cruzar el umbral critico")
    optics: OpticsReadout | None = Field(default=None, description="presente solo si el turno incluyo modalidad optica")
    physiology: PhysiologyReadout | None = Field(
        default=None, description="presente cuando el motor de homeostasis esta activo"
    )
    sampling: SamplingReadout | None = Field(default=None, description="procedencia de las replicas y del SNR")
    provenance: Provenance
    warnings: list[str] = Field(default_factory=list)
