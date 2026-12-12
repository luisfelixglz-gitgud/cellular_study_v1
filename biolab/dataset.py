"""Export de soluciones exitosas a .parquet, listo para reentrenamiento.

Decisiones de diseno:
- UNA fila por (action_id) = una jugada resuelta y validada. Las listas se guardan
  como columnas LIST<STRUCT> nativas de Arrow, no como JSON en string: asi un
  dataloader puede leer solo residual_top sin desempaquetar el resto.
- Particionado por dataset_split / cell_type / fecha. El split se calcula por
  HASH DE combo_key, no aleatorio: el mismo combo nunca cae en train y test a la
  vez (fuga clasica en datasets de perturbacion).
- Columnas de calidad obligatorias (snr_median, n_samples, deterministic,
  model_* de provenance): un dataset de reentrenamiento sin trazabilidad del
  generador es basura a los tres meses.
- outcome_label + reward separan "el jugador gano" de "el hallazgo es real":
  solo verified=True entra al conjunto de entrenamiento.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .boss import BossEncounter
from .config import load_settings
from .contracts import PlayerAction, SimulationState

# 2.1.0: los valores fisiologicos y opticos cambian respecto a 2.0.0 (balance
# cerrado de ATP/toxina, ChR2 exacto, suelo de atenuacion tras la sensibilidad,
# ganancias hormonales acotadas, fototoxicidad del combo por union). El esquema
# de columnas es el mismo; las filas de versiones distintas no se mezclan.
# 2.2.0 (PR A'): columnas turn_kind, turn_duration_s, cell_density, idle_turns y
# elapsed_s; filas de descanso y solo hormonales (rechazadas como
# "turno_solo_fisiologia"); combo_key con sufijo @dt solo si turn_duration_s != 1.
# Con turn_duration_s = 1.0 los valores numericos son los de 2.1.0 bit a bit.
# 2.3.0 (PR C): columna client_origin (science | playtest). Las filas de
# playtest se rechazan con "external_playtest" antes que cualquier otra regla y
# se escriben en BIOLAB_PLAYTEST_DATASET_DIR. Valores numericos iguales a 2.2.0.
# 2.4.0 (PR E): con turn_duration_s != 1 la carga ionica y la ROS se reparten
# sobre la ventana del estimulo; con 1.0 nada cambia. Peticiones con
# optics.duration_s > turn_duration_s pasan a 422.
# 2.5.0: la puerta exige n_samples >= MIN_SAMPLES_CLEAN (5; antes 4). Valores
# numericos iguales a 2.4.0; cambia solo que filas son is_clean (las de 4
# muestras pasan a "muestreo_insuficiente"). El contrato sigue aceptando 4..32.
DATASET_VERSION = "3.1.0"
# Replicas estocasticas minimas para admitir una fila (regla del proyecto: M >= 5
# a T=0.7). El contrato de entrada acepta 4 por compatibilidad: esas filas se
# guardan pero nunca son is_clean.
MIN_SAMPLES_CLEAN = 5
SPLITS = (("train", 0.80), ("val", 0.10), ("test", 0.10))

# ------------------------------------------------------------------ schema
# parametros que el jugador fijo; el resultado fisico va en las columnas opt_*/bl_*
_OPTICS_PARAMS = pa.struct(
    [
        ("opsin", pa.string()),
        ("wavelength_nm", pa.float32()),
        ("power_mw", pa.float32()),
        ("pulse_hz", pa.float32()),
        ("duty_cycle", pa.float32()),
        ("tissue_depth_mm", pa.float32()),
        ("mechano_shear_stress", pa.float32()),
        ("luciferin_conc", pa.float32()),
        ("duration_s", pa.float32()),
    ]
)

_PERTURBATION = pa.struct(
    [
        ("gene_symbol", pa.string()),
        ("ensembl_id", pa.string()),
        ("mode", pa.dictionary(pa.int8(), pa.string())),
        ("intensity", pa.float32()),
        ("chembl_id", pa.string()),
        ("optics", _OPTICS_PARAMS),
    ]
)

_RESIDUAL = pa.struct(
    [
        ("gene_symbol", pa.string()),
        ("delta_combo", pa.float32()),
        ("delta_additive", pa.float32()),
        ("residual", pa.float32()),
        ("robust_z", pa.float32()),
        ("snr", pa.float32()),
        ("network_degree", pa.float32()),
        ("embed_cluster", pa.int16()),
    ]
)

_FORECAST = pa.struct(
    [
        ("series_id", pa.string()),
        ("history", pa.list_(pa.float32())),
        ("quantile_levels", pa.list_(pa.float32())),
        ("quantiles", pa.list_(pa.list_(pa.float32()))),
        ("critical_threshold", pa.float32()),
        ("threshold_direction", pa.string()),
    ]
)

_BOSS = pa.struct(
    [
        ("name", pa.string()),
        ("hp", pa.int32()),
        ("attack", pa.int32()),
        ("defense", pa.int32()),
        ("speed", pa.int32()),
        ("phases", pa.int8()),
        ("element", pa.string()),
        ("core_gene", pa.string()),
        ("weak_point", pa.string()),
    ]
)

SOLUTION_SCHEMA = pa.schema(
    [
        # --- identidad y version
        pa.field("dataset_version", pa.string(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("action_id", pa.string(), nullable=False),
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("player_hash", pa.string(), nullable=False),  # sha256(player_id+salt), no el id
        pa.field("created_at", pa.timestamp("us", tz="UTC"), nullable=False),
        # --- entrada (X)
        pa.field("cell_type", pa.dictionary(pa.int16(), pa.string()), nullable=False),
        pa.field("tissue", pa.dictionary(pa.int16(), pa.string())),
        pa.field("disease", pa.dictionary(pa.int16(), pa.string())),
        pa.field("organism", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("baseline_id", pa.string(), nullable=False),
        pa.field("perturbations", pa.list_(_PERTURBATION), nullable=False),
        pa.field("combo_key", pa.string(), nullable=False),
        pa.field("combo_order", pa.int8(), nullable=False),
        pa.field("horizon_steps", pa.int16(), nullable=False),
        pa.field("n_samples", pa.int16(), nullable=False),
        pa.field("rng_seed", pa.uint32(), nullable=False),
        # --- salida (Y)
        pa.field("residual_top", pa.list_(_RESIDUAL), nullable=False),
        pa.field("forecasts", pa.list_(_FORECAST)),
        pa.field("epistasis_index", pa.float32(), nullable=False),
        pa.field("instability_index", pa.float32(), nullable=False),
        # --- etiqueta de juego / hallazgo
        pa.field("boss_triggered", pa.bool_(), nullable=False),
        pa.field("boss_reason", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("severity", pa.float32(), nullable=False),
        pa.field("boss", _BOSS),
        pa.field("outcome_label", pa.dictionary(pa.int8(), pa.string()), nullable=False),  # solved|partial|failed
        pa.field("reward", pa.float32(), nullable=False),
        pa.field("turns_used", pa.int16()),
        # --- fisica optica (nulas cuando el turno no fue optico; v1.1.0)
        pa.field("opt_modality", pa.dictionary(pa.int8(), pa.string())),
        pa.field("opt_opsin", pa.dictionary(pa.int8(), pa.string())),
        pa.field("opt_wavelength_nm", pa.float32()),
        pa.field("opt_irradiance_eff_mw_mm2", pa.float32()),
        pa.field("opt_irradiance_total_mw_mm2", pa.float32()),
        pa.field("opt_spectral_efficiency", pa.float32()),
        pa.field("opt_peak_current_pa", pa.float32()),
        pa.field("opt_charge_transfer_pc", pa.float32()),
        pa.field("opt_delta_vm_mv", pa.float32()),
        pa.field("opt_hyperpolarizing", pa.bool_()),
        pa.field("opt_spike_crossed", pa.bool_()),
        pa.field("opt_peak_open_fraction", pa.float32()),
        pa.field("opt_desens_fraction", pa.float32()),
        pa.field("opt_phototoxicity", pa.float32()),
        pa.field("opt_thermal_delta_k", pa.float32()),
        pa.field("opt_activation_drive", pa.float32()),
        pa.field("bl_irradiance_mw_mm2", pa.float32()),
        pa.field("bl_activates_opsin", pa.bool_()),
        pa.field("bl_deficit_log10", pa.float32()),
        # --- fisiologia de organismo vivo (nulas si el motor de homeostasis no corrio; v1.2.0)
        pa.field("atp_initial", pa.float32()),
        pa.field("atp_final", pa.float32()),
        pa.field("atp_synthesized", pa.float32()),
        pa.field("atp_cost_ionic", pa.float32()),
        pa.field("atp_cost_synthesis", pa.float32()),
        pa.field("atp_cost_detox", pa.float32()),
        pa.field("energetic_strain", pa.float32()),
        pa.field("synthesis_capacity", pa.float32()),
        pa.field("toxic_load_initial", pa.float32()),
        pa.field("toxic_load_final", pa.float32()),
        pa.field("detox_rate", pa.float32()),
        pa.field("mito_capacity", pa.float32()),
        pa.field("antiox_capacity", pa.float32()),
        pa.field("hormone_modifier", pa.float32()),  # CON PERDIDA: se cancela para cortisol
        # Ejes endocrinos DESACOPLADOS. hormone_modifier colapsa tres ejes en un
        # escalar y para el cortisol se cancela (1.25*0.80 -> 1.0): medido, la columna
        # marcaba 1.005 mientras el eje movia el ATP de 0.351 a 0.645. Un modelo
        # entrenado sobre ese escalar no veria el cortisol. Estas tres llevan la
        # ocupacion de cada eje por separado, mas los dos gains mecanisticos.
        pa.field("cortisol_axis_mod", pa.float32()),
        pa.field("insulin_axis_mod", pa.float32()),
        pa.field("thyroid_axis_mod", pa.float32()),
        pa.field("receptor_sensitivity", pa.float32()),
        pa.field("hormone_cost_gain", pa.float32()),
        pa.field("hormones_active", pa.list_(pa.dictionary(pa.int8(), pa.string()))),
        pa.field("hormones_pending", pa.list_(pa.dictionary(pa.int8(), pa.string()))),
        pa.field("cell_danger_response", pa.bool_()),
        pa.field("homeostatic_collapse", pa.bool_()),
        pa.field("transcriptional_attenuation", pa.float32()),
        pa.field("survival_penalty", pa.float32()),
        # --- tiempo y cultivo (v2.2.0). turn_kind/turn_duration_s/cell_density salen
        # de la accion y nunca son nulas; idle_turns/elapsed_s salen del estado.
        pa.field("turn_kind", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        # --- origen de la partida (v2.3.0): science | playtest
        pa.field("client_origin", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("turn_duration_s", pa.float32(), nullable=False),
        pa.field("cell_density", pa.float32(), nullable=False),  # metadato, sin efecto
        pa.field("idle_turns", pa.int16()),
        pa.field("elapsed_s", pa.float64()),
        # --- procedencia del muestreo (v2.0.0): de donde salio el SNR
        pa.field("inference_backend", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("snr_provenance", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        # SOBRE QUE se mide el SNR (v3.0.0): el residual del combo, o el propio
        # delta cuando la perturbacion es simple y el residual es cero por
        # construccion. Las dos clases NO se agregan juntas (R12).
        pa.field("snr_basis", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("admits_clean", pa.bool_(), nullable=False),
        pa.field("n_replicates", pa.int16(), nullable=False),
        # --- veredicto de la puerta, grabado en la propia fila
        pa.field("is_clean", pa.bool_(), nullable=False),
        pa.field("reject_reason", pa.dictionary(pa.int8(), pa.string())),
        # --- calidad y trazabilidad
        pa.field("snr_median", pa.float32(), nullable=False),
        pa.field("n_significant_genes", pa.int16(), nullable=False),
        pa.field("deterministic", pa.bool_(), nullable=False),
        pa.field("verified", pa.bool_(), nullable=False),  # replicado con otra semilla
        pa.field("verifier", pa.string()),
        pa.field("model_cell", pa.string(), nullable=False),
        pa.field("model_embed", pa.string(), nullable=False),
        pa.field("model_forecast", pa.string(), nullable=False),
        pa.field("network_release", pa.string(), nullable=False),
        pa.field("compute_ms", pa.int32()),
        # --- particion
        pa.field("dataset_split", pa.dictionary(pa.int8(), pa.string()), nullable=False),
        pa.field("partition_date", pa.date32(), nullable=False),
    ]
)


OPTICS_FIELDS: tuple[str, ...] = (
    "opt_modality",
    "opt_opsin",
    "opt_wavelength_nm",
    "opt_irradiance_eff_mw_mm2",
    "opt_irradiance_total_mw_mm2",
    "opt_spectral_efficiency",
    "opt_peak_current_pa",
    "opt_charge_transfer_pc",
    "opt_delta_vm_mv",
    "opt_hyperpolarizing",
    "opt_spike_crossed",
    "opt_peak_open_fraction",
    "opt_desens_fraction",
    "opt_phototoxicity",
    "opt_thermal_delta_k",
    "opt_activation_drive",
    "bl_irradiance_mw_mm2",
    "bl_activates_opsin",
    "bl_deficit_log10",
)


PHYSIOLOGY_FIELDS: tuple[str, ...] = (
    "atp_initial",
    "atp_final",
    "atp_synthesized",
    "atp_cost_ionic",
    "atp_cost_synthesis",
    "atp_cost_detox",
    "energetic_strain",
    "synthesis_capacity",
    "toxic_load_initial",
    "toxic_load_final",
    "detox_rate",
    "mito_capacity",
    "antiox_capacity",
    "hormone_modifier",
    "cortisol_axis_mod",
    "insulin_axis_mod",
    "thyroid_axis_mod",
    "receptor_sensitivity",
    "hormone_cost_gain",
    "hormones_active",
    "hormones_pending",
    "cell_danger_response",
    "homeostatic_collapse",
    "transcriptional_attenuation",
    "survival_penalty",
    "idle_turns",
    "elapsed_s",
)


def _physiology_columns(state: SimulationState) -> dict:
    """Aplana SimulationState.physiology. Misma regla que las opticas: si el motor
    no corrio, todas a None y el schema no cambia de forma."""
    f = state.physiology
    if f is None:
        return {k: None for k in PHYSIOLOGY_FIELDS}
    return {
        "atp_initial": f.atp_initial,
        "atp_final": f.atp_final,
        "atp_synthesized": f.atp_synthesized,
        "atp_cost_ionic": f.cost_ionic,
        "atp_cost_synthesis": f.cost_synthesis,
        "atp_cost_detox": f.cost_detox,
        "energetic_strain": f.energetic_strain,
        "synthesis_capacity": f.synthesis_capacity,
        "toxic_load_initial": f.toxic_load_initial,
        "toxic_load_final": f.toxic_load_final,
        "detox_rate": f.detox_rate,
        "mito_capacity": f.mito_capacity,
        "antiox_capacity": f.antiox_capacity,
        "hormone_modifier": f.hormone_modifier,
        "cortisol_axis_mod": f.cortisol_axis_mod,
        "insulin_axis_mod": f.insulin_axis_mod,
        "thyroid_axis_mod": f.thyroid_axis_mod,
        "receptor_sensitivity": f.receptor_sensitivity,
        "hormone_cost_gain": f.cost_gain,
        "hormones_active": list(f.hormones_active),
        "hormones_pending": list(f.hormones_pending),
        "cell_danger_response": f.cell_danger_response,
        "homeostatic_collapse": f.homeostatic_collapse,
        "transcriptional_attenuation": f.transcriptional_attenuation,
        "survival_penalty": f.survival_penalty,
        "idle_turns": f.idle_turns,
        "elapsed_s": f.elapsed_s,
    }


SAMPLING_FIELDS: tuple[str, ...] = (
    "inference_backend",
    "snr_provenance",
    "snr_basis",
    "admits_clean",
    "n_replicates",
)


def _sampling_columns(state: SimulationState) -> dict:
    """Procedencia del muestreo. NO es anulable: una fila sin saber de donde sale
    su SNR no se puede auditar, asi que la ausencia se codifica como el backend
    'unknown' con admits_clean=False, nunca como NULL."""
    s = state.sampling
    if s is None:
        return {
            "inference_backend": "unknown",
            "snr_provenance": "approximated",
            "snr_basis": "residual_combo",
            "admits_clean": False,
            "n_replicates": 1,
        }
    return {
        "inference_backend": s.backend,
        "snr_provenance": s.snr_provenance,
        "snr_basis": s.snr_basis,
        "admits_clean": s.admits_clean,
        "n_replicates": s.n_replicates,
    }


def _optics_columns(state: SimulationState) -> dict:
    """Aplana SimulationState.optics a las columnas opt_*/bl_*.
    Si el turno no fue optico, TODAS van a None: el schema no cambia de forma
    segun el contenido -- un parquet con esquema variable rompe los lectores
    que concatenan ficheros de particiones distintas."""
    o = state.optics
    if o is None:
        return {k: None for k in OPTICS_FIELDS}
    return {
        "opt_modality": o.modality,
        "opt_opsin": o.opsin,
        "opt_wavelength_nm": o.wavelength_nm,
        "opt_irradiance_eff_mw_mm2": o.irradiance_eff_mw_mm2,
        "opt_irradiance_total_mw_mm2": o.irradiance_total_mw_mm2,
        "opt_spectral_efficiency": o.spectral_efficiency,
        "opt_peak_current_pa": o.peak_current_pa,
        "opt_charge_transfer_pc": o.charge_transfer_pc,
        "opt_delta_vm_mv": o.delta_vm_mv,
        "opt_hyperpolarizing": bool(o.delta_vm_mv < 0.0),
        "opt_spike_crossed": o.spike_threshold_crossed,
        "opt_peak_open_fraction": o.peak_open_fraction,
        "opt_desens_fraction": o.desens_fraction,
        "opt_phototoxicity": o.phototoxicity,
        "opt_thermal_delta_k": o.thermal_delta_k,
        "opt_activation_drive": o.activation_drive,
        "bl_irradiance_mw_mm2": o.bl_irradiance_mw_mm2,
        "bl_activates_opsin": o.bl_activates_opsin,
        "bl_deficit_log10": o.bl_deficit_log10,
    }


def assign_split(combo_key: str, salt: str = "biolab-v1") -> str:
    """Split determinista por combo: evita fuga de la misma combinacion entre splits."""
    h = hashlib.sha256(f"{salt}:{combo_key}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u < acc:
            return name
    return SPLITS[-1][0]


def pseudonymize(player_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{player_id}".encode()).hexdigest()[:32]


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def build_row(
    action: PlayerAction,
    state: SimulationState,
    encounter: BossEncounter,
    *,
    outcome_label: str,
    reward: float,
    verified: bool,
    turns_used: int | None = None,
    verifier: str | None = None,
    player_salt: str = "rotate-me",
    client_origin: str = "science",
) -> dict:
    """Aplana una jugada resuelta a una fila del schema. No decide si se guarda."""
    if outcome_label not in {"solved", "partial", "failed"}:
        raise ValueError("outcome_label invalido")

    top = state.residual_degs[:5]
    row = {
        "dataset_version": DATASET_VERSION,
        "schema_version": state.schema_version,
        "action_id": str(action.action_id),
        "session_id": str(action.session_id),
        "player_hash": pseudonymize(action.player_id, player_salt),
        "created_at": datetime.now(UTC),
        "cell_type": action.context.cell_type,
        "tissue": action.context.tissue,
        "disease": action.context.disease,
        "organism": action.context.organism,
        "baseline_id": action.context.baseline_id,
        "perturbations": [
            {
                "gene_symbol": p.gene_symbol,
                "ensembl_id": p.ensembl_id,
                "mode": p.mode.value,
                "intensity": p.intensity,
                "chembl_id": p.chembl_id,
                "optics": None
                if p.optics is None
                else {
                    "opsin": p.optics.opsin,
                    "wavelength_nm": p.optics.wavelength_nm,
                    "power_mw": p.optics.power_mw,
                    "pulse_hz": p.optics.pulse_hz,
                    "duty_cycle": p.optics.duty_cycle,
                    "tissue_depth_mm": p.optics.tissue_depth_mm,
                    "mechano_shear_stress": p.optics.mechano_shear_stress,
                    "luciferin_conc": p.optics.luciferin_conc,
                    "duration_s": p.optics.duration_s,
                },
            }
            for p in action.perturbations
        ],
        "combo_key": action.combo_key(),
        "combo_order": len(action.perturbations),
        "turn_kind": action.turn_kind,
        "client_origin": client_origin,
        "turn_duration_s": action.turn_duration_s,
        "cell_density": action.context.cell_density,
        "horizon_steps": action.horizon_steps,
        "n_samples": action.n_samples,
        "rng_seed": action.rng_seed,
        "residual_top": [g.model_dump() for g in top],
        "forecasts": [f.model_dump() for f in state.forecasts],
        "epistasis_index": state.epistasis_index,
        "instability_index": state.instability_index,
        "boss_triggered": encounter.triggered,
        "boss_reason": encounter.reason,
        "severity": encounter.severity,
        "boss": None
        if encounter.boss is None
        else {
            "name": encounter.boss.name,
            "hp": encounter.boss.hp,
            "attack": encounter.boss.attack,
            "defense": encounter.boss.defense,
            "speed": encounter.boss.speed,
            "phases": encounter.boss.phases,
            "element": encounter.boss.element,
            "core_gene": encounter.boss.core_gene,
            "weak_point": encounter.boss.weak_point,
        },
        "outcome_label": outcome_label,
        "reward": float(reward),
        "turns_used": turns_used,
        "snr_median": _median([g.snr for g in state.residual_degs]),
        "n_significant_genes": encounter.epistasis.n_significant,
        "deterministic": state.provenance.deterministic,
        "verified": verified,
        "verifier": verifier,
        "model_cell": state.provenance.cell_model,
        "model_embed": state.provenance.embed_model,
        "model_forecast": state.provenance.forecast_model,
        "network_release": state.provenance.network_release,
        "compute_ms": state.provenance.compute_ms,
        "dataset_split": assign_split(action.combo_key()),
        "partition_date": date.today(),
    }
    row.update(_optics_columns(state))
    row.update(_physiology_columns(state))
    row.update(_sampling_columns(state))
    # El veredicto se graba en la propia fila: un parquet que dice por que cada
    # fila entro o no se audita sin volver a ejecutar la puerta, y la puerta puede
    # cambiar de version sin reescribir el historico.
    ok, why = is_clean(row)
    row["is_clean"] = ok
    row["reject_reason"] = None if ok else why
    return row


def is_clean(row: dict) -> tuple[bool, str]:
    """Reglas de admision al dataset de reentrenamiento. Explicitas y auditables.

    La PRIMERA regla es la del muestreo y no se puede desactivar: si las replicas
    no vienen de inferencia estocastica real, la fila no entra, pase lo que pase
    con el resto de criterios. Un surrogate determinista con la semilla movida un
    epsilon produce desviacion ~0 entre replicas y por tanto SNR enorme -- medido:
    snr_median = 100.0, el tope del estimador -- asi que cualquier puerta basada en
    umbral de SNR la dejaria pasar. El criterio tiene que ser la PROCEDENCIA, no el
    valor.
    """
    # REGLA CERO: una partida que no es de ciencia no entra, sea cual sea el
    # backend o la calidad de la jugada. Va antes que todo para que el motivo
    # registrado sea este y no otro.
    if row.get("client_origin", "science") != "science":
        return False, "external_playtest"
    # Va ANTES que la regla de muestreo: un turno sin perturbacion transcripcional
    # no muestrea nada, y etiquetarlo "muestreo_no_cientifico" ocultaria por que
    # se rechaza. Sigue siendo un rechazo duro: nunca entra al dataset.
    if row.get("turn_kind") == "rest" or (not row["residual_top"] and row.get("atp_final") is not None):
        return False, "turno_solo_fisiologia"
    if not row.get("admits_clean", False):
        prov = row.get("snr_provenance")
        if prov == "synthetic_smoke":
            return False, "synthetic_smoke_test"
        return False, "muestreo_no_cientifico"
    if row["outcome_label"] != "solved":
        return False, "no_resuelto"
    if not row["verified"]:
        return False, "no_replicado"
    if row["snr_median"] < 2.0:
        return False, "snr_bajo"
    if not row["residual_top"]:
        return False, "sin_residuales"
    if row["n_samples"] < MIN_SAMPLES_CLEAN:
        return False, "muestreo_insuficiente"
    # regla adicional v1.1.0, aplicable SOLO a filas opticas: una jugada cuyo
    # estimulo nunca alcanzo la opsina no es una solucion, es una sesion a
    # oscuras, y su residual es ruido del motor. Las filas no opticas pasan por
    # aqui sin cambio -> la puerta de admision anterior queda intacta.
    if row.get("opt_modality") is not None:
        if (row.get("opt_activation_drive") or 0.0) < 0.01:
            return False, "estimulo_optico_inefectivo"
        if (row.get("opt_phototoxicity") or 0.0) > 0.9:
            return False, "fototoxicidad_letal"
    # regla adicional v1.2.0, solo para filas con la capa fisiologica activa. Una
    # jugada que acabo en colapso homeostatico tiene la respuesta transcripcional
    # atenuada hasta el suelo: su residual mide el apagon, no la biologia de la
    # perturbacion. Las filas sin fisiologia pasan sin cambio.
    if row.get("atp_final") is not None:
        if row.get("homeostatic_collapse"):
            return False, "colapso_homeostatico"
        if (row.get("transcriptional_attenuation") or 1.0) < 0.25:
            return False, "respuesta_demasiado_atenuada"
    return True, "ok"


def write_solutions(
    rows: Iterable[dict],
    root: str | Path | None = None,
    *,
    filter_clean: bool = True,
    compression: str = "zstd",
) -> dict:
    """Escribe el dataset particionado. Devuelve un resumen con los rechazos.

    `root=None` usa BIOLAB_DATASET_DIR (o <repo>/data/solutions): sin rutas
    absolutas en el codigo. Con filter_clean=False se escriben TAMBIEN las filas
    rechazadas, con is_clean=False y su reject_reason, para poder inspeccionar la
    tuberia sin confundirlas nunca con datos de entrenamiento.
    """
    if root is None:
        root = load_settings().dataset_dir
    rows = list(rows)
    kept, rejected = [], {}
    for r in rows:
        # build_row ya grabo el veredicto; se reevalua solo si falta (filas
        # construidas a mano en tests)
        if "is_clean" not in r:
            ok, why = is_clean(r)
            r["is_clean"], r["reject_reason"] = ok, (None if ok else why)
        ok, why = bool(r["is_clean"]), (r.get("reject_reason") or "ok")
        if ok or not filter_clean:
            kept.append(r)
        if not ok:
            rejected[why] = rejected.get(why, 0) + 1

    if kept:
        table = pa.Table.from_pylist(kept, schema=SOLUTION_SCHEMA)
        pq.write_to_dataset(
            table,
            root_path=str(root),
            partition_cols=["dataset_split", "cell_type", "partition_date"],
            compression=compression,
            use_dictionary=True,
            existing_data_behavior="overwrite_or_ignore",
        )
    return {"in": len(rows), "written": len(kept), "rejected": rejected, "filtered": filter_clean}
