"""Puente entre el motor existente (game_backend/server.py) y el contrato v2.

Problema que resuelve: el endpoint /simulate_turn aplica UNA intervencion y
calcula anomaly_score = ||residual||. Esa norma mide MAGNITUD, no no-linealidad:
dispara igual con un efecto simple muy fuerte (aditivo, aburrido) que con una
interaccion real. Para medir epistasis hace falta el contrafactual:

    r = delta(A+B)  -  [ delta(A) + delta(B) ]

o sea N+1 inferencias por jugada combinatoria (N simples + 1 combo). Con el
motor cuantizado actual eso es barato y cacheable: delta(A) solo depende de
(cell_line, action_type, target, dosage), no del combo, asi que se memoiza y el
coste amortizado por turno tiende a 1 inferencia.

Uso:
    state, encounter = resolve_turn_v2(action_v2)
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from functools import lru_cache

import numpy as np

from biolab.boss import (
    BossEncounter,
    robust_z,
    score_epistasis,
    score_instability,
    trigger_boss_encounter,
)
from biolab.config import Settings
from biolab.contracts import (
    OPTICAL_MODES,
    SYSTEMIC_MODES,
    Forecast,
    GeneResidual,
    OpticsReadout,
    Perturbation,
    PerturbMode,
    PhysiologyReadout,
    Provenance,
    SamplingReadout,
    SimulationState,
)
from biolab.contracts import (
    PlayerAction as PlayerActionV2,
)
from biolab.homeostasis import (
    CYTOKINE_GENES,
    HORMONES,
    CellularHomeostasisEngine,
    HomeostasisResult,
    HomeostasisState,
    HormoneDose,
    ensure_physiology_genes,
)
from biolab.inference import (
    ReplicateSampler,
    get_sampler,
    replicate_snr,
)
from biolab.photobiology import PhotobiologyReadout, solve_photobiology
from game_backend.server import (  # motor existente, sin tocarlo
    PlayerAction as LegacyAction,
)
from game_backend.server import (
    QuantizedCellGemmaEngine,
    TimesFMProjector,
    load_basal_profile,
)

# el Source del repo no trae genes MT-*, antioxidantes ni receptores hormonales:
# se extiende una vez, de forma determinista, al importar. La ruta sale de la
# configuracion (BIOLAB_BASAL_PROFILES), no de una constante del server legado,
# para que en la nube apunte a donde toque sin tocar codigo.
_PHYSIOLOGY_GENES_ADDED = ensure_physiology_genes()

_ENGINE = QuantizedCellGemmaEngine()

_MODE_TO_LEGACY = {
    PerturbMode.SILENCE_FULL: "crispr_ko",
    PerturbMode.SILENCE_PARTIAL: "crispr_ko",
    PerturbMode.AMPLIFY: "perturbation",
    PerturbMode.LIGAND: "compound",
    # la luz entra al motor de expresion como ganancia de funcion sobre el gen
    # que cuelga del promotor dependiente de actividad
    PerturbMode.OPTOGENETIC: "perturbation",
    PerturbMode.MECHANO_BIOLUMINESCENT: "perturbation",
    # endocrine NO se traduce: no actua sobre un gen del motor de expresion, actua
    # sobre el estado fisiologico. Enviarlo al motor legado como si fuera una
    # perturbacion de ese receptor inventaria una respuesta transcripcional directa
    # que la hormona no tiene en este turno -- su efecto llega con k turnos de retardo.
}

# dosis legada equivalente a empuje optico maximo. El motor legado toma dosage
# en 0..100 y lo pasa por log1p, asi que la escala solo fija el rango util.
_OPTICAL_DOSE_SPAN = 30.0


def _stable_cluster(gene: str, k: int = 6) -> int:
    """Cluster estable entre procesos. hash() de Python esta salado por proceso
    (PYTHONHASHSEED), asi que usarlo hacia que el 'elemento' del boss cambiara
    al reiniciar el servidor: el mismo hallazgo daba bosses distintos y el
    dataset dejaba de ser reproducible. sha256 es determinista por definicion."""
    return int.from_bytes(hashlib.sha256(gene.encode()).digest()[:4], "big") % k


@lru_cache(maxsize=4096)
def _solve_optics_cached(modality: str, key: tuple) -> PhotobiologyReadout:
    """Fisica memoizada sobre la clave DISCRETIZADA de OpticalParams.

    Resolver la cinetica de 3 estados es ~10k pasos de Euler: no es gratis, y en
    una jugada combinatoria se evalua dos veces (la simple y la del combo) con
    parametros identicos. La clave viene de OpticalParams.cache_key(), que
    cuantiza lambda a 5 nm, potencia a 0.1 mW, etc. Sin cuantizar, un float
    continuo da 0% de aciertos y la cache solo gasta memoria."""
    opsin, lam, power, hz, duty, depth, shear, luc, dur = key
    return solve_photobiology(
        modality=modality,
        wavelength_nm=lam,
        power_mw=power,
        pulse_hz=hz,
        duty_cycle=duty,
        tissue_depth_mm=depth,
        mechano_shear_stress=shear,
        luciferin_conc=luc,
        opsin_name=opsin,
        duration_s=dur,
    )


def solve_optics(p: Perturbation) -> PhotobiologyReadout:
    """Fisica de una perturbacion optica. Entrada al motor de fotobiologia."""
    if p.optics is None:
        raise ValueError("perturbacion sin optics")
    return _solve_optics_cached(p.mode.value, p.optics.cache_key())


def _surrogate_delta(cell_line: str, parts: list[tuple[str, str, float]]) -> dict[str, float]:
    """Delta determinista del motor legado. Es lo que el sampler envuelve: en modo
    smoke lo llama M veces con la semilla movida un epsilon; en modo cientifico no
    se usa en absoluto."""
    if len(parts) == 1:
        a, t, d = parts[0]
        return dict(_delta_single(cell_line, a, t, d))
    return _delta_combo(cell_line, parts)


def build_sampler(settings: Settings | None = None) -> ReplicateSampler:
    """Un sampler por configuracion. No se memoiza sobre el entorno: los tests
    cambian variables y una cache lo haria mentir."""
    return get_sampler(_surrogate_delta, settings)


@lru_cache(maxsize=64)
def _homeostasis_engine(cell_line: str) -> CellularHomeostasisEngine:
    """Un motor por linea celular: las capacidades mitocondrial y antioxidante se
    derivan del perfil basal, que no cambia dentro de una partida."""
    return CellularHomeostasisEngine(load_basal_profile(cell_line))


def _hormone_doses(action: PlayerActionV2) -> list[HormoneDose]:
    out: list[HormoneDose] = []
    for p in action.perturbations:
        if p.mode in SYSTEMIC_MODES and p.endocrine is not None:
            e = p.endocrine
            delay = e.delay_turns if e.delay_turns is not None else HORMONES[e.hormone].default_delay_turns
            out.append(HormoneDose(hormone=e.hormone, level=e.level, applied_turn=action.turn, delay_turns=delay))
    return out


def _chemical_burden(action: PlayerActionV2) -> float:
    """Carga quimica del turno: solo los moduladores con compuesto real. Un
    silenciamiento genetico no aporta xenobiotico que detoxificar."""
    return float(sum(p.intensity for p in action.perturbations if p.mode is PerturbMode.LIGAND))


def _legacy_parts(action: PlayerActionV2) -> tuple[list[tuple[str, str, float]], dict[str, PhotobiologyReadout]]:
    """Traduce cada perturbacion a (action_type, target, dosage) para el motor
    legado. En las opticas la dosis NO la elige el jugador: la calcula la fisica.

        dosage = _OPTICAL_DOSE_SPAN * activation_drive * intensity

    activation_drive es la densidad de carga saturante, asi que duplicar la
    potencia NO duplica la dosis: ahi esta la fuente fisica de epistasis con un
    farmaco que mueva la excitabilidad -- dos efectos que se suman en el papel y
    no en la membrana."""
    parts: list[tuple[str, str, float]] = []
    readouts: dict[str, PhotobiologyReadout] = {}
    for p in action.perturbations:
        if p.mode in SYSTEMIC_MODES:
            continue  # su efecto entra por la capa fisiologica, no por aqui
        if p.mode in OPTICAL_MODES:
            ro = solve_optics(p)
            readouts[p.gene_symbol] = ro
            dose = _OPTICAL_DOSE_SPAN * ro.activation_drive * p.intensity
            # opsina inhibitoria: el empuje apaga el promotor, no lo enciende
            action_type = "stabilizer" if ro.response.is_hyperpolarizing else _MODE_TO_LEGACY[p.mode]
            parts.append((action_type, p.gene_symbol, dose))
        else:
            parts.append((_MODE_TO_LEGACY[p.mode], p.gene_symbol, p.intensity * 10.0))
    return parts, readouts


def combine_phototoxicity(indices: Iterable[float]) -> float:
    """Fototoxicidad del combo como union probabilistica, 1 - prod(1 - p_i).

    Antes era el MAXIMO de los brazos, mientras la carga ionica del combo era la
    SUMA: con dos brazos opticos el combo recibia menos ROS que la suma de los
    simples y eso fabricaba epistasis negativa. La union nunca baja del maximo,
    se parece a la suma con dosis pequenas y no sale de [0, 1]; la suma con tope
    ya saturaba con dos brazos tipicos (0.62 + 0.62 -> 1.0).
    Cada p se recorta a [0, 1] y un valor no finito lanza ValueError: con NaN el
    maximo daba un resultado distinto segun el orden de los brazos.
    """
    survive = 1.0
    for p in indices:
        p = float(p)
        if not math.isfinite(p):
            raise ValueError(f"indice de fototoxicidad no finito: {p}")
        survive *= 1.0 - min(1.0, max(0.0, p))
    return 1.0 - survive


def photo_stress_gain(readouts: dict[str, PhotobiologyReadout]) -> float:
    """Ganancia de estres por fototoxicidad, aplicada por IGUAL al efecto simple
    y al combo. Si se aplicara solo al combo, inventaria epistasis donde no la
    hay: el residual mediria el artefacto del acoplamiento, no biologia."""
    if not readouts:
        return 1.0
    tox = max(r.response.phototoxicity_index for r in readouts.values())
    return 1.0 + tox


@lru_cache(maxsize=8192)
def _delta_single(cell_line: str, action_type: str, target: str, dosage: float) -> tuple[tuple[str, float], ...]:
    """delta de un efecto simple frente al basal. Memoizado: es la pieza reutilizable."""
    basal = load_basal_profile(cell_line)
    legacy = LegacyAction(
        session_id="internal", cell_line=cell_line, action_type=action_type, target=target, dosage=dosage
    )
    pred = _ENGINE.infer(basal, legacy)
    return tuple((g, pred[g] - basal[g]) for g in basal)


def _delta_combo(cell_line: str, parts: list[tuple[str, str, float]]) -> dict[str, float]:
    """delta del combo. El motor actual es de un solo target, asi que se compone
    en el espacio LATENTE aplicando las intervenciones en secuencia sobre el
    perfil ya perturbado -> la composicion secuencial introduce la no linealidad
    (saturacion por clip en 0 + tanh del latente). Sustituir por una pasada
    multi-target real cuando el checkpoint lo soporte."""
    basal = load_basal_profile(cell_line)
    profile = dict(basal)
    for action_type, target, dosage in parts:
        legacy = LegacyAction(
            session_id="internal", cell_line=cell_line, action_type=action_type, target=target, dosage=dosage
        )
        profile = _ENGINE.infer(profile, legacy)
    return {g: profile[g] - basal[g] for g in basal}


def _apply_physiology(delta: dict[str, float], res: HomeostasisResult) -> dict[str, float]:
    """Atenua la respuesta transcripcional y amplifica citocinas si hay respuesta
    de peligro celular. Se aplica a UN brazo con SU propio estado energetico."""
    out = {g: v * res.transcriptional_attenuation for g, v in delta.items()}
    if res.cytokine_gain != 1.0:
        for g in CYTOKINE_GENES:
            if g in out:
                out[g] *= res.cytokine_gain
    return out


def _arm_step(
    engine: CellularHomeostasisEngine,
    state: HomeostasisState,
    delta: dict[str, float],
    charge: float,
    phototox: float,
    chem: float,
    doses: list[HormoneDose],
    action: PlayerActionV2,
    stimulus_s: float | None = None,
) -> HomeostasisResult:
    """Un turno de homeostasis para un brazo, desde el estado comun de partida.
    Todos los brazos viven la MISMA duracion de turno: si no, el residual mediria
    la diferencia de tiempo y no la epistasis. `stimulus_s` es la ventana optica
    del brazo (None si no es optico)."""
    return engine.step(
        state,
        residual_magnitude=float(sum(abs(v) for v in delta.values())),
        charge_transfer_pc=charge,
        phototoxicity=phototox,
        chemical_burden=chem,
        new_doses=doses,
        turn_duration_s=action.turn_duration_s,
        stimulus_duration_s=stimulus_s,
        cell_density=action.context.cell_density,
    )


def physiology_only_step(action: PlayerActionV2, state: HomeostasisState | None = None) -> HomeostasisResult:
    """Turno sin perturbacion transcripcional: descanso (turn_kind=rest) o solo
    dosis hormonales. Avanza la fisiologia sin residual ni muestreo, asi que no
    necesita backend de inferencia y no puede caer a ninguno.

    Solo el descanso suma idle_turns; un turno solo hormonal lo pone a 0 porque
    la dosis ES un estimulo, aunque no tenga efecto transcripcional directo."""
    engine = _homeostasis_engine(action.context.baseline_id)
    state0 = state if state is not None else HomeostasisState(turn=max(0, action.turn - 1))
    return engine.step(
        state0,
        residual_magnitude=0.0,
        new_doses=_hormone_doses(action),
        turn_duration_s=action.turn_duration_s,
        rest=action.turn_kind == "rest",
        cell_density=action.context.cell_density,
    )


def residuals_from_legacy(
    action: PlayerActionV2,
    top_k: int = 64,
    *,
    state: HomeostasisState | None = None,
    with_physiology: bool = True,
    sampler: ReplicateSampler | None = None,
) -> tuple[list[GeneResidual], HomeostasisResult | None, ReplicateSampler]:
    """Residual r = delta(combo) - sum delta(simples) sobre M REPLICAS.

    Dos cosas pasan aqui y conviene no confundirlas.

    (1) EPISTASIS, en la media de las replicas. Cada brazo se evalua desde el
        MISMO estado homeostatico de partida pero paga SU propio coste (carga
        ionica, sintesis, carga quimica), asi que recibe su propia atenuacion:

            r = delta(AB)*aten(AB) - [delta(A)*aten(A) + delta(B)*aten(B)]

        deja de ser cero incluso con un motor de expresion aditivo. Es competencia
        por recurso compartido, un mecanismo real, no un artefacto.

    (2) SNR, en la dispersion ENTRE replicas. snr_g = |mean_m r_g| / sd_m r_g.
        De donde salgan esas replicas decide si la fila puede entrar al dataset:
        solo el modo cientifico lo permite (sampler.admits_clean).

    La fisiologia se resuelve UNA vez sobre la media y no por replica: su estado
    depende de Sum|delta|, que entre replicas varia poco, y hacerlo M veces
    multiplicaria el coste sin cambiar la atenuacion de forma apreciable. Queda
    anotado porque es una aproximacion deliberada, no un descuido.
    """
    cell_line = action.context.baseline_id
    parts, readouts = _legacy_parts(action)
    if not parts:
        raise ValueError("la accion no contiene ninguna perturbacion con efecto transcripcional")

    smp = sampler if sampler is not None else build_sampler()
    m = max(2, action.n_samples) if smp.admits_clean else action.n_samples

    engine = _homeostasis_engine(cell_line)
    state0 = state if state is not None else HomeostasisState(turn=max(0, action.turn - 1))
    doses = _hormone_doses(action)
    active = [p for p in action.perturbations if p.mode not in SYSTEMIC_MODES]

    # --- M replicas por brazo. Mismo rng_seed base -> reproducible.
    single_sets = [
        smp.sample_delta(cell_line, [part], n_samples=m, rng_seed=action.rng_seed + 1000 * i)
        for i, part in enumerate(parts)
    ]
    combo_set = smp.sample_delta(cell_line, parts, n_samples=m, rng_seed=action.rng_seed) if len(parts) > 1 else None

    genes = list(single_sets[0].deltas[0])

    # --- fisiologia por brazo, sobre la media de las replicas
    arm_atten: list[float] = []
    arm_results: list[HomeostasisResult] = []
    for rs, pert in zip(single_sets, active, strict=True):
        mean = rs.mean()
        if with_physiology:
            ro = readouts.get(pert.gene_symbol)
            res = _arm_step(
                engine,
                state0,
                mean,
                charge=abs(ro.response.charge_transfer_pc) if ro else 0.0,
                phototox=ro.response.phototoxicity_index if ro else 0.0,
                chem=pert.intensity if pert.mode is PerturbMode.LIGAND else 0.0,
                doses=doses,
                action=action,
                stimulus_s=pert.optics.duration_s if pert.optics is not None else None,
            )
            arm_results.append(res)
            arm_atten.append(res.transcriptional_attenuation)
        else:
            arm_atten.append(1.0)

    combo_result: HomeostasisResult | None = None
    combo_atten = 1.0
    if with_physiology:
        combo_mean = combo_set.mean() if combo_set is not None else None
        combo_result = _arm_step(
            engine,
            state0,
            combo_mean if combo_mean is not None else single_sets[0].mean(),
            charge=float(sum(abs(r.response.charge_transfer_pc) for r in readouts.values())),
            phototox=combine_phototoxicity(r.response.phototoxicity_index for r in readouts.values()),
            chem=_chemical_burden(action),
            doses=doses,
            action=action,
            # Aproximacion declarada: con brazos opticos de ventanas distintas, la
            # carga sumada se reparte sobre la MAS LARGA. Exacto si comparten ventana.
            stimulus_s=max((p.optics.duration_s for p in action.perturbations if p.optics is not None), default=None),
        )
        combo_atten = combo_result.transcriptional_attenuation

    def _mod(delta: Mapping[str, float], res: HomeostasisResult | None, atten: float) -> dict[str, float]:
        out = {g: delta[g] * atten for g in genes}
        if res is not None and res.cytokine_gain != 1.0:
            for g in CYTOKINE_GENES:
                if g in out:
                    out[g] *= res.cytokine_gain
        return out

    # --- residual por replica: la dispersion de ESTO es el SNR en un combo.
    # En una perturbacion SIMPLE el residual es cero por construccion (no hay
    # combo que restar), asi que la dispersion que importa es la del PROPIO
    # delta: se guardan las dos matrices y mas abajo se elige. Ver R12 en
    # RISK_ASSESSMENT_AND_MITIGATION.md.
    resid_matrix = np.empty((m, len(genes)), dtype=float)
    delta_matrix = np.empty((m, len(genes)), dtype=float)
    add_mean = np.zeros(len(genes))
    combo_mean_vec = np.zeros(len(genes))
    gain = 1.0 if with_physiology else photo_stress_gain(readouts)
    for k in range(m):
        add_k = np.zeros(len(genes))
        for rs, res, atten in zip(single_sets, arm_results or [None] * len(single_sets), arm_atten, strict=True):
            d = _mod(rs.deltas[k], res, atten)
            add_k += np.array([d[g] for g in genes]) * gain
        if combo_set is not None:
            c = _mod(combo_set.deltas[k], combo_result, combo_atten)
            combo_k = np.array([c[g] for g in genes]) * gain
        else:
            combo_k = add_k
        resid_matrix[k] = combo_k - add_k
        delta_matrix[k] = combo_k
        add_mean += add_k / m
        combo_mean_vec += combo_k / m

    r = resid_matrix.mean(axis=0)
    # R12: en perturbacion simple `combo_k = add_k`, asi que resid_matrix es
    # identicamente cero en TODAS las replicas. z=0 es exacto, no una
    # degeneracion, pero el SNR del residual seria 0/0 -> 0 para todos los genes,
    # y la fila se rechazaria siempre por "snr_bajo". La cantidad con dispersion
    # real en ese caso es el delta.
    if combo_set is None:
        z = np.zeros_like(r)
        snr_matrix = delta_matrix
    else:
        z = robust_z(r)
        snr_matrix = resid_matrix
    if smp.snr_provenance == "approximated":
        # camino historico: el motor es determinista, no hay dispersion real
        snr = np.minimum(np.abs(z) * 0.8 + 1.0, 20.0)
    else:
        snr = replicate_snr(snr_matrix)

    # Un gen sin dispersion entre replicas no tiene SNR definido (NaN): no se le
    # inventa un valor ni se le cuela con el tope del estimador. Se queda fuera
    # de las filas, asi que no entra ni en el top-K ni en `snr_median`.
    defined = [i for i in range(len(genes)) if np.isfinite(snr[i])]
    rows = [
        GeneResidual(
            gene_symbol=g,
            delta_combo=float(combo_mean_vec[i]),
            delta_additive=float(add_mean[i]),
            residual=float(r[i]),
            robust_z=float(z[i]),
            snr=float(snr[i]),
            network_degree=0.0,  # lo rellena el paso PPI (STRING) aguas abajo
            embed_cluster=_stable_cluster(g),
        )
        for i, g in ((i, genes[i]) for i in defined)
    ]
    # En una perturbacion simple el residual es cero por construccion (R12), asi
    # que `robust_z` tambien lo es y ordenar por el no ordena nada: devolvia los
    # primeros `top_k` genes del vocabulario, en su orden de entrada. Ahi la
    # magnitud que existe es el propio delta.
    key = (lambda x: abs(x.delta_combo)) if combo_set is None else (lambda x: abs(x.robust_z))
    rows.sort(key=key, reverse=True)
    return rows[:top_k], combo_result, smp


def physiology_readout(res: HomeostasisResult | None) -> PhysiologyReadout | None:
    if res is None:
        return None
    return PhysiologyReadout(
        atp_initial=res.state_in.atp_stock,
        atp_final=res.state_out.atp_stock,
        atp_synthesized=res.atp_synthesized,
        synthesis_gain=res.synthesis_gain,
        cost_ionic=res.cost.ionic,
        cost_synthesis=res.cost.synthesis,
        cost_detox=res.cost.detox,
        toxic_load_initial=res.state_in.toxic_load,
        toxic_load_final=res.state_out.toxic_load,
        detox_rate=res.detox_rate,
        mito_capacity=res.mito_capacity,
        antiox_capacity=res.antiox_capacity,
        hormone_modifier=res.hormone.scalar,
        **res.hormone.axis_modifiers(),
        receptor_sensitivity=res.hormone.receptor_sensitivity,
        cost_gain=res.hormone.cost_gain,
        hormones_active=list(res.hormone.active),
        hormones_pending=list(res.hormone.pending),
        cell_danger_response=res.state_out.cell_danger_response,
        homeostatic_collapse=res.state_out.homeostatic_collapse,
        transcriptional_attenuation=res.transcriptional_attenuation,
        energetic_strain=res.energetic_strain,
        synthesis_capacity=res.synthesis_capacity,
        cytokine_gain=res.cytokine_gain,
        survival_penalty=res.survival_penalty,
        idle_turns=res.state_out.idle_turns,
        cell_density=res.state_out.cell_density,
        elapsed_s=res.state_out.elapsed_s,
    )


def optics_readout(readouts: dict[str, PhotobiologyReadout]) -> OpticsReadout | None:
    """Colapsa las lecturas fisicas del turno a una sola, la MAS AGRESIVA
    (mayor empuje de activacion). Con dos perturbaciones opticas simultaneas el
    HUD necesita una cifra; el detalle por gen ya va en el parquet."""
    if not readouts:
        return None
    ro = max(readouts.values(), key=lambda r: r.activation_drive)
    r, e = ro.response, ro.emission
    return OpticsReadout(
        modality=ro.modality,
        opsin=ro.opsin,
        wavelength_nm=ro.wavelength_nm,
        irradiance_eff_mw_mm2=ro.effective_irradiance_mw_mm2,
        irradiance_total_mw_mm2=ro.total_irradiance_mw_mm2,
        spectral_efficiency=r.spectral_efficiency,
        peak_current_pa=r.peak_current_pa,
        charge_transfer_pc=abs(r.charge_transfer_pc),
        delta_vm_mv=r.peak_depolarization_mv,
        spike_threshold_crossed=r.spike_threshold_crossed,
        peak_open_fraction=r.peak_open_fraction,
        desens_fraction=r.mean_desensitized_fraction,
        phototoxicity=r.phototoxicity_index,
        thermal_delta_k=r.thermal_delta_k,
        activation_drive=ro.activation_drive,
        bl_irradiance_mw_mm2=None if e is None else e.local_irradiance_mw_mm2,
        bl_activates_opsin=None if e is None else e.activates_opsin,
        bl_deficit_log10=None if (e is None or not np.isfinite(e.deficit_log10)) else e.deficit_log10,
    )


def forecast_from_legacy(
    action: PlayerActionV2, anomaly_now: float, history: list[float], *, critical_threshold: float | None = None
) -> Forecast:
    """El umbral critico NO puede ser la constante 2.5 del server legado: ahi
    anomaly_score es la norma de ~20 deltas y vale del orden de 30, asi que 2.5
    marca inestable cualquier jugada -- el mismo defecto de umbral absoluto sobre
    una magnitud que ya tenia /evaluate_boss. Se pasa un umbral en las unidades
    de la serie: por defecto 1.5x la norma ADITIVA, o sea "el combo no vuelve a
    lo que los efectos simples por si solos ya habrian causado"."""
    proj = TimesFMProjector.project(anomaly_now, history, action.horizon_steps)
    quantiles = [[lo, mid, hi] for lo, mid, hi in zip(proj.p10, proj.p50, proj.p90, strict=True)]
    hist = history + [anomaly_now]
    if len(hist) < 8:
        hist = [hist[0]] * (8 - len(hist)) + hist  # padding por la izquierda
    return Forecast(
        series_id="anomaly_score",
        history=[float(x) for x in hist],
        quantiles=quantiles,
        critical_threshold=2.5 if critical_threshold is None else float(critical_threshold),
        threshold_direction="above",  # aqui el peligro es que la anomalia CREZCA
        absorbing=False,  # el score de anomalia revierte: el riesgo
        # es no haber recuperado al final, no estar
        # alto ahora
    )


def resolve_turn_v2(
    action: PlayerActionV2,
    history: list[float] | None = None,
    *,
    state: HomeostasisState | None = None,
    with_physiology: bool = True,
    sampler: ReplicateSampler | None = None,
) -> tuple[SimulationState, BossEncounter]:
    """Resuelve un turno completo. `state` es el estado homeostatico de partida:
    pasalo entre turnos para que la partida tenga memoria fisiologica. Si ademas
    necesitas el estado de salida, usa `resolve_turn_v2_with_state`: evita
    resolver el turno dos veces como hace `homeostasis_state_after`."""
    sim, encounter, _ = resolve_turn_v2_with_state(
        action, history, state=state, with_physiology=with_physiology, sampler=sampler
    )
    return sim, encounter


def resolve_turn_v2_with_state(
    action: PlayerActionV2,
    history: list[float] | None = None,
    *,
    state: HomeostasisState | None = None,
    with_physiology: bool = True,
    sampler: ReplicateSampler | None = None,
) -> tuple[SimulationState, BossEncounter, HomeostasisState | None]:
    """Como `resolve_turn_v2`, y devuelve tambien el HomeostasisState de salida
    del COMBO (lo que la celula vivio de verdad), o None sin capa fisiologica."""
    parts, _ = _legacy_parts(action)
    if not parts:
        return _resolve_physiology_only(action, state=state, with_physiology=with_physiology)
    residuals, physio, smp = residuals_from_legacy(
        action, state=state, with_physiology=with_physiology, sampler=sampler
    )
    _, readouts = _legacy_parts(action)  # memoizado: no recalcula fisica
    optics = optics_readout(readouts)

    physiology = physiology_readout(physio)
    anomaly = float(np.linalg.norm([g.delta_combo for g in residuals]))
    additive_norm = float(np.linalg.norm([g.delta_additive for g in residuals]))
    thr = max(1.5 * additive_norm, 1e-6)
    fc = forecast_from_legacy(action, anomaly, history or [], critical_threshold=thr)
    # Penalizacion del margen de supervivencia. Con la capa fisiologica activa el
    # recorte lo decide la RESPUESTA DE PELIGRO CELULAR, no la fototoxicidad cruda:
    # la fototoxicidad ya entra en el balance como ROS que alimenta toxic_load, y
    # recortar tambien por ella aqui la contaria dos veces.
    if physiology is not None:
        penalty = physiology.survival_penalty  # ya incluye el suelo por colapso
        if penalty > 0.0:
            fc = fc.model_copy(update={"critical_threshold": fc.critical_threshold * (1.0 - penalty)})
    elif optics is not None and optics.phototoxicity > 0.0:
        fc = fc.model_copy(update={"critical_threshold": fc.critical_threshold * (1.0 - 0.4 * optics.phototoxicity)})

    ep = score_epistasis(residuals)
    inst = score_instability([fc])
    encounter = trigger_boss_encounter(residuals, fc)

    sim = SimulationState(
        action_id=action.action_id,
        status="degraded" if len(action.perturbations) == 1 else "ok",
        residual_degs=residuals,
        forecasts=[fc],
        epistasis_index=ep.e_raw,
        instability_index=inst.i_norm,
        optics=optics,
        physiology=physiology,
        sampling=SamplingReadout(
            backend=smp.backend,
            snr_provenance=smp.snr_provenance,
            admits_clean=smp.admits_clean,
            n_replicates=max(2, action.n_samples) if smp.admits_clean else action.n_samples,
            snr_median=float(np.median([g.snr for g in residuals])) if residuals else 0.0,
            snr_basis="residual_combo" if len(parts) > 1 else "delta_simple",
        ),
        provenance=Provenance(
            cell_model=f"{smp.backend}@local",
            embed_model="none",
            forecast_model="damped-ar-surrogate@local",
            network_release="none",
            compute_ms=0,
            deterministic=True,
        ),
        warnings=(
            ["snr aproximado: motor determinista, no hay n_samples reales"]
            + (["combo_order=1: no hay contrafactual, epistasis no medible"] if len(action.perturbations) == 1 else [])
            + [f"[{g}] {w}" for g, ro in readouts.items() for w in ro.warnings]
            + (list(physio.warnings) if physio is not None else [])
        ),
    )
    return sim, encounter, (physio.state_out if physio is not None else None)


def _resolve_physiology_only(
    action: PlayerActionV2,
    *,
    state: HomeostasisState | None,
    with_physiology: bool,
) -> tuple[SimulationState, BossEncounter, HomeostasisState | None]:
    """Descanso o turno solo hormonal: sin residual, sin forecast, sin boss.

    Antes este caso lanzaba ValueError y el endpoint lo convertia en 503
    ("configuracion de inferencia invalida"), asi que un turno solo hormonal
    era imposible y idle_turns no podia medirse."""
    if not with_physiology:
        raise ValueError("un turno sin perturbacion transcripcional solo tiene sentido con la capa fisiologica activa")
    res = physiology_only_step(action, state)
    kind = "descanso" if action.turn_kind == "rest" else "solo hormonal"
    sim = SimulationState(
        action_id=action.action_id,
        status="ok",
        physiology=physiology_readout(res),
        provenance=Provenance(
            cell_model="none",
            embed_model="none",
            forecast_model="none",
            network_release="none",
            compute_ms=0,
            deterministic=True,
        ),
        warnings=[f"turno {kind}: solo avanza la fisiologia; sin residual ni epistasis"] + list(res.warnings),
    )
    encounter = trigger_boss_encounter([], [])
    return sim, encounter, res.state_out


def homeostasis_state_after(action: PlayerActionV2, state: HomeostasisState | None = None) -> HomeostasisState:
    """Estado homeostatico tras el turno, para encadenar la partida.

    El estado del COMBO es el que persiste: es lo que la celula vivio de verdad.
    Los estados de los brazos simples son contrafactuales que solo existen para
    poder restar la hipotesis nula.
    """
    _, res, _ = residuals_from_legacy(action, state=state)
    return res.state_out if res is not None else (state or HomeostasisState())
