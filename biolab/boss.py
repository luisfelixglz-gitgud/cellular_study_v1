"""Deteccion de hallazgos atipicos y traduccion a un encuentro de Boss.

Dos ejes independientes, ambos normalizados a [0,1] y luego fusionados:

A) EPISTASIS NO LINEAL  (eje "genetico", viene del modelo de perturbacion)
   r_g = delta_combo_g - sum_i delta_single_i,g
   Hipotesis nula: aditividad de efectos simples -> r_g ~ ruido.
   Se usa z robusto (MAD) porque el vector de residuales tiene colas gruesas y
   la desviacion estandar clasica se contamina con los propios outliers:
       z_g = (r_g - med(r)) / (1.4826 * MAD(r))
   Un gen cuenta como significativo si |z_g| >= Z_CRIT y snr_g >= SNR_MIN
   (el segundo filtro mata los falsos positivos por varianza de muestreo).
   Magnitud global: E = ||r||_2 / (||aditivo||_2 + eps)  = cuanto de la respuesta
   NO se explica por la suma de las partes. E > 1 significa que el combo es
   dominantemente no lineal.

B) INESTABILIDAD CRITICA  (eje "poblacional", viene del forecaster)
   Del fan de cuantiles se reconstruye una gaussiana por paso:
       sigma_t = (q90_t - q10_t) / (2 * 1.2816)
   Probabilidad de cruzar el umbral critico en el paso t:
       p_t = Phi((thr - med_t)/sigma_t)        [direccion "below"]
       p_t = 1 - Phi((thr - med_t)/sigma_t)    [direccion "above"]
   Riesgo = max_t p_t SIN descuento: que el colapso llegue en el paso 3 o en el
   12 no lo hace menos real, solo menos urgente. El descuento gamma^t se usa
   aparte, para la URGENCIA (-> estadistica de velocidad del boss), no para el
   riesgo. Mezclar las dos cosas hacia que un colapso seguro pero tardio no
   superase nunca el umbral duro.

   max_t p_t vale solo si cruzar el umbral es IRREVERSIBLE (Forecast.absorbing).
   Para un observable que revierte a la media -- un score de anomalia que decae --
   max_t p_t se evalua en t=0, donde la serie esta trivialmente fuera de rango, y
   marca inestable absolutamente todo. Ahi el riesgo es p en el horizonte: la
   probabilidad de NO haber recuperado al final de la ventana.
   Y un segundo sintoma, el critical slowing down: la banda se abre con el
   horizonte mas rapido que lo normal ->
       W0 = pendiente_normalizada(q90_t - q10_t)
   pero se pondera por PROXIMIDAD: una banda que crece un 50% sigue siendo
   inofensiva si mide 0.04 y el umbral esta a 0.5 de distancia. Con
   rho = min(1, sigma_final / |thr - med_final|):
       W = W0 * rho
   La inestabilidad es la combinacion suave de ambos: I = 1-(1-P)*(1-lambda*W).

Severidad del encuentro: S = 1 - (1-E_norm)*(1-I)  (OR probabilistico).
Se dispara boss si S >= S_TRIGGER y al menos MIN_SIG_GENES genes significativos,
o si I >= I_HARD (colapso poblacional inminente, aunque sea aditivo).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from .contracts import Forecast, GeneResidual

# ---- umbrales (calibrar con el nulo empirico del atlas, no a ojo) ----
Z_CRIT = 3.5  # z robusto minimo para llamar a un gen epistatico
SNR_MIN = 2.0  # senal/ruido minimo entre muestras estocasticas
MIN_SIG_GENES = 3  # un solo gen raro es casi siempre artefacto
E_SAT = 1.0  # E=1 -> mitad de la escala de epistasis normalizada
GAMMA = 0.93  # descuento por paso del horizonte
LAMBDA_W = 0.5  # peso del critical slowing down
S_TRIGGER = 0.60  # severidad minima para el encuentro
I_HARD = 0.90  # inestabilidad que dispara por si sola
Z90 = 1.2815515655446004  # cuantil 0.9 de la normal estandar

ELEMENTS = ("kinase", "transcription", "metabolic", "structural", "signaling", "immune")


def _phi(x: float) -> float:
    """CDF normal estandar."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def robust_scale(values: np.ndarray) -> float:
    """Escala robusta con fallback en cascada.

    El MAD clasico colapsa a 0 cuando mas de la mitad del vector es cero exacto,
    y los vectores residuales de perturbacion SON esparsos: dividir por ~0
    produciria z infinitos (todo el mundo es un hallazgo). Cascada:
      1) MAD sobre el vector completo;
      2) si colapsa, MAD sobre el soporte (|r| > 0): la escala del ruido real
         esta en los genes que si responden;
      3) si tambien colapsa, IQR/1.349 del soporte;
      4) si nada funciona, devuelve 0.0 y el llamador debe emitir z=0
         (preferir ceguera a falsos positivos).
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 0.0
    mad = float(np.median(np.abs(v - np.median(v))))
    if 1.4826 * mad > 1e-9:
        return 1.4826 * mad
    support = v[np.abs(v) > 1e-12]
    if support.size >= 3:
        mad_s = float(np.median(np.abs(support - np.median(support))))
        if 1.4826 * mad_s > 1e-9:
            return 1.4826 * mad_s
        q75, q25 = np.percentile(support, [75, 25])
        iqr = float(q75 - q25) / 1.349
        if iqr > 1e-9:
            return iqr
    return 0.0


class DegenerateScaleError(ValueError):
    """El vector no tiene escala robusta estimable (vacio, todo ceros, constante o soporte < 3)."""


def robust_z(values: np.ndarray, *, strict: bool = True) -> np.ndarray:
    """z robusto; lanza DegenerateScaleError si no hay escala estimable (strict=True).

    Con `strict=False` mantiene el fallback historico a ceros para llamadores que
    saben de antemano que el vector es identicamente nulo (p. ej. perturbacion simple
    sin combo). En cualquier otro caso, emitir ceros en silencio viola la regla cero.
    """
    v = np.asarray(values, dtype=float)
    scale = robust_scale(v)
    if scale <= 0.0:
        if strict:
            raise DegenerateScaleError(
                f"escala robusta nula para vector de longitud {v.size} (max|v|={float(np.max(np.abs(v))) if v.size else 0.0:.3g})"
            )
        return np.zeros_like(v)
    return (v - np.median(v)) / scale


# ------------------------------------------------------------- eje A: epistasis
@dataclass(frozen=True)
class EpistasisReport:
    e_raw: float  # ||r|| / ||aditivo||
    e_norm: float  # [0,1]
    n_significant: int
    top: tuple[GeneResidual, ...]  # hasta 5, ordenados por |z| * sqrt(snr)
    sign_balance: float  # (#up - #down)/n_sig en [-1,1]; marca el tipo de boss


def _rank_key(g: GeneResidual) -> float:
    return abs(g.robust_z) * math.sqrt(max(g.snr, 0.0))


def score_epistasis(residual_degs: Sequence[GeneResidual]) -> EpistasisReport:
    if not residual_degs:
        return EpistasisReport(0.0, 0.0, 0, (), 0.0)

    r = np.array([g.residual for g in residual_degs], dtype=float)
    add = np.array([g.delta_additive for g in residual_degs], dtype=float)
    e_raw = float(np.linalg.norm(r) / (np.linalg.norm(add) + 1e-9))
    # mapeo suave y acotado: E_SAT -> 0.5, saturante, monotono
    e_norm = e_raw / (e_raw + E_SAT)

    sig = [g for g in residual_degs if abs(g.robust_z) >= Z_CRIT and g.snr >= SNR_MIN]
    top = tuple(sorted(sig or list(residual_degs), key=_rank_key, reverse=True)[:5])
    if sig:
        up = sum(1 for g in sig if g.residual > 0)
        balance = (2 * up - len(sig)) / len(sig)
    else:
        balance = 0.0
    return EpistasisReport(e_raw, e_norm, len(sig), top, balance)


# ---------------------------------------------------------- eje B: inestabilidad
@dataclass(frozen=True)
class InstabilityReport:
    p_cross: float  # max_t p_t, sin descuento: riesgo de cruzar el umbral
    urgency: float  # max_t p_t*gamma^t: lo mismo, penalizado por lejania
    widening: float  # critical slowing down ya ponderado por proximidad [0,1]
    i_norm: float  # [0,1]
    t_critical: int | None  # primer paso con p_t >= 0.5 (None si no llega)
    worst_series: str | None


def _series_instability(f: Forecast) -> tuple[float, float, float, int | None]:
    mi = f.median_idx()
    med = np.array([row[mi] for row in f.quantiles], dtype=float)
    lo = np.array([row[0] for row in f.quantiles], dtype=float)
    hi = np.array([row[-1] for row in f.quantiles], dtype=float)
    # sigma implicita del fan; si el fan es degenerado se usa un piso numerico
    sigma = np.maximum((hi - lo) / (2.0 * Z90), 1e-6)

    zs = (f.critical_threshold - med) / sigma
    p = np.array([_phi(z) for z in zs]) if f.threshold_direction == "below" else np.array([1.0 - _phi(z) for z in zs])

    disc = GAMMA ** np.arange(len(p), dtype=float)
    if len(p) == 0:
        p_cross = urgency = 0.0
    elif f.absorbing:
        p_cross = float(np.max(p))
        urgency = float(np.max(p * disc))
    else:
        p_cross = float(p[-1])  # no recuperarse al final del horizonte
        urgency = float(p[-1] * disc[-1])

    # pendiente de la anchura del fan, normalizada por su propia media:
    # banda que se abre rapido = perdida de resiliencia (varianza creciente)
    width = hi - lo
    if len(width) >= 3:
        t = np.arange(len(width), dtype=float)
        slope = float(np.polyfit(t, width, 1)[0])
        scale = float(np.mean(width)) + 1e-9
        widening = max(0.0, slope / scale)
        widening = widening / (widening + 0.10)  # 10%/paso -> 0.5
        # ponderacion por proximidad: la varianza solo importa si puede alcanzar
        # el umbral. Sin esto, un fan diminuto que se duplica marcaba inestable.
        gap = abs(f.critical_threshold - float(med[-1]))
        rho = min(1.0, float(sigma[-1]) / (gap + 1e-9))
        widening *= rho
    else:
        widening = 0.0

    crossed = np.nonzero(p >= 0.5)[0]
    t_crit = int(crossed[0]) if crossed.size else None
    return p_cross, urgency, widening, t_crit


def score_instability(forecasts: Sequence[Forecast]) -> InstabilityReport:
    if not forecasts:
        return InstabilityReport(0.0, 0.0, 0.0, 0.0, None, None)

    best = None
    for f in forecasts:
        p, u, w, tc = _series_instability(f)
        i = 1.0 - (1.0 - p) * (1.0 - LAMBDA_W * w)
        cand = (i, p, u, w, tc, f.series_id)
        if best is None or cand[0] > best[0]:
            best = cand
    i, p, u, w, tc, sid = best
    return InstabilityReport(p_cross=p, urgency=u, widening=w, i_norm=min(i, 1.0), t_critical=tc, worst_series=sid)


# --------------------------------------------------------------- boss
@dataclass
class BossMinion:
    gene_symbol: str
    role: Literal["attacker", "tank", "support"]
    hp: int
    power: int
    link_strength: float  # score PPI con el nucleo; define si muere con el nucleo


@dataclass
class Boss:
    name: str
    hp: int
    attack: int
    defense: int
    speed: int
    phases: int
    element: str
    core_gene: str
    weak_point: str  # gen periferico: el nodo explotable
    resist_elements: tuple[str, ...]
    minions: list[BossMinion] = field(default_factory=list)
    lore: str = ""


@dataclass
class BossEncounter:
    triggered: bool
    severity: float
    reason: str
    epistasis: EpistasisReport
    instability: InstabilityReport
    boss: Boss | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["epistasis"]["top"] = [g.model_dump(mode="json") for g in self.epistasis.top]
        return d


def _scale(x: float, lo: int, hi: int) -> int:
    return int(round(lo + (hi - lo) * max(0.0, min(1.0, x))))


def _build_boss(ep: EpistasisReport, inst: InstabilityReport, severity: float, horizon: int) -> Boss:
    top = ep.top
    core = top[0]
    mass = sum(abs(g.residual) for g in top)  # cuanta senal no lineal hay
    hubness = float(np.mean([g.network_degree for g in top]))

    # HP: masa del residual amplificada por la no linealidad global
    # rango efectivo 400..24000 (el factor (1+E) duplica como maximo)
    hp = _scale(mass / (mass + 2.0), 400, 12000)
    hp = int(hp * (1.0 + ep.e_norm))

    # ATK: el gen mas extremo manda; sign_balance>0 (ganancia) pega mas fuerte
    atk = _scale(abs(core.robust_z) / (abs(core.robust_z) + 6.0), 20, 200)
    atk = int(atk * (1.0 + 0.3 * max(0.0, ep.sign_balance)))

    # DEF: los hubs de la red son redundantes -> dificiles de tumbar
    dfn = _scale(hubness, 5, 150)

    # SPD: cuanto antes colapsa el sistema, mas iniciativa tiene el boss
    # si nunca cruza, la urgencia es la del riesgo descontado; si cruza, manda
    # el momento del cruce (cuanto antes, mas iniciativa)
    if inst.t_critical is None:
        urg = inst.urgency
    else:
        urg = 1.0 - (inst.t_critical / max(horizon, 1))
    spd = _scale(urg, 10, 140)

    phases = max(1, min(4, 1 + ep.n_significant // 2))
    element = ELEMENTS[core.embed_cluster % len(ELEMENTS)]
    resist = tuple(sorted({ELEMENTS[g.embed_cluster % len(ELEMENTS)] for g in top[1:3]} - {element}))

    # punto debil: residual grande pero poco conectado -> sin rutas de rescate
    # (el nucleo se excluye: el nucleo ES el boss, no su vulnerabilidad)
    candidates = top[1:] or top
    weak = max(candidates, key=lambda g: abs(g.residual) * (1.0 - g.network_degree))

    minions = []
    for g in top[1:]:
        role = "tank" if g.network_degree > 0.6 else ("attacker" if abs(g.robust_z) >= Z_CRIT else "support")
        minions.append(
            BossMinion(
                gene_symbol=g.gene_symbol,
                role=role,
                hp=_scale(abs(g.residual) / (abs(g.residual) + 2.0), 80, 1500),
                power=_scale(abs(g.robust_z) / (abs(g.robust_z) + 6.0), 10, 90),
                link_strength=round(g.network_degree, 3),
            )
        )

    name = f"{core.gene_symbol}-{element.capitalize()} Aberration"
    lore = (
        f"El eje {core.gene_symbol} rompe la aditividad (z={core.robust_z:.1f}, "
        f"E={ep.e_raw:.2f}) y arrastra la serie {inst.worst_series} hacia su umbral "
        f"(riesgo {inst.p_cross:.0%}). Vector de ataque: {weak.gene_symbol}."
    )
    return Boss(
        name=name,
        hp=hp,
        attack=atk,
        defense=dfn,
        speed=spd,
        phases=phases,
        element=element,
        core_gene=core.gene_symbol,
        weak_point=weak.gene_symbol,
        resist_elements=resist,
        minions=minions,
        lore=lore,
    )


def trigger_boss_encounter(
    residual_degs: Sequence[GeneResidual],
    timesfm_forecast: Sequence[Forecast] | Forecast,
    *,
    s_trigger: float = S_TRIGGER,
    min_sig_genes: int = MIN_SIG_GENES,
) -> BossEncounter:
    """Decide si el resultado de la simulacion es un hallazgo atipico y, si lo es,
    lo materializa como un Boss. Determinista: misma entrada, mismo boss."""
    forecasts = [timesfm_forecast] if isinstance(timesfm_forecast, Forecast) else list(timesfm_forecast)

    ep = score_epistasis(residual_degs)
    inst = score_instability(forecasts)
    severity = 1.0 - (1.0 - ep.e_norm) * (1.0 - inst.i_norm)

    enough_genes = ep.n_significant >= min_sig_genes and len(ep.top) >= 3
    if inst.i_norm >= I_HARD:
        reason = "inestabilidad_critica"
        triggered = True
    elif severity >= s_trigger and enough_genes:
        reason = "epistasis_no_lineal"
        triggered = True
    elif not enough_genes:
        reason = "senal_insuficiente"
        triggered = False
    else:
        reason = "sin_hallazgo"
        triggered = False

    horizon = max((len(f.quantiles) for f in forecasts), default=1)
    boss = _build_boss(ep, inst, severity, horizon) if triggered else None
    return BossEncounter(triggered, round(severity, 4), reason, ep, inst, boss)
