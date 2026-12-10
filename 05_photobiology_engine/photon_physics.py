"""Motor de fotobiologia y optogenetica. Determinista, solo NumPy.

Tres bloques, en el orden en que la luz recorre el sistema:

  1. TRANSPORTE   irradiancia en profundidad: Beer-Lambert modificado por
                  dispersion, mu_eff = sqrt(3*mu_a*(mu_a + mu_s')), mas la
                  divergencia geometrica del haz de fibra (modelo de Aravanis).
  2. TRANSDUCCION cinetica de 3 estados C -> O -> D -> C de ChR2 integrada en
                  pasos de 0.1 ms; corriente cationica (pA), despolarizacion
                  (mV) sobre un compartimento pasivo e indice de fototoxicidad.
  3. EMISION      luciferina-luciferasa a 475 nm con compuerta mecanosensible:
                  acoplamiento mecano-optogenetico sin laser externo.

Unidades, fijadas una sola vez (los errores de unidades son el 80% de los bugs
de fotobiologia):
    longitud mm | tiempo s (dt interno 1e-4 s) | irradiancia mW/mm^2
    potencia mW | corriente pA | voltaje mV | conductancia nS
    capacitancia pF | concentracion uM | esfuerzo de corte dyn/cm^2

Honestidad de las constantes: las opticas de tejido y las cineticas de opsina
son valores de orden correcto para corteza de mamifero, no un ajuste a un
dataset. SIGMA_EFF esta calibrada para que tau_on ~ 2 ms a 1 mW/mm^2 (ver
test_photon_physics.py). Todas viven en OPSINS / TISSUE_OPTICS: cambialas ahi,
no en las formulas.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np

# ------------------------------------------------------------------ constantes
H_PLANCK = 6.62607015e-34      # J*s
C_LIGHT = 2.99792458e8         # m/s
DT = 1.0e-4                    # 0.1 ms, paso de integracion exigido
V_REST = -70.0                 # mV
C_MEM = 100.0                  # pF
G_LEAK = 5.0                   # nS  -> R_in = 200 MOhm
SPIKE_THRESHOLD = -50.0        # mV, umbral nominal de disparo
Q_RATE_HALF_PC_S = 60.0        # pC/s de media saturacion del empuje de activacion
RHO_C_TISSUE = 3.78e-3         # J/(mm^3*K), densidad*calor especifico


@dataclass(frozen=True)
class TissueOptics:
    """mu_a y mu_s' reducido, en 1/mm, por longitud de onda."""

    mu_a: float
    mu_s_prime: float


# corteza de mamifero; el rojo penetra ~5x mas que el azul, como debe ser
TISSUE_OPTICS: Mapping[int, TissueOptics] = {
    405: TissueOptics(1.20, 1.30),
    440: TissueOptics(0.75, 1.18),
    470: TissueOptics(0.55, 1.10),
    475: TissueOptics(0.52, 1.09),
    530: TissueOptics(0.40, 1.00),
    580: TissueOptics(0.30, 0.95),
    625: TissueOptics(0.10, 0.85),
    660: TissueOptics(0.06, 0.80),
    700: TissueOptics(0.05, 0.76),
}


@dataclass(frozen=True)
class Opsin:
    name: str
    lambda_peak_nm: float
    fwhm_nm: float
    sigma_eff_mm2: float    # seccion eficaz efectiva (absorcion x rendimiento)
    k_off: float            # 1/s, O -> C: cierre del canal en oscuridad (tau_off)
    k_desens: float         # 1/s, O -> D: inactivacion, rama lenta
    k_recover: float        # 1/s, D -> C en oscuridad
    g_max_ns: float         # conductancia maxima de toda la poblacion de canales
    e_rev_mv: float         # potencial de inversion: >V_REST despolariza
    permeant: Literal["cation", "anion"]


# k_off fija tau_off (cierre). La MESETA del fotocorriente bajo luz saturante es
#     O_ss = k_recover / (k_recover + k_desens)
# porque en el limite saturante C -> 0 y el reparto queda entre O y D. En ChR2 esa
# meseta es el 25-40% del pico, asi que k_desens/k_recover ~ 2.5.
#
# LIMITACION ASUMIDA del modelo de 3 estados: no puede reproducir a la vez una
# meseta del 30% y una inactivacion rapida (tau ~40 ms), porque ambas dependen del
# mismo par (k_d, k_r): tau_inact ~ 1/(k_d+k_r). Aqui se prioriza la AMPLITUD de la
# meseta (fija el empuje sostenido, que es lo que el motor de expresion consume) y
# la inactivacion sale lenta (~300 ms). Reproducir las dos exige 4 estados con dos
# estados abiertos O1/O2 de conductancia distinta; esta fuera del alcance pedido.
OPSINS: Mapping[str, Opsin] = {
    # excitatorio azul clasico; tau_off ~ 10 ms, g alta (expresion fuerte)
    "chr2_h134r": Opsin("chr2_h134r", 470.0, 100.0, 2.0e-13, 100.0, 2.5, 1.00, 12.0, 0.0, "cation"),
    # excitatorio rojo: penetra mas, cierra mas lento
    "chrimson": Opsin("chrimson", 625.0, 110.0, 1.6e-13, 60.0, 2.1, 0.60, 10.0, 0.0, "cation"),
    # inhibitorio ambar (canal de cloruro): hiperpolariza
    "nphr_580": Opsin("nphr_580", 580.0, 95.0, 1.1e-13, 80.0, 1.8, 0.75, 8.0, -85.0, "anion"),
}
DEFAULT_OPSIN = "chr2_h134r"

# --- bioluminiscencia: luciferina-luciferasa con compuerta mecanosensible
BL_LAMBDA_NM = 475.0
BL_KM_UM = 25.0              # Km aparente de la luciferasa por luciferina
BL_VMAX_PHOTONS_S = 1.0e6    # fotones/s/celula a saturacion (orden luciferasa real)
BL_SHEAR_K50 = 10.0          # dyn/cm^2, media activacion de la compuerta tipo Piezo1
BL_SHEAR_HILL = 2.5
BL_EMITTER_DENSITY = 1.0e5   # celulas emisoras/mm^3


# ------------------------------------------------------- 1. transporte optico
def _interp_optics(wavelength_nm: float) -> TissueOptics:
    """Interpolacion log-lineal en mu: la absorcion cae casi exponencialmente
    con lambda en la ventana 400-700 nm, asi que interpolar en log evita los
    codos artificiales de la interpolacion lineal."""
    lams = np.array(sorted(TISSUE_OPTICS), dtype=float)
    mu_a = np.array([TISSUE_OPTICS[int(w)].mu_a for w in lams])
    mu_s = np.array([TISSUE_OPTICS[int(w)].mu_s_prime for w in lams])
    lam = float(np.clip(wavelength_nm, lams[0], lams[-1]))
    return TissueOptics(
        mu_a=float(np.exp(np.interp(lam, lams, np.log(mu_a)))),
        mu_s_prime=float(np.exp(np.interp(lam, lams, np.log(mu_s)))),
    )


def mu_effective(wavelength_nm: float) -> float:
    """Coeficiente de atenuacion efectivo en difusion, 1/mm."""
    o = _interp_optics(wavelength_nm)
    return float(np.sqrt(3.0 * o.mu_a * (o.mu_a + o.mu_s_prime)))


def effective_irradiance(
    power_mw: float,
    wavelength_nm: float,
    tissue_depth_mm: float,
    *,
    fiber_radius_mm: float = 0.1,
    fiber_na: float = 0.37,
    tissue_n: float = 1.36,
    include_geometric_spread: bool = True,
) -> float:
    """I(z) = I0 * S(z) * exp(-mu_eff * z)   [mW/mm^2]

    S(z) es la caida geometrica del haz al salir de la fibra,
    S(z) = (r0 / (r0 + z*tan(theta)))^2 con theta = asin(NA/n).
    Sin ella, Beer-Lambert puro sobreestima la irradiancia a 1 mm en ~un orden
    de magnitud para una fibra de 200 um: el haz se abre antes de absorberse.
    Desactivable para iluminacion de campo amplio (LED sobre monocapa).
    """
    if power_mw <= 0.0:
        return 0.0
    z = max(0.0, float(tissue_depth_mm))
    area0 = np.pi * fiber_radius_mm**2
    i0 = float(power_mw) / area0
    spread = 1.0
    if include_geometric_spread:
        theta = np.arcsin(min(1.0, fiber_na / tissue_n))
        spread = (fiber_radius_mm / (fiber_radius_mm + z * np.tan(theta))) ** 2
    return float(i0 * spread * np.exp(-mu_effective(wavelength_nm) * z))


def photon_flux(irradiance_mw_mm2: float, wavelength_nm: float) -> float:
    """fotones/(s*mm^2) a partir de mW/mm^2."""
    if irradiance_mw_mm2 <= 0.0:
        return 0.0
    e_photon = H_PLANCK * C_LIGHT / (wavelength_nm * 1e-9)   # J
    return float((irradiance_mw_mm2 * 1e-3) / e_photon)


def action_spectrum(wavelength_nm: float, opsin: Opsin) -> float:
    """Sensibilidad espectral relativa [0,1], gaussiana centrada en el pico.
    Es lo que hace que 625 nm sobre ChR2 sea casi inerte y sobre Chrimson no:
    el juego permite elegir mal la longitud de onda y pagarlo."""
    sigma = opsin.fwhm_nm / 2.3548
    return float(np.exp(-0.5 * ((wavelength_nm - opsin.lambda_peak_nm) / sigma) ** 2))


# ---------------------------------------------- 2. cinetica ChR2 de 3 estados
@dataclass(frozen=True)
class OpsinResponse:
    opsin: str
    irradiance_mw_mm2: float          # en el plano celular, tras el tejido
    photon_flux: float
    spectral_efficiency: float
    peak_current_pa: float            # negativa = entrante (despolarizante)
    steady_current_pa: float          # media del ultimo 20% del tren
    charge_transfer_pc: float         # pC, integral de |I| dt -> "dosis electrica"
    duration_s: float                 # ventana integrada, para normalizar la carga
    peak_open_fraction: float
    mean_desensitized_fraction: float
    peak_depolarization_mv: float     # max(Vm) - V_REST (signo conservado)
    spike_threshold_crossed: bool
    phototoxicity_index: float        # [0,1]
    thermal_delta_k: float
    radiant_exposure_j_mm2: float
    n_steps: int
    e_rev_mv: float                   # potencial de inversion de la opsina usada

    @property
    def is_hyperpolarizing(self) -> bool:
        """True si la opsina aparta el potencial del umbral (opsina inhibitoria).
        Se decide por E_rev frente al reposo, no por el signo de la respuesta
        medida: a irradiancia nula la respuesta es 0 y el signo no informa."""
        return self.e_rev_mv < V_REST

    @property
    def activation_drive(self) -> float:
        """Escalar [0,1] saturante: cuanto empuja la opsina a la celula.
        Es la unica cifra que el motor de expresion consume -- convierte fisica en
        dosis. Se normaliza por la ventana temporal (densidad de carga, pC/s): sin
        eso, duplicar la duracion duplicaba la "dosis" y el escalar saturaba en
        0.998 para cualquier protocolo, dejando de discriminar.
        Saturante a proposito: la no linealidad de la dosis-respuesta es real y es
        la fuente fisica de epistasis con farmacos."""
        q_rate = abs(self.charge_transfer_pc) / max(self.duration_s, 1e-9)
        return float(q_rate / (q_rate + Q_RATE_HALF_PC_S))


def _blue_penalty(wavelength_nm: float) -> float:
    """Peso fototoxico por longitud de onda. El azul-UV genera ROS via
    flavinas y porfirinas endogenas; el rojo casi no. Normalizado a 1.0 en 400 nm."""
    return float(np.exp(-(max(wavelength_nm, 400.0) - 400.0) / 150.0))


def _expm(m: np.ndarray) -> np.ndarray:
    """Exponencial de matriz por escalado y cuadrado con Taylor de grado 18.

    Para las 3x3 de la cinetica basta y evita depender de SciPy. Con la norma
    escalada por debajo de 0.5, el resto de Taylor de grado 18 es < 1e-23.
    """
    norm = float(np.abs(m).sum(axis=1).max())
    squarings = max(0, int(np.ceil(np.log2(norm / 0.5)))) if norm > 0.5 else 0
    a = m / (2.0 ** squarings)
    result = np.eye(m.shape[0])
    term = np.eye(m.shape[0])
    for k in range(1, 19):
        term = term @ a / k
        result = result + term
    for _ in range(squarings):
        result = result @ result
    return result


def _propagator(op: Opsin, k_on: float, dt: float) -> np.ndarray:
    """expm(A*dt) del sistema C/O/D con k_on fijo. Columnas de A suman 0."""
    a = np.array([
        [-k_on, op.k_off, op.k_recover],
        [k_on, -op.k_off - op.k_desens, 0.0],
        [0.0, op.k_desens, -op.k_recover],
    ])
    p = _expm(a * dt)
    # A es un generador (columnas suman 0, fuera de la diagonal >= 0): exp(A dt)
    # es estocastica por columnas. Se limpia el redondeo de ~1e-16 para que la
    # masa se conserve exacta paso a paso y ninguna fraccion salga negativa.
    p = np.maximum(p, 0.0)
    return p / p.sum(axis=0, keepdims=True)


def simulate_chr2(
    irradiance_mw_mm2: float,
    wavelength_nm: float,
    pulse_hz: float,
    duty_cycle: float,
    duration_s: float = 1.0,
    *,
    opsin_name: str = DEFAULT_OPSIN,
    dt: float = DT,
) -> OpsinResponse:
    """Integra C -> O -> D -> C con el propagador EXACTO en pasos de dt = 0.1 ms.

        dC/dt = -k_on(t)*C + k_off*O + k_r*D
        dO/dt =  k_on(t)*C - k_off*O - k_d*O
        dD/dt =  k_d*O               - k_r*D      (C+O+D = 1, se conserva)

    El canal tiene DOS salidas del estado abierto: cierre rapido O->C (k_off,
    tau_off ~ 10 ms) e inactivacion lenta O->D (k_d), de la que solo se sale por
    recuperacion en oscuridad (k_r, segundos). Separarlas no es un detalle: si
    todo el flujo pasa por D, la meseta del fotocorriente cae al 1% del pico y
    el duty_cycle deja de tener efecto -- el modelo predice desensibilizacion
    total con cualquier protocolo, que es falso y rompe la mecanica de juego.

    k_on(t) = sigma_eff * flujo_fotonico * espectro(lambda) solo mientras el
    pulso esta encendido; en el hueco del ciclo de trabajo k_on = 0 y el sistema
    recupera por D -> C. Por eso pulse_hz y duty_cycle no son cosmeticos: el
    mismo promedio de potencia con duty bajo mantiene mucha menos fraccion
    desensibilizada, que es exactamente la tactica que el juego debe premiar.

    Integracion: k_on es constante a trozos (pulso encendido / apagado), asi que
    en cada paso x(t+dt) = expm(A(k_on)*dt) x(t) es la solucion exacta del
    sistema lineal, no una aproximacion. Solo hay dos matrices distintas y se
    calculan una vez. Sustituye a Euler explicito, que solo es positivo con
    dt*k_on < 1: a 10-50 mW y 0.5 mm de profundidad dt*k_on vale 1-6, C se hacia
    negativo, la proyeccion al simplex lo ocultaba y la fraccion desensibilizada
    salia hasta 18 veces menor que la real (a 300 mW/mm^2, 0.017 frente a 0.31).
    El propagador es estable para cualquier k_on, conserva C+O+D = 1 hasta el
    redondeo y sigue siendo determinista bit a bit.

    El voltaje si va con Euler: su constante de tiempo minima es
    C_MEM/(G_LEAK + g_max) ~ 6 ms, 60 veces dt.
    """
    if opsin_name not in OPSINS:
        raise KeyError(f"opsina desconocida: {opsin_name}")
    op = OPSINS[opsin_name]

    n = max(1, int(round(duration_s / dt)))
    flux = photon_flux(irradiance_mw_mm2, wavelength_nm)
    spec = action_spectrum(wavelength_nm, op)
    k_on_max = op.sigma_eff_mm2 * flux * spec

    duty = float(np.clip(duty_cycle, 0.0, 1.0))
    # pulse_hz = 0 se interpreta como iluminacion continua ponderada por duty
    if pulse_hz <= 0.0:
        gate = np.full(n, duty > 0.0, dtype=bool) if duty > 0 else np.zeros(n, dtype=bool)
        if duty > 0.0:
            k_on_series = np.where(gate, k_on_max * duty, 0.0)
        else:
            k_on_series = np.zeros(n)
    else:
        t = np.arange(n, dtype=float) * dt
        phase = np.mod(t * pulse_hz, 1.0)
        k_on_series = np.where(phase < duty, k_on_max, 0.0)

    c, o, d = 1.0, 0.0, 0.0
    vm = V_REST
    o_trace = np.empty(n)
    d_trace = np.empty(n)
    i_trace = np.empty(n)
    v_trace = np.empty(n)

    # floats de Python y no indexado de ndarray: el bucle es escalar y el acceso
    # a elementos de NumPy lo hace ~3x mas lento
    propagators = {
        float(k): tuple(float(x) for x in _propagator(op, float(k), dt).ravel())
        for k in np.unique(k_on_series)
    }
    k_list = k_on_series.tolist()
    for i in range(n):
        p00, p01, p02, p10, p11, p12, p20, p21, p22 = propagators[k_list[i]]
        c, o, d = (
            p00 * c + p01 * o + p02 * d,
            p10 * c + p11 * o + p12 * d,
            p20 * c + p21 * o + p22 * d,
        )

        # I = g*O*(Vm - E_rev); nS*mV = pA, sin factores de conversion
        i_photo = op.g_max_ns * o * (vm - op.e_rev_mv)
        # C dV/dt = -g_leak(V - V_rest) - I_photo   [pF, nS*mV=pA]
        dv = (-G_LEAK * (vm - V_REST) - i_photo) / C_MEM
        vm += dv * dt * 1e3      # dt en s -> ms para pF/nS

        o_trace[i], d_trace[i], i_trace[i], v_trace[i] = o, d, i_photo, vm

    tail = max(1, n // 5)
    peak_idx = int(np.argmax(np.abs(i_trace)))
    # despolarizacion con signo: la opsina inhibitoria da valor negativo
    dv_signed = float(v_trace[int(np.argmax(np.abs(v_trace - V_REST)))] - V_REST)

    # --- fototoxicidad: tres contribuciones independientes
    duty_eff = float(np.mean(k_on_series > 0.0))
    exposure = irradiance_mw_mm2 * 1e-3 * duration_s * duty_eff      # J/mm^2
    mu_a = _interp_optics(wavelength_nm).mu_a
    thermal_k = mu_a * (irradiance_mw_mm2 * 1e-3 * duty_eff) * duration_s / RHO_C_TISSUE
    dose_term = exposure * _blue_penalty(wavelength_nm)
    tox = (
        0.55 * (dose_term / (dose_term + 0.02))        # dosis radiante ponderada
        + 0.30 * float(np.mean(d_trace))               # tiempo en desensibilizado
        + 0.15 * (thermal_k / (thermal_k + 1.0))       # carga termica
    )

    return OpsinResponse(
        opsin=op.name,
        irradiance_mw_mm2=float(irradiance_mw_mm2),
        photon_flux=flux,
        spectral_efficiency=spec,
        peak_current_pa=float(i_trace[peak_idx]),
        steady_current_pa=float(np.mean(i_trace[-tail:])),
        charge_transfer_pc=float(np.sum(np.abs(i_trace)) * dt),  # pA*s = pC, sin factor
        duration_s=float(duration_s),
        peak_open_fraction=float(np.max(o_trace)),
        mean_desensitized_fraction=float(np.mean(d_trace)),
        peak_depolarization_mv=dv_signed,
        spike_threshold_crossed=bool(np.max(v_trace) >= SPIKE_THRESHOLD),
        phototoxicity_index=float(np.clip(tox, 0.0, 1.0)),
        thermal_delta_k=float(thermal_k),
        radiant_exposure_j_mm2=float(exposure),
        n_steps=n,
        e_rev_mv=op.e_rev_mv,
    )


# -------------------------------------------- 3. emision mecano-bioluminiscente
@dataclass(frozen=True)
class BioluminescentEmission:
    photons_per_cell_s: float
    local_irradiance_mw_mm2: float
    mechano_open_fraction: float
    substrate_saturation: float
    wavelength_nm: float
    activates_opsin: bool
    deficit_log10: float       # log10(I_necesaria / I_emitida); 0 = justo al umbral


def bioluminescent_emission(
    mechano_shear_stress: float,
    luciferin_conc: float,
    *,
    opsin_name: str = DEFAULT_OPSIN,
    emitter_density_mm3: float = BL_EMITTER_DENSITY,
    vmax_photons_s: float = BL_VMAX_PHOTONS_S,
    half_activation_mw_mm2: float = 0.1,
) -> BioluminescentEmission:
    """Emision a 475 nm por luciferina-luciferasa con compuerta mecanosensible.

        apertura = tau^h / (K50^h + tau^h)        (Hill, tipo Piezo1)
        saturacion = [Luc] / (Km + [Luc])          (Michaelis-Menten)
        v = Vmax * apertura * saturacion            fotones/s/celula

    La fuente es DISTRIBUIDA, no puntual: el tejido emisor se trata como una
    losa de espesor efectivo 1/mu_eff(475) (mas alla de eso la propia emision
    se reabsorbe), asi que

        I_local = v * E_foton * densidad_emisores / mu_eff(475)

    Esto NO esta ajustado para que el mecanismo funcione, y por eso devuelve
    deficit_log10: con valores de luciferasa realistas (1e6 fotones/s/celula,
    1e5 celulas/mm^3) la irradiancia local queda unos 3-4 ordenes por debajo de
    la media activacion de ChR2. El acoplamiento mecano-optogenetico sin laser
    es real pero exige amplificar: mas densidad de emisor, luciferasa de alto
    rendimiento o una opsina ultrasensible. Es una decision de diseno de juego,
    no un numero que deba maquillarse aqui.
    """
    tau = max(0.0, float(mechano_shear_stress))
    open_frac = tau**BL_SHEAR_HILL / (BL_SHEAR_K50**BL_SHEAR_HILL + tau**BL_SHEAR_HILL) if tau > 0 else 0.0
    sat = max(0.0, float(luciferin_conc)) / (BL_KM_UM + max(0.0, float(luciferin_conc)))
    v = vmax_photons_s * open_frac * sat

    e_photon = H_PLANCK * C_LIGHT / (BL_LAMBDA_NM * 1e-9)
    mu = mu_effective(BL_LAMBDA_NM)
    i_local_w = v * e_photon * emitter_density_mm3 / mu       # W/mm^2
    i_local = i_local_w * 1e3                                 # mW/mm^2

    spec = action_spectrum(BL_LAMBDA_NM, OPSINS[opsin_name])
    needed = half_activation_mw_mm2 / max(spec, 1e-6)
    deficit = float(np.log10(needed / i_local)) if i_local > 0 else float("inf")

    return BioluminescentEmission(
        photons_per_cell_s=float(v),
        local_irradiance_mw_mm2=float(i_local),
        mechano_open_fraction=float(open_frac),
        substrate_saturation=float(sat),
        wavelength_nm=BL_LAMBDA_NM,
        activates_opsin=bool(i_local >= needed),
        deficit_log10=deficit,
    )


# ------------------------------------------------------------------ fachada
@dataclass(frozen=True)
class PhotobiologyReadout:
    """Lo que el resto del sistema consume. Una sola estructura, plana."""

    modality: Literal["optogenetic", "mechano_bioluminescent"]
    opsin: str
    wavelength_nm: float
    effective_irradiance_mw_mm2: float
    total_irradiance_mw_mm2: float      # externa + bioluminiscente
    response: OpsinResponse
    emission: BioluminescentEmission | None
    warnings: tuple[str, ...]

    @property
    def activation_drive(self) -> float:
        return self.response.activation_drive

    def to_columns(self) -> dict:
        """Covariables fisicas para el parquet. Nombres estables: son columnas."""
        r = self.response
        e = self.emission
        return {
            "opt_modality": self.modality,
            "opt_opsin": self.opsin,
            "opt_wavelength_nm": float(self.wavelength_nm),
            "opt_irradiance_eff_mw_mm2": float(self.effective_irradiance_mw_mm2),
            "opt_irradiance_total_mw_mm2": float(self.total_irradiance_mw_mm2),
            "opt_spectral_efficiency": float(r.spectral_efficiency),
            "opt_peak_current_pa": float(r.peak_current_pa),
            "opt_charge_transfer_pc": float(r.charge_transfer_pc),
            "opt_delta_vm_mv": float(r.peak_depolarization_mv),
            "opt_hyperpolarizing": bool(r.is_hyperpolarizing),
            "opt_spike_crossed": bool(r.spike_threshold_crossed),
            "opt_peak_open_fraction": float(r.peak_open_fraction),
            "opt_desens_fraction": float(r.mean_desensitized_fraction),
            "opt_phototoxicity": float(r.phototoxicity_index),
            "opt_thermal_delta_k": float(r.thermal_delta_k),
            "opt_activation_drive": float(self.activation_drive),
            "bl_photons_per_cell_s": None if e is None else float(e.photons_per_cell_s),
            "bl_irradiance_mw_mm2": None if e is None else float(e.local_irradiance_mw_mm2),
            "bl_mechano_open_fraction": None if e is None else float(e.mechano_open_fraction),
            "bl_activates_opsin": None if e is None else bool(e.activates_opsin),
            "bl_deficit_log10": None if e is None else (
                None if not np.isfinite(e.deficit_log10) else float(e.deficit_log10)
            ),
        }


def solve_photobiology(
    *,
    modality: Literal["optogenetic", "mechano_bioluminescent"],
    wavelength_nm: float,
    power_mw: float,
    pulse_hz: float,
    duty_cycle: float,
    tissue_depth_mm: float,
    mechano_shear_stress: float = 0.0,
    luciferin_conc: float = 0.0,
    opsin_name: str = DEFAULT_OPSIN,
    duration_s: float = 1.0,
) -> PhotobiologyReadout:
    """Punto de entrada unico: parametros del jugador -> lectura fisica completa.

    En modalidad mechano_bioluminescent la potencia externa se ignora por
    definicion (no hay laser): la unica fuente es la emision interna a 475 nm,
    que es lo que permite llegar a profundidad arbitraria sin fibra.
    """
    warnings: list[str] = []
    emission: BioluminescentEmission | None = None

    if modality == "mechano_bioluminescent":
        emission = bioluminescent_emission(
            mechano_shear_stress, luciferin_conc, opsin_name=opsin_name
        )
        i_ext = 0.0
        i_total = emission.local_irradiance_mw_mm2
        lam = BL_LAMBDA_NM
        if power_mw > 0.0:
            warnings.append("power_mw ignorado: la modalidad mecano-bioluminiscente no usa laser externo")
        if not emission.activates_opsin:
            warnings.append(
                f"emision subumbral: faltan {emission.deficit_log10:.1f} ordenes de magnitud "
                "para la media activacion de la opsina"
            )
    else:
        i_ext = effective_irradiance(power_mw, wavelength_nm, tissue_depth_mm)
        emission = (
            bioluminescent_emission(mechano_shear_stress, luciferin_conc, opsin_name=opsin_name)
            if (mechano_shear_stress > 0.0 and luciferin_conc > 0.0) else None
        )
        i_total = i_ext + (emission.local_irradiance_mw_mm2 if emission else 0.0)
        lam = wavelength_nm
        spec = action_spectrum(wavelength_nm, OPSINS[opsin_name])
        if spec < 0.1:
            warnings.append(
                f"lambda={wavelength_nm:.0f} nm fuera del espectro de accion de {opsin_name} "
                f"(eficiencia {spec:.2%})"
            )
        if tissue_depth_mm > 1.0 and wavelength_nm < 550.0:
            warnings.append(
                f"azul a {tissue_depth_mm:.1f} mm: la irradiancia cae a {i_ext:.3g} mW/mm^2; "
                "considera una opsina de desplazamiento rojo"
            )

    response = simulate_chr2(
        i_total, lam, pulse_hz, duty_cycle, duration_s, opsin_name=opsin_name
    )
    if response.phototoxicity_index > 0.6:
        warnings.append(f"fototoxicidad alta: {response.phototoxicity_index:.2f}")
    if response.mean_desensitized_fraction > 0.5:
        warnings.append(
            "opsina mayoritariamente desensibilizada: baja el duty_cycle o la frecuencia"
        )

    return PhotobiologyReadout(
        modality=modality,
        opsin=opsin_name,
        wavelength_nm=lam,
        effective_irradiance_mw_mm2=i_ext,
        total_irradiance_mw_mm2=i_total,
        response=response,
        emission=emission,
        warnings=tuple(warnings),
    )


# nombres de las columnas fisicas, en orden; lo importa biolab/dataset.py
OPTICS_COLUMNS: tuple[str, ...] = (
    "opt_modality", "opt_opsin", "opt_wavelength_nm", "opt_irradiance_eff_mw_mm2",
    "opt_irradiance_total_mw_mm2", "opt_spectral_efficiency", "opt_peak_current_pa",
    "opt_charge_transfer_pc", "opt_delta_vm_mv", "opt_hyperpolarizing", "opt_spike_crossed",
    "opt_peak_open_fraction", "opt_desens_fraction", "opt_phototoxicity",
    "opt_thermal_delta_k", "opt_activation_drive", "bl_photons_per_cell_s",
    "bl_irradiance_mw_mm2", "bl_mechano_open_fraction", "bl_activates_opsin",
    "bl_deficit_log10",
)
