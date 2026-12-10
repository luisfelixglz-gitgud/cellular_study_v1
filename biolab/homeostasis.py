"""Capa fisiologica de organismo vivo: tres stocks acoplados por recurso compartido.

Vive en su propio modulo y NO dentro de adapter_v2.py por una razon concreta:
adapter_v2 es el traductor entre dos contratos, y meterle 400 lineas de dinamica
de estado lo convertiria en el sitio donde vive todo. La INTEGRACION si ocurre en
adapter_v2 (que es lo pedido): aqui esta la clase, alli el cableado.

El acoplamiento que importa, y el motivo de que los tres stocks esten en la misma
clase y no en tres:

    corriente ionica -> gasto de ATP -> menos ATP -> menos detoxificacion
    -> mas carga toxica -> mas demanda de bombeo -> mas gasto de ATP

Es una espiral con realimentacion positiva y es la unica forma de que "el jugador
se quedo sin energia" sea una consecuencia y no un numero puesto a mano.

EPISTASIS FISIOLOGICA. La atenuacion transcripcional se calcula POR BRAZO desde
su propio estado energetico, no como un multiplicador global: el combo gasta mas
ATP que cada efecto simple, asi que se atenua mas, y el residual
r = delta(AB) - [delta(A)+delta(B)] recoge competencia real por recurso
compartido (carga metabolica). Es un mecanismo documentado en biologia sintetica,
no un artefacto. Contrastar con photo_stress_gain en adapter_v2, que SI es un
multiplicador global y por eso se aplica simetrico a ambos brazos: aplicar algo
global solo al combo fabricaria epistasis de la nada.

Unidades: stocks normalizados [0,1]; ATP en fracciones del pool celular; turnos
discretos (el juego es por turnos, no hay integracion sub-turno).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

# ------------------------------------------------------------------ paneles
MITO_GENES: tuple[str, ...] = ("MT-ND1", "MT-CO1", "MT-ATP6")
ANTIOX_GENES: tuple[str, ...] = ("GSTM1", "NQO1", "SOD2")
CYTOKINE_GENES: tuple[str, ...] = ("IL6", "TNF", "NFKB1")
HORMONE_RECEPTORS: Mapping[str, str] = {"cortisol": "NR3C1", "insulin": "INSR", "t3": "THRB"}

PHYSIOLOGY_GENES: tuple[str, ...] = MITO_GENES + ANTIOX_GENES + tuple(HORMONE_RECEPTORS.values())

# ------------------------------------------------------------- constantes
ATP_POOL_MOLECULES = 1.0e9      # moleculas de ATP en una celula de mamifero
ELEMENTARY_CHARGE = 1.602176634e-19   # C
NA_K_STOICHIOMETRY = 3.0        # 3 Na+ extruidos por ATP hidrolizado
C_SYNTH = 0.004                 # coste de sintesis proteica por unidad de sum|delta|
C_DETOX = 0.60                  # coste de ATP por unidad de toxina bombeada
# Recarga maxima por turno, en EQUIVALENTES DE POOL. Es >1 a proposito: una celula
# de mamifero recambia su pool de ATP en segundos, asi que con un turno del orden
# de 1 s la capacidad de sintesis es varios pools, no una fraccion. Con 0.35 (el
# valor que puse primero) el ATP caia a 0 en el turno 1 ante cualquier estimulo
# optico serio y no volvia: un acantilado absorbente, no una espiral. El limite
# real al acumulado lo pone el factor (1 - atp_stock), no esta constante.
ATP_SYNTH_MAX = 1.20
ATP_K_DETOX = 0.20             # Michaelis: ATP al que la detoxificacion va a media velocidad
DETOX_RATE_MAX = 0.45           # fraccion de la carga toxica drenable por turno
TOXIC_FROM_CHEM = 0.18          # por perturbacion quimica a intensidad 1
TOXIC_FROM_ROS = 0.55           # por unidad de indice de fototoxicidad
TOXIC_FROM_BOSS = 0.30          # por unidad de dano normalizado de boss
TOXIC_SYNTH_PENALTY = 0.35      # cuanto frena la carga toxica la sintesis de ATP

CDR_THRESHOLD = 0.75            # carga toxica que activa la respuesta de peligro celular
CDR_CYTOKINE_GAIN = 1.8         # amplificacion de citocinas en modo de peligro
CDR_SURVIVAL_PENALTY = 0.35     # recorte del margen de supervivencia en el forecast
COLLAPSE_SURVIVAL_PENALTY = 0.25  # suelo de recorte cuando hay colapso homeostatico
# Tension energetica: fraccion de la capacidad de sintesis que el turno consume.
# Por debajo de STRAIN_FREE la celula absorbe el gasto sin penalizar la
# transcripcion; por encima, la respuesta se recorta de forma gradual.
STRAIN_FREE = 0.50
ATTENUATION_FLOOR = 0.02   # suelo del producto de factores limitantes
# Ganancia del control de sintesis: la celula repone una FRACCION del deficit por
# turno, no todo. Con ganancia 1 el pool se rellena entero cada turno, queda
# clavado en 1.0 y desaparece toda la dinamica del stock -- sin dinamica no hay
# oscilacion posible por mucho retardo que tenga el eje endocrino. El equilibrio
# queda en atp* = 1 - coste*(1-g)/g, o sea un estado sostenido por debajo del
# maximo cuyo nivel depende del gasto: es lo que da el margen que el jugador
# gestiona.
ATP_SYNTH_GAIN = 0.65

ATP_COLLAPSE = 0.20
TOXIC_COLLAPSE = 0.90



# --------------------------------------------------------------- hormonas
@dataclass(frozen=True)
class HormoneSpec:
    """Un modulador endocrino. Los efectos no son simetricos a proposito.

    T3 es el caso interesante: sube la tasa metabolica, NO la eficiencia, asi que
    aumenta a la vez la sintesis y los costes. Un jugador que lo use para salir de
    un deficit de ATP puede empeorarlo si ya esta gastando mucho.
    """

    name: str
    default_delay_turns: int
    atp_synth_gain: float       # multiplicador de la sintesis de ATP
    cost_gain: float            # multiplicador de TODOS los costes de ATP
    receptor_sensitivity: float  # multiplicador de la respuesta transcripcional
    antiinflammatory: float     # 0 = nada, 1 = suprime del todo la respuesta de peligro
    decay_turns: float          # constante de tiempo de la caida del efecto


HORMONES: Mapping[str, HormoneSpec] = {
    # glucocorticoide: moviliza energia y desensibiliza receptores; antiinflamatorio
    "cortisol": HormoneSpec("cortisol", 2, 1.25, 1.00, 0.80, 0.60, 3.0),
    # insulina: captacion de glucosa, sensibiliza; accion rapida
    "insulin": HormoneSpec("insulin", 1, 1.35, 1.00, 1.15, 0.00, 2.0),
    # hormona tiroidea: receptor nuclear, lenta; sube tasa metabolica, no eficiencia
    "t3": HormoneSpec("t3", 4, 1.40, 1.30, 1.10, 0.00, 6.0),
}


@dataclass(frozen=True)
class HormoneDose:
    hormone: str
    level: float                 # (0,1]
    applied_turn: int
    delay_turns: int

    def __post_init__(self):
        # La API ya acota estos valores; esto protege a quien llama al motor
        # directamente (scripts, tests). Medido: nivel NaN dejaba el ATP en 0 sin
        # avisar, nivel 50 daba ganancia 18.5 y un retardo negativo hacia actuar
        # la dosis antes de aplicarla.
        if not (math.isfinite(self.level) and 0.0 < self.level <= 1.0):
            raise ValueError(f"nivel de dosis fuera de (0, 1]: {self.level}")
        if self.delay_turns < 0:
            raise ValueError(f"retardo negativo: {self.delay_turns}")

    @property
    def fire_turn(self) -> int:
        return self.applied_turn + self.delay_turns


# Orden canonico de los ejes endocrinos. Fija el nombre de las columnas del
# parquet, asi que no se reordena ni se renombra sin bump de DATASET_VERSION.
AXES: Mapping[str, str] = {
    "cortisol": "cortisol_axis_mod",
    "insulin": "insulin_axis_mod",
    "t3": "thyroid_axis_mod",
}


@dataclass(frozen=True)
class HormoneModifier:
    """Efecto endocrino neto ya resuelto para un turno.

    `occupancy` es la aportacion de CADA eje por separado, en [0,1]: nivel de la
    dosis por su decaimiento, 0 si el eje no esta actuando (o aun esta en el
    retardo). Es la senal que va al parquet.
    """

    atp_synth_gain: float = 1.0
    cost_gain: float = 1.0
    receptor_sensitivity: float = 1.0
    antiinflammatory: float = 0.0
    active: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    occupancy: Mapping[str, float] = field(default_factory=dict)

    @property
    def scalar(self) -> float:
        """Resumen de una cifra, SOLO para HUD. Se conserva por compatibilidad y
        esta deliberadamente marcado como con perdida:

        (gain_atp * sens / cost)^0.5 se CANCELA para el cortisol, que sube la
        sintesis a 1.25 y baja la sensibilidad a 0.80 -> (1.25*0.80)^0.5 = 1.0.
        Medido en partida: la columna marcaba 1.005 mientras el eje movia el ATP
        de 0.351 a 0.645. Un modelo entrenado sobre este escalar no veria el
        cortisol en absoluto. Para entrenar: usa axis_modifiers() y los tres
        gains mecanisticos, no esto.
        """
        return float((self.atp_synth_gain * self.receptor_sensitivity / self.cost_gain) ** 0.5)

    def axis_modifiers(self) -> dict[str, float]:
        """Un valor por eje, con el nombre de columna del parquet. Sin colapsar:
        tres ejes independientes no caben en un escalar sin perder senal."""
        return {col: float(self.occupancy.get(h, 0.0)) for h, col in AXES.items()}


# ------------------------------------------------------------------ estado
@dataclass(frozen=True)
class HomeostasisState:
    turn: int = 0
    atp_stock: float = 1.0
    toxic_load: float = 0.0
    cell_danger_response: bool = False
    homeostatic_collapse: bool = False
    doses: tuple[HormoneDose, ...] = ()

    def with_dose(self, dose: HormoneDose) -> "HomeostasisState":
        return replace(self, doses=self.doses + (dose,))


@dataclass(frozen=True)
class TurnCost:
    """Desglose del gasto de ATP del turno. Auditable: si el ATP se hunde, esto
    dice por donde se fue.

    En HomeostasisResult hay dos: `cost` es lo PAGADO (lo que sale del pool, y lo
    unico que entra en el balance) y `cost_demanded` lo que el turno pidio. Solo
    difieren cuando no hay ATP para todo; la diferencia es `atp_deficit`.
    """

    ionic: float = 0.0
    synthesis: float = 0.0
    detox: float = 0.0

    @property
    def total(self) -> float:
        return self.ionic + self.synthesis + self.detox


@dataclass(frozen=True)
class HomeostasisResult:
    state_in: HomeostasisState
    state_out: HomeostasisState
    cost: TurnCost
    atp_synthesized: float
    synthesis_gain: float
    detox_rate: float
    toxic_influx: float
    toxic_drained: float
    hormone: HormoneModifier
    mito_capacity: float
    antiox_capacity: float
    transcriptional_attenuation: float
    energetic_strain: float
    synthesis_capacity: float
    cytokine_gain: float
    survival_penalty: float
    warnings: tuple[str, ...] = ()
    # Cierre de los balances. Con ellos, por turno y sin redondeos de clip:
    #   atp_out   = atp_in   + atp_synthesized - cost.total
    #   toxic_out = toxic_in + toxic_influx    - toxic_drained - toxic_overflow
    cost_demanded: TurnCost = TurnCost()
    atp_deficit: float = 0.0       # demanda que no se pudo pagar
    toxic_overflow: float = 0.0    # carga por encima de la capacidad (1.0), expulsada


# ------------------------------------------------------------------ motor
def _require_finite(**values: float) -> None:
    bad = {k: v for k, v in values.items() if not math.isfinite(float(v))}
    if bad:
        raise ValueError(f"entradas no finitas en homeostasis.step: {bad}")


class CellularHomeostasisEngine:
    """Tres stocks acoplados, avanzados un turno a la vez.

    Sin estado propio mutable: `step` toma un HomeostasisState y devuelve otro.
    Eso lo hace trivialmente reproducible, serializable al parquet y seguro para
    evaluar varios brazos (simple A, simple B, combo AB) desde el MISMO estado de
    partida, que es exactamente lo que el calculo de residuales necesita.
    """

    def __init__(self, basal_profile: Mapping[str, float]):
        self.basal = dict(basal_profile)
        self._warnings: list[str] = []
        self.mito_capacity = self._panel_capacity(MITO_GENES, "mitocondrial")
        self.antiox_capacity = self._panel_capacity(ANTIOX_GENES, "antioxidante")

    # -- capacidades derivadas del Source
    def _panel_capacity(self, genes: Sequence[str], label: str) -> float:
        """Capacidad [0,2] = expresion media del panel / mediana del perfil.

        Normalizar por la MEDIANA del propio perfil y no por una constante hace
        la cifra comparable entre lineas celulares con profundidad de secuenciacion
        distinta, que es el error clasico al leer expresion absoluta.
        """
        present = [g for g in genes if g in self.basal]
        if not present:
            self._warnings.append(
                f"panel {label} ausente del Source ({', '.join(genes)}): "
                "se usa capacidad neutra 1.0 y la fisiologia queda sin anclar al perfil"
            )
            return 1.0
        if len(present) < len(genes):
            self._warnings.append(
                f"panel {label} incompleto, faltan {sorted(set(genes) - set(present))}"
            )
        ref = float(np.median(list(self.basal.values())))
        if ref <= 0.0:
            return 1.0
        return float(np.clip(np.mean([self.basal[g] for g in present]) / ref, 0.0, 2.0))

    # -- coste ionico: la unica constante que NO esta inventada
    @staticmethod
    def ionic_atp_cost(charge_transfer_pc: float) -> float:
        """Fraccion del pool de ATP gastada en reequilibrar la carga que entro
        por la opsina.

            iones = Q / e              (Q en C)
            ATP   = iones / 3          (estequiometria de la Na+/K+-ATPasa)
            coste = ATP / pool

        Con Q = 100 pC salen ~2.1e8 ATP sobre un pool de ~1e9: el 21% de la
        reserva en un solo turno de estimulo. Ese numero sale de la fisica y de la
        estequiometria, no de un ajuste, y es lo que hace que la optogenetica
        agresiva tenga un precio energetico real.
        """
        if charge_transfer_pc <= 0.0:
            return 0.0
        ions = abs(charge_transfer_pc) * 1e-12 / ELEMENTARY_CHARGE
        return float(ions / NA_K_STOICHIOMETRY / ATP_POOL_MOLECULES)

    # -- eje endocrino
    def resolve_hormones(self, state: HomeostasisState, turn: int) -> HormoneModifier:
        """Resuelve el eje en `turn`: una dosis actua desde applied_turn + delay y
        decae exponencialmente despues. El retardo es lo que genera oscilacion:
        un eje que corrige con k turnos de desfase sobrepasa el objetivo.
        """
        active: list[str] = []
        pending: list[str] = []
        occupancy: dict[str, float] = {h: 0.0 for h in HORMONES}
        for d in state.doses:
            spec = HORMONES.get(d.hormone)
            if spec is None:
                continue
            if turn < d.fire_turn:
                pending.append(d.hormone)
                continue
            elapsed = turn - d.fire_turn
            w = float(d.level * np.exp(-elapsed / max(spec.decay_turns, 1e-9)))
            if w < 1e-3:
                continue
            active.append(d.hormone)
            # varias dosis del mismo eje se acumulan en ocupacion, acotadas a 1
            occupancy[d.hormone] = min(1.0, occupancy[d.hormone] + w)
        # Los efectos salen de la ocupacion YA ACOTADA, una vez por eje. Antes se
        # multiplicaban dosis a dosis: 8 dosis de insulina daban ganancia 11 y
        # 20 dosis, 404, aunque la ocupacion marcara 1. Interpolacion lineal entre
        # neutro (1.0) y el efecto pleno: una ocupacion de 0.5 hace la mitad del
        # efecto. Con una sola dosis el resultado es identico al anterior.
        gain_atp = gain_cost = sens = 1.0
        anti = 0.0
        for name, spec in HORMONES.items():
            occ = occupancy[name]
            if occ <= 0.0:
                continue
            gain_atp *= 1.0 + occ * (spec.atp_synth_gain - 1.0)
            gain_cost *= 1.0 + occ * (spec.cost_gain - 1.0)
            sens *= 1.0 + occ * (spec.receptor_sensitivity - 1.0)
            anti = max(anti, occ * spec.antiinflammatory)
        return HormoneModifier(gain_atp, gain_cost, sens, float(np.clip(anti, 0.0, 1.0)),
                               tuple(dict.fromkeys(active)), tuple(dict.fromkeys(pending)),
                               occupancy)

    @staticmethod
    def prune_doses(doses: Sequence[HormoneDose], turn: int) -> tuple[HormoneDose, ...]:
        """Quita las dosis YA DISPARADAS cuyo peso ha caido por debajo del umbral
        de actividad. Una dosis pendiente tiene peso 0 hasta dispararse, asi que
        podar por peso sin mirar fire_turn borraria un T3 con retardo 12."""
        keep = []
        for d in doses:
            spec = HORMONES.get(d.hormone)
            if spec is None:
                continue
            if turn < d.fire_turn:
                keep.append(d)
                continue
            w = d.level * math.exp(-(turn - d.fire_turn) / max(spec.decay_turns, 1e-9))
            if w >= 1e-3:
                keep.append(d)
        return tuple(keep)

    # -- atenuacion transcripcional
    @staticmethod
    def attenuation(atp: float, toxic: float, receptor_sensitivity: float = 1.0,
                    strain: float = 0.0) -> float:
        """Factor [0,1+] que multiplica la respuesta transcripcional.

        TRES limitaciones independientes y una ganancia. La tercera, `strain`, es
        la que hace que el acoplamiento se note en juego normal: la carga
        metabolica es un fenomeno de FLUJO, no de stock. Una celula que consume el
        95% de su capacidad de sintesis esta tensionada aunque su pool de ATP
        marque lleno, porque no le queda margen para nada mas. Mirando solo el
        stock, la atenuacion valia 1.000 en toda jugada no letal y la epistasis
        fisiologica solo aparecia justo en el acantilado del colapso.
          - energia: la transcripcion y la traduccion son caras; por debajo de
            ATP_COLLAPSE el factor cae rapido, no de golpe (un escalon haria que
            el residual saltara de forma discontinua y el z robusto lo leyera como
            hallazgo).
          - toxicidad: por encima de TOXIC_COLLAPSE la maquinaria esta danada.
          - sensibilidad de receptor: la hormona puede subirla por encima de 1.
          - tension: coste del turno / capacidad de sintesis, con franquicia.
        """
        atp_factor = float(np.clip(atp / (atp + ATP_COLLAPSE), 0.0, 1.0)) / (1.0 / (1.0 + ATP_COLLAPSE))
        atp_factor = max(float(np.clip(atp_factor, 0.0, 1.0)), 0.05)
        toxic_factor = float(np.clip(1.0 - max(0.0, toxic - 0.5) / (TOXIC_COLLAPSE - 0.5 + 1e-9), 0.0, 1.0))
        strain_factor = 1.0
        if strain > STRAIN_FREE:
            strain_factor = float(np.clip(
                1.0 - (strain - STRAIN_FREE) / (1.0 - STRAIN_FREE), 0.05, 1.0))
        toxic_factor = max(toxic_factor, 0.05)
        # El suelo va en el PRODUCTO, no por factor: con tres factores a 0.05 el
        # producto caia a 1e-4 y el vector quedaba practicamente borrado -> residual
        # degenerado y la cascada de escala robusta devolviendo z=0 para todo. Una
        # celula colapsada sigue transcribiendo algo.
        # El suelo va DESPUES de la sensibilidad del receptor: aplicado antes, el
        # cortisol (0.80) bajaba el factor a 0.017 y, con dosis apiladas, a 0.0002.
        return float(max(atp_factor * toxic_factor * strain_factor * receptor_sensitivity,
                         ATTENUATION_FLOOR))

    # -- un turno
    def step(
        self,
        state: HomeostasisState,
        *,
        residual_magnitude: float,
        charge_transfer_pc: float = 0.0,
        phototoxicity: float = 0.0,
        chemical_burden: float = 0.0,
        boss_damage: float = 0.0,
        new_doses: Iterable[HormoneDose] = (),
    ) -> HomeostasisResult:
        """Avanza un turno. `residual_magnitude` es sum|delta| de la respuesta
        transcripcional ANTES de atenuar: es el trabajo que la celula intenta
        hacer, y lo que intenta es lo que cuesta.

        Cualquier entrada no finita lanza ValueError: un NaN que entra aqui sale
        como ATP 0 o como atenuacion NaN, en silencio.
        """
        new_doses = tuple(new_doses)
        _require_finite(
            atp_stock=state.atp_stock, toxic_load=state.toxic_load,
            residual_magnitude=residual_magnitude, charge_transfer_pc=charge_transfer_pc,
            phototoxicity=phototoxicity, chemical_burden=chemical_burden,
            boss_damage=boss_damage,
        )

        turn = state.turn + 1
        st = state
        for d in new_doses:
            st = st.with_dose(d)

        horm = self.resolve_hormones(st, turn)

        # --- entrada de toxicidad
        influx = (
            TOXIC_FROM_CHEM * max(0.0, chemical_burden)
            + TOXIC_FROM_ROS * max(0.0, phototoxicity)
            + TOXIC_FROM_BOSS * max(0.0, boss_damage)
        )
        # Acumular, drenar y SOLO ENTONCES acotar. Recortar a 1.0 antes de drenar
        # convertia la detoxificacion en una fraccion de un valor ya truncado, y el
        # punto fijo quedaba en influx_truncado*(1-tasa) = 0.66: por debajo del
        # umbral de 0.75, asi que la respuesta de peligro era INALCANZABLE a ATP
        # pleno por mucha carga que metiera el jugador.
        toxic_in = float(max(0.0, st.toxic_load))
        toxic_pre = toxic_in + influx

        # --- detoxificacion: limitada por ATP por DOS vias
        #     1) la tasa depende del ATP (saturacion de Michaelis)
        #     2) el bombeo se paga, y no se puede pagar mas de lo que hay
        atp_in = float(max(0.0, st.atp_stock))
        atp_availability = atp_in / (atp_in + ATP_K_DETOX)
        detox_rate = float(DETOX_RATE_MAX * self.antiox_capacity * atp_availability)
        desired = min(detox_rate * toxic_pre, toxic_pre)
        budget = atp_in / (C_DETOX * horm.cost_gain + 1e-9)
        drained_wanted = float(min(desired, budget))

        # --- demanda de ATP del turno
        demanded = TurnCost(
            ionic=self.ionic_atp_cost(charge_transfer_pc) * horm.cost_gain,
            synthesis=C_SYNTH * max(0.0, residual_magnitude) * horm.cost_gain,
            detox=C_DETOX * drained_wanted * horm.cost_gain,
        )

        # --- capacidad de sintesis. Se evalua con la toxina que quedaria tras el
        #     drenaje deseado: es la carga con la que la mitocondria trabaja.
        capacity = float(
            ATP_SYNTH_MAX
            * self.mito_capacity
            * horm.atp_synth_gain
            * max(0.0, 1.0 - TOXIC_SYNTH_PENALTY * min(1.0, toxic_pre - drained_wanted))
        )
        # La celula sintetiza A DEMANDA, hasta su capacidad: repone una fraccion
        # `gain` del deficit que dejaria la demanda. Una celula llena no deja de
        # fosforilar; mantiene el pool porque la sintesis iguala al consumo.
        # La senal anabolica sube la GANANCIA del control, no solo el techo.
        gain = float(np.clip(ATP_SYNTH_GAIN * horm.atp_synth_gain, 0.0, 0.98))
        atp_mid = atp_in - demanded.total
        synth = float(min(capacity, gain * max(0.0, 1.0 - atp_mid)))

        # --- pago. Se paga como mucho lo que hay (stock + lo sintetizado). Si no
        #     llega, TODAS las partidas se racionan en la misma proporcion: no hay
        #     prioridad biologica defendible entre bombear iones y detoxificar, y
        #     una prioridad arbitraria seria un parametro oculto. Antes el deficit
        #     se borraba con clip(atp, 0, 1): el ATP salia de la nada y el TurnCost
        #     reportaba un gasto que nadie pago.
        available = atp_in + synth
        if demanded.total > available and demanded.total > 0.0:
            ratio = available / demanded.total
        else:
            ratio = 1.0
        drained = drained_wanted * ratio
        cost = TurnCost(
            ionic=demanded.ionic * ratio,
            synthesis=demanded.synthesis * ratio,
            detox=C_DETOX * drained * horm.cost_gain,
        )
        deficit = float(max(0.0, demanded.total - cost.total))
        # max(0, .) solo absorbe redondeo de 1 ulp cuando ratio < 1
        atp_out = float(max(0.0, atp_in + synth - cost.total))

        # --- toxina: lo que pasa de la capacidad no se borra, se contabiliza
        toxic_raw = toxic_pre - drained
        overflow = float(max(0.0, toxic_raw - 1.0))
        toxic_out = float(toxic_raw - overflow)

        # --- banderas
        cdr = bool(toxic_out > CDR_THRESHOLD)
        collapse = bool(atp_out < ATP_COLLAPSE or toxic_out > TOXIC_COLLAPSE)
        cyt_gain = 1.0
        surv_pen = 0.0
        if cdr:
            # la hormona antiinflamatoria amortigua, no cancela
            damp = 1.0 - horm.antiinflammatory
            cyt_gain = 1.0 + (CDR_CYTOKINE_GAIN - 1.0) * damp
            surv_pen = CDR_SURVIVAL_PENALTY * damp
        if collapse:
            # el suelo por colapso vive AQUI y no en el consumidor del forecast:
            # si no, survival_penalty reportaba 0.00 mientras el umbral si se
            # recortaba, y la columna del parquet contradecia a la serie
            surv_pen = max(surv_pen, COLLAPSE_SURVIVAL_PENALTY)

        # la tension es de DEMANDA: una celula que no puede pagar esta mas
        # tensionada, no menos
        strain = float(demanded.total / (capacity + 1e-9))
        atten = self.attenuation(atp_out, toxic_out, horm.receptor_sensitivity, strain)

        warns = list(self._warnings)
        if collapse:
            warns.append(
                f"colapso homeostatico: atp={atp_out:.3f} toxic={toxic_out:.3f} "
                f"-> respuesta transcripcional atenuada a {atten:.2f}x"
            )
        if cdr:
            warns.append(f"respuesta de peligro celular activa (toxic={toxic_out:.3f})")
        if desired > budget + 1e-12 or ratio < 1.0:
            warns.append(
                "detoxificacion limitada por ATP: no hay energia para bombear toda la carga"
            )
        if deficit > 0.0:
            warns.append(
                f"deficit de ATP: se pidieron {demanded.total:.3f} pools y solo se "
                f"pagaron {cost.total:.3f}; todas las partidas racionadas a {ratio:.2f}"
            )
        if overflow > 0.0:
            warns.append(f"carga toxica por encima de la capacidad: {overflow:.3f} expulsada")

        return HomeostasisResult(
            state_in=state,
            state_out=HomeostasisState(
                turn=turn, atp_stock=atp_out, toxic_load=toxic_out,
                cell_danger_response=cdr, homeostatic_collapse=collapse,
                doses=self.prune_doses(st.doses, turn),
            ),
            cost=cost,
            atp_synthesized=synth,
            synthesis_gain=gain,
            detox_rate=detox_rate,
            toxic_influx=influx,
            toxic_drained=drained,
            hormone=horm,
            mito_capacity=self.mito_capacity,
            antiox_capacity=self.antiox_capacity,
            transcriptional_attenuation=atten,
            energetic_strain=strain,
            synthesis_capacity=capacity,
            cytokine_gain=cyt_gain,
            survival_penalty=surv_pen,
            warnings=tuple(dict.fromkeys(warns)),
            cost_demanded=demanded,
            atp_deficit=deficit,
            toxic_overflow=overflow,
        )


# ------------------------------------------------- autorreparacion del Source
def ensure_physiology_genes(path: str | Path | None = None, *,
                            seed: int = 20261210) -> tuple[str, ...]:
    """Anade al Source los genes que la fisiologia necesita, si faltan.

    El perfil basal del repo trae 20 genes y NINGUNO es MT-*, antioxidante ni
    receptor hormonal, asi que "inicializar atp_stock desde los genes MT-* del
    Source" no era ejecutable tal cual. Se extiende el panel de forma
    determinista (semilla fija) en vez de tocar game_backend/server.py, y el
    motor degrada con warning si aun asi no estan.

    `path=None` resuelve BIOLAB_BASAL_PROFILES por configuracion: ninguna ruta
    absoluta en el codigo.

    AVISO: extender el panel cambia la longitud del vector de expresion, asi que
    los residuales de corridas anteriores no son comparables con los nuevos.
    """
    if path is None:
        from biolab.config import load_settings
        path = load_settings().basal_profiles
    p = Path(path)
    if not p.exists():
        return ()
    profiles = json.loads(p.read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    added: list[str] = []
    for line in sorted(profiles):
        prof = profiles[line]
        ref = float(np.median(list(prof.values()))) if prof else 5.0
        for g in PHYSIOLOGY_GENES:
            if g in prof:
                continue
            # los MT-* son de los transcritos mas abundantes de la celula; los
            # antioxidantes y receptores van en torno a la mediana del perfil
            scale = 1.8 if g.startswith("MT-") else 1.0
            prof[g] = round(float(np.clip(ref * scale * rng.uniform(0.85, 1.15), 0.1, None)), 4)
            added.append(g)
    if added:
        p.write_text(json.dumps(profiles, indent=2, sort_keys=True), encoding="utf-8")
    return tuple(dict.fromkeys(added))
