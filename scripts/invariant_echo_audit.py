"""Eco invariante: cuanto del filtro de consenso es un conjunto fijo de genes.

PRERREGISTRADO (RISK §32). Los cinco criterios si/no, sus zonas indeterminadas y
la estimacion FUERA DE MUESTRA se fijaron por escrito ANTES de calcular nada.
Este script no los elige: los aplica y devuelve el veredicto que salga.

Esto NO es el suelo del decoder de RISK §31, y la diferencia importa:

- El suelo (§31) es un recorte a cero, `max(0, ctrl_expr + mean_delta_global)`,
  que castiga a los genes de expresion basal baja. Pone en duda el FALLO DE RPE1.
- El eco invariante (aqui) es un conjunto fijo de genes que el modelo nombra casi
  con independencia de la entrada. Como aparece en las listas de las tres celulas
  control, SOBREVIVE POR CONSTRUCCION a la interseccion, asi que pone en duda la
  GANANCIA DEL FILTRO DE CONSENSO (`+5.22 pp` en K562, `+9.41 pp` en Tahoe).

Origen de la hipotesis ajena: Dong et al., `10.64898/2026.12.07.771870` (9-dic),
que miden una mediana del 58 % de cada conjunto predicho a la baja dentro de un
grupo fijo de 1.000 genes, contra un azar del 5,1 %. Eso es `[hipotesis]` sobre
codigo ajeno; lo que se mide aqui es nuestro: nuestras listas, nuestra verdad.

Dos hipotesis enfrentadas, y el script existe para separarlas:

- H0 (la nuestra, manuscrito §3.3): el filtro cancela ruido de muestreo a T=0.7.
- H1 (la de Dong aplicada a nosotros): el filtro enriquece el conjunto invariante
  a la entrada, y la ganancia es un eco, no una cancelacion.

CIRCULARIDAD, y como se evita. Estimar el conjunto invariante en los mismos lotes
que luego se puntuan garantiza el resultado que uno quiera. Por eso las dianas se
parten en dos mitades por hash (misma idea que `dataset.assign_split`, invariante
al orden), `INV` se estima SOLO en una mitad y todas las metricas se calculan en
la otra; luego se intercambian y se reporta la mediana de las dos direcciones,
declarando si discrepan de signo.

DENOMINADOR HONESTO. Junto a cada fraccion va el nivel de azar
`|INV| / |genes nombrables|` del dominio. Sin el, un 58 % no significa nada.

Cero GPU: ni logits, ni estados ocultos, ni generacion nueva. Se reutilizan los
prefijos ya guardados y el decoder, que es un MLP de CPU.

Una precision por corrida y por informe (RISK §5.1): el script se niega a mezclar
`bf16` y `NF4` en el mismo `--out` y ningun veredicto las junta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts.cell_consistency import bh_fdr, equilibrar, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402
from scripts.named_genes_accuracy import sign_accuracy  # noqa: E402

EXIT_OK = 0
EXIT_FAIL = 2
EXIT_ENV = 3

# --------------------------------------------------------------------------
# Constantes PRERREGISTRADAS (RISK §32). Moverlas pone rojo
# tests/test_invariant_echo_audit.py, que es justo para lo que existe.
# --------------------------------------------------------------------------

#: Frecuencia entre dianas a partir de la cual un gen cuenta como invariante.
F_INV = 0.90
#: Variante homologa al grupo fijo de 1.000 genes de Dong et al.
TOP_INV = 1000
#: Sal del hash de la particion. Fija: cambiarla cambia las mitades.
SALT_MITADES = "biolab-eco-invariante-v1"
#: Replicas por celula de la primaria (RISK §13.5), igual que en el filtro.
POR_CELULA = 2
#: Top-N por consistencia de nombrado, homologo de `top50_named` (RISK §20).
TOP_NAMED = 50

#: Permutaciones del nulo de etiquetas de celula del criterio 1 (enmienda §32.5).
N_PERM = 200
#: Semilla del nulo. Fija y mezclada con el nombre de la diana, asi que el
#: resultado no depende del orden en que se recorran las dianas.
SEED_PERM = 20261222

# Criterio 1 ENMENDADO (§32.5): el contraste ya no es contra el brazo `c1`, que
# estaba definido por frecuencia de nombrado igual que `INV`, sino contra un nulo
# de permutacion de etiquetas de celula. La escala del estadistico cambia, asi
# que los umbrales tambien, y los dos se fijaron antes de calcular nada.
#: Probabilidad de que un gen presente en `k` de las 6 replicas caiga en el brazo
#: de consenso bajo una permutacion de etiquetas de celula, con 3 celulas x 2
#: replicas. El nulo permuta ETIQUETAS de celula, que son distinguibles, asi que
#: los repartos son 6!/(2!*2!*2!) = 90 (las 15 particiones sin etiquetar son esas
#: mismas 90 entre 3!, y dan las mismas probabilidades). Contadas
#: exactamente, no estimados: `P_BRAZO_POR_K[k]`. A partir de k = 5 vale 1, asi
#: que el exceso sobre el nulo permutado es **identicamente cero por aritmetica**
#: para esos genes, y el eco de Dong es por definicion k = 6. Por eso el criterio
#: 1 no tiene umbrales: su techo no es empirico, es combinatorio (§32.5).
P_BRAZO_POR_K: tuple[float, ...] = (0.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0)
C2_FRAC_SI = 2.0 / 3.0  # ganancia_excl >= 2/3 de la original y q < 0.05
C2_FRAC_NO = 1.0 / 3.0  # <= 1/3 de la original, o q >= 0.05
C4_SI = 0.65  # precision_flip_sin_inv >= 0.65 con q < 0.05
C4_NO = 0.55  # < 0.55, o q >= 0.05
C5_MIN = 30  # mediana de genes retenidos tras excluir INV
C5_NO_EVAL = 15  # por debajo de esto el criterio 2 es NO EVALUABLE
#: Fraccion de dianas por debajo de `C5_NO_EVAL` que deja un DOMINIO entero sin
#: juzgar. Declarado antes de correr y derivado de las longitudes que ya constan
#: en RISK para Tahoe (listas de 100 a 750 genes), no de ver el lote (§32.5).
C5_FRAC_DOMINIO = 1.0 / 3.0
ALFA = 0.05


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _med_iqr(vals: Sequence[float | None]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "q25": float(q25), "q75": float(q75)}


# --------------------------------------------------------------------------
# Particion fuera de muestra y conjunto invariante
# --------------------------------------------------------------------------


def half_of(target: str, salt: str = SALT_MITADES) -> int:
    """0 o 1 por hash del nombre de la diana, no al azar.

    Misma idea que `dataset.assign_split`: la misma diana cae siempre en la misma
    mitad, sea cual sea el orden en que se lean los ficheros.
    """
    h = hashlib.sha256(f"{salt}:{target}".encode()).digest()
    return int.from_bytes(h[:8], "big") % 2


def split_halves(targets: Sequence[str], salt: str = SALT_MITADES) -> tuple[list[str], list[str]]:
    """`(mitad_0, mitad_1)`, ordenadas y deterministas."""
    a = sorted(t for t in targets if half_of(t, salt) == 0)
    b = sorted(t for t in targets if half_of(t, salt) == 1)
    return a, b


def invariant_set(
    signos: Mapping[str, Mapping[str, int]],
    targets: Sequence[str],
    f_inv: float = F_INV,
    top_n: int = TOP_INV,
) -> dict[str, Any]:
    """Genes nombrados con el MISMO signo en >= `f_inv` de las dianas dadas.

    `signos[diana][gen]` es +1 o -1. El denominador es el numero de dianas de la
    mitad de estimacion, no el de dianas en que el gen aparece: lo que se busca
    es un gen que salga pase lo que pase con la entrada, que es la afirmacion de
    Dong et al., no un gen con signo estable cuando sale.
    """
    usables = [t for t in targets if t in signos]
    n = len(usables)
    if n == 0:
        return {"n_targets_estimacion": 0, "umbral": [], "top": [], "freq": {}}
    cuenta: dict[tuple[str, int], int] = defaultdict(int)
    for t in usables:
        for gen, s in signos[t].items():
            cuenta[(gen, int(s))] += 1
    freq: dict[str, float] = {}
    for (gen, _s), c in cuenta.items():
        f = c / n
        if f > freq.get(gen, 0.0):
            freq[gen] = f
    umbral = sorted(g for g, f in freq.items() if f >= f_inv or math.isclose(f, f_inv, rel_tol=1e-9))
    top = [g for g, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
    return {
        "n_targets_estimacion": n,
        "umbral": umbral,
        "top": sorted(top),
        "freq": freq,
        "n_umbral": len(umbral),
        "n_top": len(top),
    }


def arm_consenso(replicas: Sequence[tuple[int, frozenset[str]]], celdas: Sequence[int]) -> list[str]:
    """Genes nombrados en al menos una replica de CADA celula (el brazo de consenso)."""
    por_celula: dict[int, set[str]] = {c: set() for c in celdas}
    for celda, genes in replicas:
        por_celula.setdefault(celda, set()).update(genes)
    presentes = [s for c, s in por_celula.items() if c in set(celdas)]
    if not presentes:
        return []
    return sorted(set.intersection(*presentes)) if len(presentes) == len(celdas) else []


def perm_null_frac_inv(
    replicas: Sequence[tuple[int, frozenset[str]]],
    celdas: Sequence[int],
    inv: set[str],
    n_perm: int = N_PERM,
    semilla: int = SEED_PERM,
    target: str = "",
) -> dict[str, Any]:
    """Nulo del criterio 1: se permutan las ETIQUETAS DE CELULA entre replicas.

    Lo que queda FIJO, y por eso el nulo controla la frecuencia de nombrado:
    la lista de genes de cada replica, intacta y entera; cuantas replicas hay;
    cuantas replicas lleva cada celula; y por tanto en cuantas replicas aparece
    cada gen. Lo UNICO que se destruye es que dos replicas compartan celula.

    Si la fraccion invariante del brazo de consenso observado no supera a la del
    nulo, el filtro no aporta nada que no se siga de nombrar mucho un gen, y el
    criterio 1 sale NO. Ese era el sesgo del contraste original contra el brazo
    `c1` (enmienda 32.5): los dos brazos y el propio `INV` se definen por
    frecuencia de nombrado, asi que el criterio salia SI casi por construccion.
    """
    etiquetas = [c for c, _ in replicas]
    listas = [g for _, g in replicas]
    mezcla = int.from_bytes(hashlib.sha256(target.encode()).digest()[:4], "big") if target else 0
    rng = np.random.default_rng(semilla ^ mezcla)
    fracs: list[float] = []
    for _ in range(int(n_perm)):
        perm = list(rng.permutation(etiquetas))
        brazo = arm_consenso(list(zip(perm, listas, strict=True)), celdas)
        f = frac_in(brazo, inv)
        if f is not None:
            fracs.append(f)
    vacias = int(n_perm) - len(fracs)
    if not fracs:
        return {"median": None, "n_perm_utiles": 0, "n_perm_vacias": vacias}
    return {
        "median": float(np.median(fracs)),
        "q25": float(np.percentile(fracs, 25)),
        "q75": float(np.percentile(fracs, 75)),
        "n_perm_utiles": len(fracs),
        # Una permutacion que deja el brazo VACIO no tiene fraccion que medir y
        # se descarta. Eso selecciona permutaciones con brazo no vacio y empuja
        # el nulo hacia arriba, asi que el conteo va en el informe. Es otra razon
        # por la que el criterio 1 se reporta descriptivo y no decide (§32.5).
        "n_perm_vacias": vacias,
    }


def dispersion_por_gen(
    replicas: Mapping[str, Sequence[tuple[int, frozenset[str]]]],
    targets: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Indice de dispersion de cada gen entre dianas, contra SU PROPIA marginal.

    Tercera forma de definir `INV`, y la unica que no esta atada a la frecuencia
    de nombrado (§32.7). Para cada gen se cuenta en cuantas replicas de cada
    diana aparece, `k`, sobre `R` replicas. Bajo la hipotesis de que su presencia
    NO depende de la entrada, `k` se reparte como una binomial `B(R, p)` con la
    misma `p` en todas las dianas, asi que:

    - un gen cuya presencia SI depende de la entrada (sale en unas dianas y en
      otras no) queda **sobredispersado**: `phi >> 1`, por alta que sea su
      marginal;
    - un gen que el decoder emite pase lo que pase sale en todas las replicas de
      todas las dianas, `k = R` siempre, varianza 0: `phi ~ 0`;
    - un gen de fondo se reparte como la binomial: `phi ~ 1`.

    Devuelve por gen: `p` (marginal), `phi`, `k_medio` y `n_targets`.
    """
    usables = [t for t in targets if t in replicas]
    if not usables:
        return {}
    conteos: dict[str, list[int]] = defaultdict(list)
    erres: list[int] = []
    for t in usables:
        filas = replicas[t]
        erres.append(len(filas))
        presentes: dict[str, int] = defaultdict(int)
        for _celda, genes in filas:
            for g in genes:
                presentes[g] += 1
        for g, k in presentes.items():
            conteos[g].append(k)
    n_t = len(usables)
    r = int(np.median(erres)) if erres else 0
    fuera: dict[str, dict[str, float]] = {}
    for g, ks in conteos.items():
        # Las dianas donde el gen no sale cuentan como k = 0: si no, se mide la
        # dispersion solo donde el gen aparece, que es el error que hace parecer
        # invariante a cualquier gen raro pero consistente.
        vals = np.array(ks + [0] * (n_t - len(ks)), dtype=float)
        p = float(vals.mean() / r) if r else 0.0
        esperada = r * p * (1.0 - p)
        var = float(vals.var(ddof=1)) if vals.size > 1 else 0.0
        fuera[g] = {
            "p": p,
            "k_medio": float(vals.mean()),
            "var": var,
            "phi": float(var / esperada) if esperada > 0 else 0.0,
            "n_targets": float(n_t),
        }
    return fuera


def invariant_set_dispersion(
    disp: Mapping[str, Mapping[str, float]],
    p_min: float = 0.5,
    phi_max: float = 0.5,
) -> list[str]:
    """`INV` por dispersion: marginal alta Y sin sobredispersion entre dianas.

    `p_min` y `phi_max` se derivan del barrido de `calibracion`, no se eligen
    despues de ver datos reales.
    """
    return sorted(g for g, d in disp.items() if d["p"] >= p_min and d["phi"] <= phi_max)


def frac_in(genes: Sequence[str], inv: set[str]) -> float | None:
    """Fraccion de la lista que cae en `inv`; `None` si la lista esta vacia."""
    if not genes:
        return None
    return float(sum(1 for g in genes if g in inv) / len(genes))


def chance_level(inv: set[str], nombrables: int) -> float | None:
    """`|INV| / |genes nombrables|`: el azar contra el que se lee `frac_in`."""
    if nombrables <= 0:
        return None
    return float(len(inv) / nombrables)


def sign_flip_precision(
    d_model: np.ndarray,
    d_prior: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float | None, int]:
    """Donde el modelo contradice al prior, con que frecuencia acierta.

    Devuelve `(precision, n_inversiones)`. Sin inversiones devuelve `(None, 0)`:
    un valor ausente es `None`, nunca un 0.0 inventado.
    """
    sm, sp, sv = np.sign(d_model), np.sign(d_prior), np.sign(y_true)
    flips = (sm != sp) & (sm != 0) & (sv != 0)
    n = int(flips.sum())
    if n == 0:
        return None, 0
    return float((sm[flips] == sv[flips]).sum() / n), n


# --------------------------------------------------------------------------
# Criterios
# --------------------------------------------------------------------------


def verdict_c1(diff_median: float | None, q: float | None) -> dict[str, Any]:
    """Criterio 1: SUSPENDIDO como puerta el 2026-12-22 (§32.5). Solo descriptivo.

    No devuelve SI/NO ni lleva umbrales, y no por un fallo empirico: el exceso
    sobre el nulo de permutacion esta acotado por `P_BRAZO_POR_K`, que vale 1
    para k >= 5, asi que un gen invariante (k = 6) aporta exactamente cero al
    estadistico. Poner un umbral invitaria a leer mas tarde que el criterio
    «fallo», cuando su techo es aritmetico. Se publica el numero medido y su
    `q`, y la decision la toma el criterio 2.
    """
    return {
        "verdict": "DESCRIPTIVO",
        "median": None if diff_median is None else float(diff_median),
        "q": None if q is None else float(q),
        "nota": "suspendido como puerta (§32.5): techo combinatorio, no empirico",
    }


def verdict_c2(
    gain_excl: float | None,
    gain_original: float | None,
    q: float | None,
    n_retenidos_median: float | None,
    frac_dianas_bajo_minimo: float | None = None,
    p_gain_original: float | None = None,
) -> dict[str, Any]:
    """Criterio 2: la ganancia sobrevive al excluir el conjunto invariante.

    El criterio 5 manda, por dos vias y las dos declaradas antes de correr: con
    la mediana de genes retenidos por debajo de `C5_NO_EVAL`, o con mas de
    `C5_FRAC_DOMINIO` de las dianas del dominio por debajo de ese minimo, el
    resultado NO se emite. El signo puede aguantar sobre cuatro genes y no
    significar nada.
    """
    if frac_dianas_bajo_minimo is not None and frac_dianas_bajo_minimo > C5_FRAC_DOMINIO:
        return {
            "verdict": "NO_EVALUABLE",
            "motivo": (
                f"{frac_dianas_bajo_minimo:.1%} de las dianas quedan por debajo de {C5_NO_EVAL} genes "
                f"retenidos, mas del {C5_FRAC_DOMINIO:.1%} declarado"
            ),
            "gain_excl": gain_excl,
            "gain_original": gain_original,
        }
    if n_retenidos_median is not None and n_retenidos_median < C5_NO_EVAL:
        return {
            "verdict": "NO_EVALUABLE",
            "motivo": f"mediana de genes retenidos {n_retenidos_median:.1f} < {C5_NO_EVAL}",
            "gain_excl": gain_excl,
            "gain_original": gain_original,
        }
    if gain_excl is None or gain_original is None or q is None:
        return {"verdict": "SIN_DATOS", "gain_excl": gain_excl, "gain_original": gain_original, "q": q}
    if gain_original <= 0:
        return {
            "verdict": "SIN_DATOS",
            "motivo": "la ganancia original no es positiva: no hay nada que sobreviva",
            "gain_excl": float(gain_excl),
            "gain_original": float(gain_original),
        }
    # PUERTA DE ADMISION (§32.7): si la ganancia ORIGINAL de esa mitad no se
    # distingue de cero, no hay nada cuya supervivencia juzgar. Se mira el p
    # crudo, sin corregir, a proposito: esta puerta solo puede dejar el
    # resultado en SIN_DATOS, nunca emitir un veredicto, asi que no corregirla
    # es la opcion conservadora.
    if p_gain_original is not None and p_gain_original >= ALFA:
        return {
            "verdict": "SIN_DATOS",
            "motivo": (
                f"la ganancia original de esta mitad no se distingue de cero (p = {p_gain_original:.4g}): "
                "no hay nada que sobreviva"
            ),
            "gain_excl": float(gain_excl),
            "gain_original": float(gain_original),
            "p_gain_original": float(p_gain_original),
        }
    ratio = float(gain_excl / gain_original)
    # La falta de significacion NO es prueba de eco, y antes lo era: el `q >= ALFA`
    # vivia en la rama del NO, asi que una mitad sin potencia salia
    # `CONSENSO_ES_ECO` aunque la ganancia no se moviera (§32.7). Solo el cociente
    # puede decir NO. Que sobreviva en tamano pero deje de ser significativa es
    # INDETERMINADO, no un eco. El listón del SI no se toca: sigue exigiendo
    # `q < ALFA`.
    if ratio <= C2_FRAC_NO or math.isclose(ratio, C2_FRAC_NO, rel_tol=1e-9):
        v = "NO"
    elif (ratio >= C2_FRAC_SI or math.isclose(ratio, C2_FRAC_SI, rel_tol=1e-9)) and q < ALFA:
        v = "SI"
    else:
        v = "INDETERMINADO"
    return {
        "verdict": v,
        "gain_excl": float(gain_excl),
        "gain_original": float(gain_original),
        "ratio": ratio,
        "q": float(q),
        "p_gain_original": None if p_gain_original is None else float(p_gain_original),
    }


def verdict_c4(precision: float | None, q: float | None) -> dict[str, Any]:
    """Criterio 4: la senal de las inversiones de signo aguanta sin `INV`."""
    if precision is None or q is None:
        return {"verdict": "SIN_DATOS", "precision": precision, "q": q}
    if (precision >= C4_SI or math.isclose(precision, C4_SI, rel_tol=1e-9)) and q < ALFA:
        v = "SI"
    elif precision < C4_NO or q >= ALFA:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "precision": float(precision), "q": float(q)}


def verdict_c5(n_retenidos_median: float | None, frac_dianas_bajo_minimo: float | None = None) -> dict[str, Any]:
    """Criterio 5: queda lista suficiente para juzgar."""
    if n_retenidos_median is None:
        return {"verdict": "SIN_DATOS", "median": None, "frac_dianas_bajo_minimo": frac_dianas_bajo_minimo}
    if frac_dianas_bajo_minimo is not None and frac_dianas_bajo_minimo > C5_FRAC_DOMINIO:
        return {
            "verdict": "NO",
            "median": float(n_retenidos_median),
            "frac_dianas_bajo_minimo": float(frac_dianas_bajo_minimo),
        }
    if n_retenidos_median >= C5_MIN or math.isclose(n_retenidos_median, C5_MIN, rel_tol=1e-9):
        v = "SI"
    elif n_retenidos_median < C5_NO_EVAL:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {
        "verdict": v,
        "median": float(n_retenidos_median),
        "frac_dianas_bajo_minimo": None if frac_dianas_bajo_minimo is None else float(frac_dianas_bajo_minimo),
    }


def verdict_c3(signos_c2: Mapping[str, str]) -> dict[str, Any]:
    """Criterio 3: el criterio 2 replica en 3 de 4 dominios."""
    vals = [v for v in signos_c2.values() if v in {"SI", "NO"}]
    # Con menos de tres dominios no se puede decir "3 de 4": decir NO ahi seria
    # llamar "lados mezclados" a no tener datos. Hoy solo `hepg2` y `rpe1` tienen
    # controles versionados, asi que este caso es el probable, no el raro.
    if len(vals) < 3:
        return {"verdict": "SIN_DATOS", "n_dominios": len(vals)}
    si = sum(1 for v in vals if v == "SI")
    no = sum(1 for v in vals if v == "NO")
    return {
        "verdict": "SI" if max(si, no) >= 3 else "NO",
        "n_si": si,
        "n_no": no,
        "n_dominios": len(vals),
    }


def overall_verdict(c1: str, c2: str) -> str:
    """Veredicto conjunto (RISK §32.5, enmienda del 2026-12-22).

    **El criterio 1 ya NO es puerta, y eso esta medido, no opinado.** El contraste
    original (consenso contra el brazo `c1`) sale SI hasta en un mundo donde nada
    depende de la entrada, porque los dos brazos y el propio `INV` se definen por
    frecuencia de nombrado. Su sustituto, el nulo de permutacion de etiquetas de
    celula, tiene el defecto simetrico: un gen invariante aparece en casi todas
    las replicas, asi que ninguna permutacion lo saca del brazo de consenso y el
    exceso es ~0 tambien cuando el eco existe de verdad (subcomando
    `calibracion`). Uno siempre dice SI y el otro siempre dira NO.

    Asi que el veredicto descansa en el criterio 2, que la revision independiente
    midio especifico y sensible, y el criterio 1 se reporta como DESCRIPTIVO,
    siempre con su nivel de azar `|INV|/|nombrables|` al lado. `c1` entra en la
    firma para que quede en el informe, pero no cambia el resultado.
    """
    del c1  # descriptivo: no decide (§32.5)
    if c2 == "NO_EVALUABLE":
        # La evidencia mas fuerte de eco es justo la que acorta la lista: con un
        # eco fuerte, excluir `INV` deja el brazo de consenso sin genes que
        # puntuar. Eso no se lee como exculpacion.
        return "INDETERMINADO_LISTA_CORTA"
    if c2 == "NO":
        return "CONSENSO_ES_ECO"
    if c2 == "SI":
        return "CONSENSO_INDEPENDIENTE"
    if c2 == "INDETERMINADO":
        return "CONSENSO_PARCIALMENTE_ECO"
    return "INDETERMINADO"


# --------------------------------------------------------------------------
# Auditoria de un dominio, en una precision
# --------------------------------------------------------------------------


def _signo_mayoritario(up: Sequence[str], down: Sequence[str], acc: dict[str, list[int]]) -> None:
    for g in up:
        acc[g].append(+1)
    for g in down:
        acc[g].append(-1)


def _resolver_signos(acc: Mapping[str, list[int]]) -> dict[str, int]:
    """Signo por gen dentro de una diana; los empates exactos se descartan."""
    fuera: dict[str, int] = {}
    for gen, votos in acc.items():
        pos = sum(1 for v in votos if v > 0)
        neg = len(votos) - pos
        if pos == neg:
            continue
        fuera[gen] = 1 if pos > neg else -1
    return fuera


def run_audit(args: argparse.Namespace) -> int:
    # Fallo ruidoso (regla cero): `delta_con` pasa por el ExpressionDecoder, que
    # necesita torch. Sin torch no hay surrogate ni camino alternativo: se para.
    # Este tramo NO lo ejercita ningun test (la CI no tiene torch), asi que la
    # primera corrida real es tambien su primera prueba. Escrito en RISK §32.6.
    try:
        import torch  # noqa: F401
    except ImportError:
        print("FALLO: este script decodifica de verdad y necesita torch. No hay surrogate (regla cero).")
        return EXIT_ENV

    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_truth
    from scripts import truncation_sweep as ts

    # `assert_homogeneous` vigila que el LOTE sea de una sola precision.
    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load_json)["precision"]
    if args.precision is not None and args.precision != prec:
        print(f"FALLO: --precision {args.precision!r} no coincide con el lote ({prec!r})")
        return EXIT_FAIL
    # Y esto vigila el INFORME: sobrescribir un informe de otra precision con el
    # mismo `--out` es justo lo que RISK §5.1 prohibe.
    if args.out.exists():
        try:
            previo = _load_json(args.out).get("precision")
        except (ValueError, OSError):
            previo = None
        if previo is not None and previo != prec:
            print(f"FALLO: {args.out} ya tiene un informe en {previo!r} y este lote es {prec!r} (RISK §5.1)")
            return EXIT_FAIL

    crudas = replicas_por_diana(args.run_dir)
    bulk = read_truth(args.truth_bulk, wanted=set(crudas), pseudobulk=args.pseudobulk)
    st = load_settings()
    controls_json = (
        _load_json(args.controls_json)
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)

    celdas = sorted({f["celda"] for filas in crudas.values() for f in filas})
    if not celdas:
        print(f"FALLO: ninguna replica aprovechable en {args.run_dir}")
        return EXIT_FAIL
    controles = {c: cg.load_control_cell(args.dataset, c, controls_json, mean_deltas) for c in celdas}
    c0 = controles[celdas[0]]
    gene_to_idx = {g: i for i, g in enumerate(c0.genes)}
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md = np.array([md_upper[g] for g in c0.genes], dtype=float)
    ms_mean = np.mean(np.vstack([rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in celdas]), axis=0)

    # Paso 1: listas por diana, sin tocar todavia ningun criterio.
    por_diana: dict[str, dict[str, Any]] = {}
    signos: dict[str, dict[str, int]] = {}
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        eq_filas = equilibrar(filas, args.por_celula)
        gene_cells: dict[str, set[int]] = defaultdict(set)
        gene_reps: dict[str, int] = defaultdict(int)
        votos: dict[str, list[int]] = defaultdict(list)
        deltas = []
        replicas: list[tuple[int, frozenset[str]]] = []
        for f in eq_filas:
            c = f["celda"]
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            up_v = [g for g in up_t if g in verdad]
            down_v = [g for g in down_t if g in verdad]
            nombrados = set(up_v) | set(down_v)
            for g in nombrados:
                gene_cells[g].add(c)
                gene_reps[g] += 1
            replicas.append((c, frozenset(nombrados)))
            _signo_mayoritario(up_v, down_v, votos)
            deltas.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))
        if not deltas:
            continue
        signos[target] = _resolver_signos(votos)
        por_diana[target] = {
            "d_mod": np.mean(np.vstack(deltas), axis=0),
            "verdad": verdad,
            "replicas": replicas,
            "c3": sorted(g for g, cs in gene_cells.items() if len(cs) == len(celdas)),
            "c1": sorted(g for g, cs in gene_cells.items() if len(cs) == 1),
            "top_named": [g for g, _ in sorted(gene_reps.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_NAMED]],
            "nombrables": len(verdad),
        }

    if not por_diana:
        print("FALLO: ninguna diana del lote esta en la verdad")
        return EXIT_FAIL

    # Paso 2: las dos direcciones fuera de muestra.
    mitad_0, mitad_1 = split_halves(sorted(por_diana))
    direcciones: list[dict[str, Any]] = []
    for nombre, estimacion, puntuacion in (("0->1", mitad_0, mitad_1), ("1->0", mitad_1, mitad_0)):
        inv_info = invariant_set(signos, estimacion, args.f_inv, args.top_inv)
        inv = set(inv_info[args.variante])
        filas: list[dict[str, Any]] = []
        for target in puntuacion:
            d = por_diana[target]
            filas.append(
                _metricas_diana(d, inv, gene_to_idx, ms_mean, celdas=celdas, target=target, n_perm=args.n_perm)
            )
        direcciones.append(
            {
                "direccion": nombre,
                "n_estimacion": len(estimacion),
                "n_puntuacion": len(puntuacion),
                "n_inv": len(inv),
                "chance_level": chance_level(inv, int(np.median([por_diana[t]["nombrables"] for t in puntuacion]))),
                "por_diana": filas,
                "resumen": _resumen_direccion(filas),
            }
        )

    combinado = _combinar_direcciones(direcciones)
    report = {
        "preregistration": "RISK §32",
        "dataset": args.dataset,
        "precision": prec,
        "run_dir": str(args.run_dir),
        "pseudobulk": args.pseudobulk,
        "truth_depth": bulk.depth,
        "celdas": celdas,
        "por_celula": args.por_celula,
        "tope": TOPE,
        "convencion": CONVENCION,
        "variante_inv": args.variante,
        "f_inv": args.f_inv,
        "top_inv": args.top_inv,
        "salt_mitades": SALT_MITADES,
        "n_perm": args.n_perm,
        "seed_perm": SEED_PERM,
        "umbrales_c1": None,  # suspendido como puerta (§32.5)
        "p_brazo_por_k": list(P_BRAZO_POR_K),
        "ganancia_original_declarada": args.gain_original,
        "n_dianas": len(por_diana),
        "direcciones": [{k: v for k, v in d.items() if k != "por_diana"} for d in direcciones],
        "por_diana": {d["direccion"]: d["por_diana"] for d in direcciones},
        "criterios": combinado["criterios"],
        "veredicto": combinado["veredicto"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    _imprimir(report)
    return EXIT_OK


def _metricas_diana(
    d: Mapping[str, Any],
    inv: set[str],
    gene_to_idx: Mapping[str, int],
    ms_mean: np.ndarray,
    celdas: Sequence[int] = (),
    target: str = "",
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    verdad, d_mod = d["verdad"], d["d_mod"]

    def _acc(glist: Sequence[str]) -> float | None:
        if not glist:
            return None
        idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
        y = np.array([verdad[g]["delta"] for g in glist], dtype=float)
        return sign_accuracy(d_mod[idx], y)

    def _flip(glist: Sequence[str]) -> tuple[float | None, int]:
        if not glist:
            return None, 0
        idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
        y = np.array([verdad[g]["delta"] for g in glist], dtype=float)
        return sign_flip_precision(d_mod[idx], ms_mean[idx], y)

    c3, c1 = list(d["c3"]), list(d["c1"])
    c3_sin = [g for g in c3 if g not in inv]
    c1_sin = [g for g in c1 if g not in inv]
    top_sin = [g for g in d["top_named"] if g not in inv]
    acc_c3, acc_c1 = _acc(c3), _acc(c1)
    acc_c3_sin, acc_c1_sin = _acc(c3_sin), _acc(c1_sin)
    flip_c3_sin, n_flip_c3 = _flip(c3_sin)
    flip_top_sin, n_flip_top = _flip(top_sin)
    nulo = (
        perm_null_frac_inv(d["replicas"], celdas, inv, n_perm=n_perm, target=target)
        if d.get("replicas") and celdas
        else {"median": None, "n_perm_utiles": 0, "n_perm_vacias": 0}
    )
    f_c3 = frac_in(c3, inv)
    f_c1 = frac_in(c1, inv)
    return {
        "n_c3": len(c3),
        "n_c1": len(c1),
        "frac_inv_c3_null": nulo["median"],
        "n_perm_utiles": nulo["n_perm_utiles"],
        "n_perm_vacias": nulo.get("n_perm_vacias"),
        "exceso_frac_inv": None if (f_c3 is None or nulo["median"] is None) else f_c3 - nulo["median"],
        "n_c3_sin_inv": len(c3_sin),
        "n_c1_sin_inv": len(c1_sin),
        "n_top_named_sin_inv": len(top_sin),
        "frac_inv_c3": f_c3,
        "frac_inv_c1": f_c1,
        # Secundario y declarado: era el contraste del criterio 1 ANTES de la
        # enmienda §32.5. Se reporta, pero ya no decide nada.
        "diff_frac_inv": None if (f_c3 is None or f_c1 is None) else f_c3 - f_c1,
        "acc_c3": acc_c3,
        "acc_c1": acc_c1,
        "gain": None if (acc_c3 is None or acc_c1 is None) else acc_c3 - acc_c1,
        "acc_c3_sin_inv": acc_c3_sin,
        "acc_c1_sin_inv": acc_c1_sin,
        "gain_sin_inv": None if (acc_c3_sin is None or acc_c1_sin is None) else acc_c3_sin - acc_c1_sin,
        "flip_precision_c3_sin_inv": flip_c3_sin,
        "n_flips_c3_sin_inv": n_flip_c3,
        "flip_precision_top_named_sin_inv": flip_top_sin,
        "n_flips_top_named_sin_inv": n_flip_top,
    }


def _resumen_direccion(filas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def col(k: str) -> list[float | None]:
        return [f[k] for f in filas]

    diffs = [v for v in col("diff_frac_inv") if v is not None]
    gains = [v for v in col("gain") if v is not None]
    gains_sin = [v for v in col("gain_sin_inv") if v is not None]
    flips_c3 = [v for v in col("flip_precision_c3_sin_inv") if v is not None]
    flips_top = [v for v in col("flip_precision_top_named_sin_inv") if v is not None]
    exceso = [v for v in col("exceso_frac_inv") if v is not None]
    return {
        "diff_frac_inv": _med_iqr(diffs),
        "p_diff_frac_inv": rec.wilcoxon_signed_rank(diffs)["p"],
        "gain": _med_iqr(gains),
        # p de la ganancia ORIGINAL de esta mitad. No es una hipotesis que decida:
        # es la puerta de admision del criterio 2 (§32.7). Una mitad cuya ganancia
        # no se distingue de cero no tiene nada que sobrevivir, asi que no se puede
        # juzgar si sobrevive.
        "p_gain": rec.wilcoxon_signed_rank(gains)["p"],
        "gain_sin_inv": _med_iqr(gains_sin),
        "p_gain_sin_inv": rec.wilcoxon_signed_rank(gains_sin)["p"],
        "flip_precision_c3_sin_inv": _med_iqr(flips_c3),
        "p_flip_c3": rec.wilcoxon_signed_rank([v - 0.5 for v in flips_c3])["p"],
        "flip_precision_top_named_sin_inv": _med_iqr(flips_top),
        "p_flip_top": rec.wilcoxon_signed_rank([v - 0.5 for v in flips_top])["p"],
        "n_c3_sin_inv": _med_iqr(col("n_c3_sin_inv")),
        # Se resumen LOS DOS brazos: excluir INV quita mas genes al de consenso
        # que al de una celula, asi que `gain_sin_inv` se lee con los dos
        # conteos delante o se esta comparando sobre conjuntos distintos.
        "n_c1_sin_inv": _med_iqr(col("n_c1_sin_inv")),
        "frac_dianas_bajo_minimo": (
            None if not filas else float(sum(1 for f in filas if int(f["n_c3_sin_inv"]) < C5_NO_EVAL) / len(filas))
        ),
        "n_c3": _med_iqr(col("n_c3")),
        "n_c1": _med_iqr(col("n_c1")),
        "frac_inv_c3": _med_iqr([v for v in col("frac_inv_c3") if v is not None]),
        "frac_inv_c1": _med_iqr([v for v in col("frac_inv_c1") if v is not None]),
        "frac_inv_c3_null": _med_iqr([v for v in col("frac_inv_c3_null") if v is not None]),
        "exceso_frac_inv": _med_iqr(exceso),
        "p_exceso_frac_inv": rec.wilcoxon_signed_rank(exceso)["p"],
        "flip_pooled_c3_sin_inv": _pooled_flip(filas, "c3_sin_inv"),
        "flip_pooled_top_sin_inv": _pooled_flip(filas, "top_named_sin_inv"),
    }


def _pooled_flip(filas: Sequence[Mapping[str, Any]], sufijo: str) -> float | None:
    """Precision de inversiones agrupando TODAS las inversiones, sin pesar igual
    a una diana con 2 inversiones y a otra con 40 (limitacion 8 del manuscrito).
    El criterio 4 usa la mediana por diana; esto va al lado, declarado."""
    aciertos = 0.0
    total = 0
    for f in filas:
        prec, n = f.get(f"flip_precision_{sufijo}"), f.get(f"n_flips_{sufijo}", 0)
        if prec is None or not n:
            continue
        aciertos += float(prec) * int(n)
        total += int(n)
    return None if total == 0 else float(aciertos / total)


def _mediana_direcciones(direcciones: Sequence[Mapping[str, Any]], campo: str, sub: str = "median") -> float | None:
    vals = [d["resumen"][campo][sub] for d in direcciones if d["resumen"][campo][sub] is not None]
    if not vals:
        return None
    return float(np.median(vals))


def _peor_p(direcciones: Sequence[Mapping[str, Any]], campo: str) -> float | None:
    """El p menos favorable de las dos direcciones: no se elige el que conviene."""
    vals = [d["resumen"][campo] for d in direcciones if d["resumen"][campo] is not None]
    if not vals:
        return None
    return float(max(vals))


def _signo_discrepa(direcciones: Sequence[Mapping[str, Any]], campo: str) -> bool:
    vals = [d["resumen"][campo]["median"] for d in direcciones if d["resumen"][campo]["median"] is not None]
    return len(vals) == 2 and (vals[0] > 0) != (vals[1] > 0)


def _combinar_direcciones(direcciones: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Las dos direcciones en una, con BH sobre la familia real de este informe."""
    ps = [
        _peor_p(direcciones, "p_exceso_frac_inv"),
        _peor_p(direcciones, "p_gain_sin_inv"),
        _peor_p(direcciones, "p_flip_c3"),
        _peor_p(direcciones, "p_flip_top"),
    ]
    qs = bh_fdr(list(ps))
    qs_activas = bh_fdr(list(ps[1:]))
    diff_med = _mediana_direcciones(direcciones, "diff_frac_inv")
    exceso_med = _mediana_direcciones(direcciones, "exceso_frac_inv")
    gain_med = _mediana_direcciones(direcciones, "gain")
    gain_sin_med = _mediana_direcciones(direcciones, "gain_sin_inv")
    n_ret = _mediana_direcciones(direcciones, "n_c3_sin_inv")
    flip_c3 = _mediana_direcciones(direcciones, "flip_precision_c3_sin_inv")
    c1 = verdict_c1(exceso_med, qs[0])
    fracs_bajo = [
        d["resumen"]["frac_dianas_bajo_minimo"]
        for d in direcciones
        if d["resumen"]["frac_dianas_bajo_minimo"] is not None
    ]
    frac_bajo = float(np.median(fracs_bajo)) if fracs_bajo else None
    # Los criterios que DECIDEN leen la familia activa, sin el criterio 1
    # suspendido: corregir sobre la familia real de pruebas es la regla del
    # proyecto, y meter un test que ya no decide infla la `q` de los que si
    # deciden, siempre hacia el NO (§32.7). `qs` se sigue publicando entero.
    c2 = verdict_c2(
        gain_sin_med,
        gain_med,
        qs_activas[0],
        n_ret,
        frac_dianas_bajo_minimo=frac_bajo,
        p_gain_original=_peor_p(direcciones, "p_gain"),
    )
    c4 = verdict_c4(flip_c3, qs_activas[1])
    c5 = verdict_c5(n_ret, frac_dianas_bajo_minimo=frac_bajo)
    return {
        "criterios": {
            "c1_enriquecimiento": c1,
            "c2_supervivencia": c2,
            "c4_inversiones": c4,
            "c5_lista_suficiente": c5,
            "q_bh": {"exceso_frac_inv": qs[0], "gain_sin_inv": qs[1], "flip_c3": qs[2], "flip_top": qs[3]},
            "q_bh_activas": {
                "gain_sin_inv": qs_activas[0],
                "flip_c3": qs_activas[1],
                "flip_top": qs_activas[2],
            },
            "diff_frac_inv_crudo_secundario": diff_med,
            "signo_discrepa_entre_mitades": {
                "exceso_frac_inv": _signo_discrepa(direcciones, "exceso_frac_inv"),
                "gain_sin_inv": _signo_discrepa(direcciones, "gain_sin_inv"),
            },
        },
        "veredicto": overall_verdict(c1["verdict"], c2["verdict"]),
    }


def escenario_sintetico(
    n_genes: int,
    n_targets: int,
    largo: int,
    eco: int,
    forma: str,
    semilla: int,
    eco_prob: float = 1.0,
    celdas: Sequence[int] = (0, 1, 2),
    por_celula: int = POR_CELULA,
    firma: int = 0,
) -> tuple[dict[str, dict[str, int]], dict[str, list[tuple[int, frozenset[str]]]], list[str]]:
    """Mundo de juguete para calibrar los umbrales del criterio 1, sin GPU.

    `eco = 0` es el NULO PURO: nada depende de la entrada, cada gen tiene la
    misma propension en todas las dianas y las celulas no significan nada. Ahi el
    exceso sobre el nulo permutado tiene que ser ~0; si no lo es, el estadistico
    esta roto. `eco > 0` planta ese numero de genes en TODAS las replicas de
    todas las dianas, que es el eco que describen Dong et al.
    """
    rng = np.random.default_rng(semilla)
    genes = [f"G{i:05d}" for i in range(n_genes)]
    if forma == "uniforme":
        prop = np.ones(n_genes)
    elif forma == "zipf":
        prop = 1.0 / (np.arange(1, n_genes + 1) ** 0.8)
    else:  # "lognormal"
        prop = rng.lognormal(0.0, 1.0, n_genes)
    prop = prop / prop.sum()
    plantados = genes[:eco]
    signos: dict[str, dict[str, int]] = {}
    reservados = set(plantados)
    replicas: dict[str, list[tuple[int, frozenset[str]]]] = {}
    for t in range(n_targets):
        target = f"T{t:04d}"
        # Genes propios de esta diana: fuera del bloque del eco, y distintos en
        # cada diana, asi que su presencia depende de la entrada por construccion.
        ini = eco + t * firma
        propios = [g for g in genes[ini : ini + firma] if g not in reservados] if firma else []
        filas: list[tuple[int, frozenset[str]]] = []
        for c in celdas:
            for _ in range(por_celula):
                sorteo = rng.choice(n_genes, size=min(largo, n_genes), replace=False, p=prop)
                puestos = {g for g in plantados if eco_prob >= 1.0 or rng.random() < eco_prob}
                lista = puestos | set(propios) | {genes[i] for i in sorteo}
                filas.append((c, frozenset(lista)))
        replicas[target] = filas
        votos: dict[str, list[int]] = defaultdict(list)
        for _c, lista in filas:
            for g in lista:
                votos[g].append(-1)
        signos[target] = _resolver_signos(votos)
    return signos, replicas, plantados


def run_calibracion(args: argparse.Namespace) -> int:
    """Deriva los umbrales del criterio 1 sobre varios escenarios plantados.

    Imprime y guarda la curva. NO fija nada: los umbrales de un prerregistro los
    aprueba el propietario, y esta curva es la evidencia con la que decide.
    """
    celdas = (0, 1, 2)
    filas_out: list[dict[str, Any]] = []
    for n_genes in args.n_genes:
        for n_targets in args.n_targets:
            for forma in args.forma:
                for eco in args.eco:
                    signos, replicas, plantados = escenario_sintetico(
                        n_genes,
                        n_targets,
                        args.largo,
                        eco,
                        forma,
                        args.semilla,
                        eco_prob=args.eco_prob,
                        firma=args.firma,
                    )
                    mitad_a, mitad_b = split_halves(sorted(signos))
                    excesos: list[float] = []
                    largos: list[int] = []
                    for estimacion, puntuacion in ((mitad_a, mitad_b), (mitad_b, mitad_a)):
                        inv = set(invariant_set(signos, estimacion)["umbral"])
                        for target in puntuacion:
                            brazo = arm_consenso(replicas[target], celdas)
                            largos.append(len(brazo))
                            f_obs = frac_in(brazo, inv)
                            nulo = perm_null_frac_inv(replicas[target], celdas, inv, n_perm=args.n_perm, target=target)
                            if f_obs is not None and nulo["median"] is not None:
                                excesos.append(f_obs - nulo["median"])
                    # Variante por dispersion (§32.7): se mide en el mismo
                    # barrido y se le exige discriminar en LAS DOS direcciones.
                    exc_disp: list[float] = []
                    inv_disp_global: set[str] = set()
                    for estimacion, puntuacion in ((mitad_a, mitad_b), (mitad_b, mitad_a)):
                        disp = dispersion_por_gen(replicas, estimacion)
                        inv_d = set(invariant_set_dispersion(disp, args.p_min, args.phi_max))
                        inv_disp_global |= inv_d
                        azar = chance_level(inv_d, n_genes) or 0.0
                        for target in puntuacion:
                            brazo = arm_consenso(replicas[target], celdas)
                            f = frac_in(brazo, inv_d)
                            if f is not None:
                                exc_disp.append(f - azar)
                    plant = set(plantados)
                    fila = {
                        "n_genes": n_genes,
                        "n_targets": n_targets,
                        "forma": forma,
                        "eco_plantado": eco,
                        "eco_prob": args.eco_prob,
                        "n_consenso_mediana": int(np.median(largos)) if largos else None,
                        "exceso": _med_iqr(excesos),
                        "p": rec.wilcoxon_signed_rank(excesos)["p"],
                        "n_inv_dispersion": len(inv_disp_global),
                        "precision_vs_plantado": (
                            None if not inv_disp_global else len(inv_disp_global & plant) / len(inv_disp_global)
                        ),
                        "recall_vs_plantado": (None if not plant else len(inv_disp_global & plant) / len(plant)),
                        "exceso_dispersion": _med_iqr(exc_disp),
                        "p_dispersion": rec.wilcoxon_signed_rank(exc_disp)["p"],
                    }
                    filas_out.append(fila)
                    print(
                        f"n_genes={n_genes:>6} dianas={n_targets:>3} forma={forma:<9} eco={eco:>3} "
                        f"|consenso|={fila['n_consenso_mediana']:>5} "
                        f"perm={_fmt(fila['exceso']['median'], '+.4f')} p={_fmt(fila['p'], '.2e')} | "
                        f"disp |INV|={fila['n_inv_dispersion']:>4} "
                        f"prec={_fmt(fila['precision_vs_plantado'], '.2f')} "
                        f"rec={_fmt(fila['recall_vs_plantado'], '.2f')} "
                        f"exceso={_fmt(fila['exceso_dispersion']['median'], '+.4f')} "
                        f"p={_fmt(fila['p_dispersion'], '.2e')}"
                    )
    nulos = [f["exceso"]["median"] for f in filas_out if f["eco_plantado"] == 0 and f["exceso"]["median"] is not None]
    ecos = [f["exceso"]["median"] for f in filas_out if f["eco_plantado"] > 0 and f["exceso"]["median"] is not None]
    resumen = {
        "max_exceso_nulo_puro": float(max(nulos)) if nulos else None,
        "min_exceso_con_eco": float(min(ecos)) if ecos else None,
    }
    print(
        f"[curva] nulo puro max={_fmt(resumen['max_exceso_nulo_puro'], '+.4f')} "
        f"| con eco min={_fmt(resumen['min_exceso_con_eco'], '+.4f')}"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"curva": filas_out, "resumen": resumen}, indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def run_verdict(args: argparse.Namespace) -> int:
    """Criterio 3 y veredicto conjunto sobre informes ya escritos."""
    informes = [_load_json(p) for p in args.informe]
    precisiones = sorted({i["precision"] for i in informes})
    if len(precisiones) > 1:
        print(f"FALLO: RISK §5.1 — no se mezclan precisiones en un veredicto: {precisiones}")
        return EXIT_FAIL
    por_dataset = {i["dataset"]: i["criterios"]["c2_supervivencia"]["verdict"] for i in informes}
    c3 = verdict_c3(por_dataset)
    veredictos = {i["dataset"]: i["veredicto"] for i in informes}
    out = {
        "preregistration": "RISK §32",
        "precision": precisiones[0],
        "informes": [str(p) for p in args.informe],
        "c2_por_dataset": por_dataset,
        "c3_replicacion": c3,
        "veredicto_por_dataset": veredictos,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[c3 replicacion] {c3['verdict']} (SI={c3.get('n_si')}, NO={c3.get('n_no')})")
    for ds, v in sorted(veredictos.items()):
        print(f"  {ds}: {v}")
    return EXIT_OK


def _fmt(val: float | None, spec: str) -> str:
    return "n/d" if val is None else format(val, spec)


def _imprimir(report: Mapping[str, Any]) -> None:
    cr = report["criterios"]
    for d in report["direcciones"]:
        r = d["resumen"]
        print(
            f"[{d['direccion']}] est={d['n_estimacion']} punt={d['n_puntuacion']} |INV|={d['n_inv']} "
            f"(azar {_fmt(d['chance_level'], '.4f')}) | frac_inv 3c={_fmt(r['frac_inv_c3']['median'], '.4f')} "
            f"vs 1c={_fmt(r['frac_inv_c1']['median'], '.4f')} | ganancia {_fmt(r['gain']['median'], '+.4f')} "
            f"-> sin INV {_fmt(r['gain_sin_inv']['median'], '+.4f')}"
        )
    print(
        f"[criterios] c1={cr['c1_enriquecimiento']['verdict']} c2={cr['c2_supervivencia']['verdict']} "
        f"c4={cr['c4_inversiones']['verdict']} c5={cr['c5_lista_suficiente']['verdict']}"
    )
    print(f"[RISK §32 veredicto] {report['veredicto']}  ({report['dataset']}, {report['precision']})")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Eco invariante del filtro de consenso (RISK §32)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="un dominio, una precision, lotes ya generados")
    a.add_argument("--dataset", required=True)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--truth-bulk", type=Path, required=True)
    a.add_argument("--controls-json", type=Path, default=None)
    a.add_argument("--pseudobulk", default=None)
    a.add_argument("--por-celula", type=int, default=POR_CELULA)
    a.add_argument("--precision", default=None, help="si se da, debe coincidir con la del lote")
    a.add_argument("--variante", choices=("umbral", "top"), default="umbral")
    a.add_argument("--n-perm", type=int, default=N_PERM, help="permutaciones del nulo del criterio 1")
    a.add_argument("--f-inv", type=float, default=F_INV)
    a.add_argument("--top-inv", type=int, default=TOP_INV)
    a.add_argument(
        "--gain-original",
        type=float,
        default=None,
        help="ganancia publicada de esa corrida, solo para dejarla escrita en el informe",
    )
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(func=run_audit)

    cal = sub.add_parser("calibracion", help="deriva los umbrales del criterio 1 sobre escenarios plantados")
    cal.add_argument("--n-genes", type=int, nargs="+", default=[2000, 8000, 18238])
    cal.add_argument("--n-targets", type=int, nargs="+", default=[20, 40, 95])
    cal.add_argument("--forma", nargs="+", default=["uniforme", "zipf", "lognormal"])
    cal.add_argument("--eco", type=int, nargs="+", default=[0, 10, 50])
    cal.add_argument("--largo", type=int, default=400)
    cal.add_argument(
        "--eco-prob",
        type=float,
        default=1.0,
        help="probabilidad de que cada replica nombre un gen del eco (1.0 = siempre)",
    )
    cal.add_argument("--n-perm", type=int, default=N_PERM)
    cal.add_argument("--semilla", type=int, default=SEED_PERM)
    cal.add_argument("--firma", type=int, default=0, help="genes propios de cada diana (dependencia de la entrada)")
    cal.add_argument("--p-min", type=float, default=0.5, help="marginal minima de INV por dispersion")
    cal.add_argument("--phi-max", type=float, default=0.5, help="dispersion maxima de INV")
    cal.add_argument("--out", type=Path, required=True)
    cal.set_defaults(func=run_calibracion)

    v = sub.add_parser("veredicto", help="criterio 3 sobre informes ya escritos")
    v.add_argument("--informe", type=Path, nargs="+", required=True)
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(func=run_verdict)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
