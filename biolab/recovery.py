"""Normalized Recovery y sus metricas, como las define el informe de CellGemma.

Solo numpy: este modulo no decodifica, no lee ficheros y no toca la GPU. Recibe
vectores alineados y devuelve numeros, para poder probarlo entero sin modelo.

Definiciones, literales del informe:

- **Normalized Recovery** [paper M.3.3.2, Ec. M.13]:
  `NR(m) = (1/|S_m|) sum_s (v_m,s - v_ctrl,s) / (v_upper,s - v_ctrl,s)`.
  El 0 es el control NO perturbado (predecir "no pasa nada"), no el mean-shift;
  el 1 es el techo split-half. En metricas donde menos es mejor se niegan
  numerador y denominador.
- **Pearson Delta** [paper M.3.3.2]: Pearson entre el delta predicho y el delta
  real sobre TODOS los genes, sin seleccionar DEGs. Es la metrica de la que
  cuelgan las conclusiones del articulo.
- **DE Spearman LFC** [paper M.3.3.2]: Spearman entre los dos deltas restringido
  a los DEG significativos de la verdad (FDR < 0.05), no a un top-N.

El mean-shift [paper Ec. M.12] (`y = x_ctrl + mean_delta`) es un competidor
evaluado en la misma escala, no el cero de la escala.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Valores publicados para la casilla "Unseen Gene: K562", que es exactamente la
# nuestra: las dianas de test de VCC 2025 estan en cuarentena en las cuatro
# lineas de Nadig & Replogle [paper M.2.3]. Se usan como techo y suelo PRESTADOS
# mientras no tengamos las celulas para calcular nuestro propio split-half.
# [paper Tablas A.9 (Pearson Delta) y A.16 (DE Spearman LFC)].
PUBLISHED_K562 = {
    "pearson_delta": {"cellgemma": 0.453, "mean_shift": 0.337, "upper": 0.902, "control": -0.001},
    "de_spearman_lfc": {"cellgemma": 0.534, "mean_shift": 0.461, "upper": 0.786, "control": -0.210},
}


@dataclass(frozen=True)
class Score:
    """Un numero de metrica y de cuantos genes salio. `value` es None cuando no
    se puede calcular (menos de 3 genes, o un vector constante): no se inventa 0."""

    value: float | None
    n_genes: int
    reason: str | None = None


def pearson(x: np.ndarray, y: np.ndarray) -> Score:
    """Pearson sobre los genes con valor finito en ambos vectores.

    Pearson es invariante a un reescalado lineal positivo de cualquiera de los
    dos vectores, asi que un factor constante de unidades (por ejemplo ln 2 entre
    log2 y logaritmo natural) NO lo cambia. Lo que si lo cambia es el
    desplazamiento de `log1p` frente a un cociente de medias: ahi la comparacion
    con el numero publicado es aproximada, y hay que decirlo en el resultado.
    """
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return Score(None, n, "menos de 3 genes comparables")
    if np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return Score(None, n, "vector constante: la correlacion no esta definida")
    r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return Score(r if np.isfinite(r) else None, n, None if np.isfinite(r) else "correlacion no finita")


def _ranks(v: np.ndarray) -> np.ndarray:
    """Rangos medios, empates incluidos. Sin scipy: este modulo no lo tiene."""
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    ranks[order] = np.arange(1, len(v) + 1, dtype=float)
    # promedio de los empatados
    uniq, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.zeros(len(uniq))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def spearman(x: np.ndarray, y: np.ndarray) -> Score:
    """Spearman = Pearson sobre rangos. Invariante a cualquier reescalado
    monotono, asi que NO le afecta que la verdad venga en log2 y la prediccion en
    logaritmo natural."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3:
        return Score(None, n, "menos de 3 genes comparables")
    return pearson(_ranks(a[ok]), _ranks(b[ok]))


def normalized_recovery(
    value: float | None, control: float, upper: float, higher_is_better: bool = True
) -> float | None:
    """Ec. M.13 para una metrica. None entra y sale, sin inventar un 0.

    `higher_is_better=False` niega numerador y denominador, que es lo que hace el
    informe con las distancias (MMD, W1).
    """
    if value is None:
        return None
    num, den = value - control, upper - control
    if not higher_is_better:
        num, den = -num, -den
    if den == 0:
        return None
    return float(num / den)


def mean_shift_delta(mean_delta: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Delta del competidor mean-shift [paper Ec. M.12].

    La prediccion es `x_base = max(0, x_ctrl + mean_delta)`, asi que su delta
    frente al control NO es `mean_delta`: el recorte en cero lo cambia alli donde
    el control es menor que el desplazamiento negativo. Esa diferencia importa
    justo en los genes poco expresados, que son muchos.
    """
    base = np.maximum(0.0, np.asarray(ctrl, dtype=float) + np.asarray(mean_delta, dtype=float))
    return base - np.asarray(ctrl, dtype=float)


def truth_delta(log2fc: np.ndarray, ctrl_expr: np.ndarray) -> np.ndarray:
    """log2FC observado -> delta en la escala del informe, con el control propio.

    El informe define el delta como una DIFERENCIA de expresiones log1p sobre
    pseudobulk normalizado [paper Ec. M.3 y M.2.2]: `delta = y_real - x_ctrl`. La
    verdad de Arc viene como `log2_fold_change`, que es un COCIENTE. Las dos
    cantidades no se diferencian en un factor constante, asi que correlacionarlas
    directamente no mide fidelidad biologica: la diferencia de log1p la dominan
    los genes muy expresados y el cociente la dominan los poco expresados.

    La conversion no necesita datos nuevos, porque ya tenemos el control del
    contrato en la misma escala:

        y_real = log1p(expm1(x_ctrl) * 2**log2FC)
        delta  = y_real - x_ctrl

    Limite declarado: donde el control vale 0 el cociente no puede levantar la
    expresion, asi que el delta convertido es 0 por construccion. Un gen inducido
    desde cero queda invisible para esta metrica. Y nuestro `x_ctrl` es UNA celula
    control del contrato, no la media de pseudobulks emparejados por OT que usa el
    informe: la conversion hereda ese sesgo.
    """
    ctrl = np.asarray(ctrl_expr, dtype=float)
    counts = np.expm1(ctrl)
    return np.log1p(counts * np.power(2.0, np.asarray(log2fc, dtype=float))) - ctrl


# Profundidad a la que el informe normaliza el pseudobulk antes del log1p
# [paper M.2.2, Tabla M.4: 12.142 para Nadig & Replogle].
REPORT_DEPTH = 12142.0


def infer_mean_scale(total: float) -> tuple[float, str]:
    """Factor para llevar las medias de la verdad a la profundidad del informe.

    La verdad de Arc trae `target_mean` y `ref_mean`, las medias absolutas del
    grupo perturbado y del control, pero no dice en que unidades. La suma sobre
    todos los genes de una diana lo delata, porque es la profundidad de la
    libreria: ~1e6 si son CPM, ~12.142 si ya vienen en la del informe, ~1 si son
    fracciones. Se infiere del dato en vez de fijarlo a mano, y se registra la
    etiqueta en el informe de salida para que la suposicion quede a la vista.

    Devuelve (factor, etiqueta). Con una suma que no se parece a ninguna de las
    tres, el factor es 1.0 y la etiqueta lo dice: no se inventa una conversion.
    """
    if total <= 0 or not np.isfinite(total):
        return 1.0, "desconocida"
    for esperado, etiqueta in ((1e6, "cpm"), (REPORT_DEPTH, "profundidad_informe"), (1.0, "fraccion")):
        if 0.5 <= total / esperado <= 2.0:
            return REPORT_DEPTH / esperado, etiqueta
    return 1.0, f"desconocida_suma_{total:.3g}"


def delta_from_means(target_mean: np.ndarray, ref_mean: np.ndarray, scale: float) -> np.ndarray:
    """Delta de la verdad en la escala del informe, con SU propio control.

    `delta = log1p(y_pert) - log1p(y_ctrl)` [paper Ec. M.3], que es exactamente lo
    que mide nuestra prediccion. Mejor que convertir el log2FC con nuestra celula
    control: aqui el control es el de su experimento, la media de las celulas
    `non-targeting` de la linea, y un gen inducido desde cero no queda invisible.
    """
    t = np.asarray(target_mean, dtype=float) * float(scale)
    r = np.asarray(ref_mean, dtype=float) * float(scale)
    return np.log1p(t) - np.log1p(r)


def sign_test_p(wins: int, losses: int) -> float | None:
    """p exacto de dos colas de la prueba de signos, sin scipy.

    El informe resume su propia comparacion con la tasa de victorias entre
    ajustes [paper Sec. 3: "win rate across 146 comparisons"], asi que contar
    victorias y empates es la estadistica alineada con el, no un atajo. Los
    empates no entran, como manda la prueba.
    """
    n = wins + losses
    if n == 0:
        return None
    total = 2.0**n
    cola = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / total
    return float(min(1.0, 2.0 * cola))


def paired_margin(model: Sequence[float], shift: Sequence[float]) -> dict:
    """Margen del modelo sobre el mean-shift, diana por diana.

    La diferencia de las medianas NO es la mediana de las diferencias, y aqui
    importa: con el piloto de 20 dianas la primera sale negativa (0.001 - 0.004)
    y la segunda positiva (+0.015), porque cada diana tiene su propia dificultad.
    El Go/No-Go compara el mismo par de predicciones sobre la misma verdad, asi
    que la cantidad con sentido es la pareada.
    """
    a = np.asarray(model, dtype=float)
    b = np.asarray(shift, dtype=float)
    bueno = np.isfinite(a) & np.isfinite(b)
    d = a[bueno] - b[bueno]
    if d.size == 0:
        return {"n": 0, "median": None, "iqr": None, "wins": 0, "losses": 0, "ties": 0, "sign_test_p": None}
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    return {
        "n": int(d.size),
        "median": float(np.median(d)),
        "iqr": float(np.percentile(d, 75) - np.percentile(d, 25)),
        "min": float(d.min()),
        "max": float(d.max()),
        "wins": wins,
        "losses": losses,
        "ties": int((d == 0).sum()),
        "sign_test_p": sign_test_p(wins, losses),
    }


def wilcoxon_signed_rank(d: Sequence[float]) -> dict:
    """Wilcoxon de rangos con signo, bilateral, sin scipy.

    Es la prueba PRIMARIA del prerregistro (RISK 4x y 4z): aprovecha el tamano
    del margen y no solo quien gana, lo que con n del orden de 25 vale varias
    dianas de poder frente a la prueba de signos.

    Dos caminos, y el resultado dice cual se uso:
    - `exacto`: sin empates entre |d| y sin ceros. La distribucion nula se
      cuenta entera con programacion dinamica sobre las sumas de rangos
      (n=25 da 326 sumas posibles, no 2^25 enumeraciones).
    - `normal`: con empates o ceros, aproximacion normal con correccion por
      empates. Se declara porque NO es el mismo p.

    Los ceros se descartan (convencion de Wilcoxon) y se cuentan aparte: si son
    muchos, la prueba esta mirando pocos datos y hay que verlo.
    """
    x = np.asarray(list(d), dtype=float)
    x = x[np.isfinite(x)]
    ceros = int((x == 0).sum())
    x = x[x != 0]
    n = int(x.size)
    if n == 0:
        return {"n": 0, "n_ceros": ceros, "statistic": None, "p": None, "metodo": None}

    # `_ranks` ya promedia los empates; se reutiliza en vez de reimplementarlo.
    r = _ranks(np.abs(x))
    w_mas = float(r[x > 0].sum())
    w_menos = float(r[x < 0].sum())
    w = min(w_mas, w_menos)

    hay_empates = len(set(np.abs(x).tolist())) != n
    if not hay_empates and ceros == 0:
        total = n * (n + 1) // 2
        # cuenta[s] = subconjuntos de rangos con suma s
        cuenta = np.zeros(total + 1, dtype=float)
        cuenta[0] = 1.0
        for rango in range(1, n + 1):
            cuenta[rango:] += cuenta[:-rango] if rango else cuenta
        acumulada = float(cuenta[: int(w) + 1].sum()) / float(2**n)
        p = min(1.0, 2.0 * acumulada)
        metodo = "exacto"
    else:
        mu = n * (n + 1) / 4.0
        empates = {}
        for val in np.abs(x):
            empates[val] = empates.get(val, 0) + 1
        correccion = sum(t**3 - t for t in empates.values()) / 48.0
        sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - correccion)
        if sigma == 0:
            return {"n": n, "n_ceros": ceros, "statistic": float(w), "p": None, "metodo": "normal"}
        z = (w - mu) / sigma
        p = min(1.0, 2.0 * 0.5 * math.erfc(abs(z) / math.sqrt(2.0)))
        metodo = "normal"
    return {"n": n, "n_ceros": ceros, "statistic": float(w), "p": float(p), "metodo": metodo}


def mann_whitney_u(x: Sequence[float], y: Sequence[float]) -> dict:
    """Mann-Whitney U bilateral, sin scipy, con correccion por empates.

    Es la prueba del prerregistro de RISK 11: compara dos grupos de PAREJAS
    (intra celula contra inter celula), que no estan emparejadas entre si, asi
    que Wilcoxon de rangos con signo no aplica.

    Siempre por la aproximacion normal: con cientos de parejas el exacto no
    aporta y las metricas de acuerdo vienen llenas de empates. Se declara en
    `metodo` para que nadie lo confunda con un p exacto.

    Devuelve `None` en `p` si algun grupo esta vacio o si la varianza nula sale
    cero (todos los valores iguales): un p inventado ahi seria peor que no dar
    ninguno.
    """
    a = np.asarray([v for v in x if v is not None], dtype=float)
    b = np.asarray([v for v in y if v is not None], dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    salida = {"n_x": n1, "n_y": n2, "u": None, "p": None, "metodo": "normal_empates"}
    if n1 == 0 or n2 == 0:
        return salida
    juntos = np.concatenate([a, b])
    r = _ranks(juntos)
    u1 = float(r[:n1].sum()) - n1 * (n1 + 1) / 2
    salida["u"] = u1
    mu = n1 * n2 / 2
    n = n1 + n2
    _uniq, counts = np.unique(juntos, return_counts=True)
    empates = float(np.sum(counts**3 - counts))
    var = n1 * n2 / 12 * ((n + 1) - empates / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return salida
    z = (u1 - mu) / math.sqrt(var)
    salida["z"] = float(z)
    salida["p"] = float(math.erfc(abs(z) / math.sqrt(2)))
    return salida


def hypergeom_sf(k: int, poblacion: int, exitos: int, extraidos: int) -> float:
    """P(X >= k) del hipergeometrico, exacto con math.comb.

    `poblacion` son los genes medidos, `exitos` los que de verdad responden
    (top-N) y `extraidos` los que el modelo nombra.
    """
    if extraidos <= 0 or exitos <= 0 or poblacion <= 0:
        return 1.0
    tope = min(exitos, extraidos)
    if k > tope:
        return 0.0
    total = math.comb(poblacion, extraidos)
    cola = sum(math.comb(exitos, i) * math.comb(poblacion - exitos, extraidos - i) for i in range(max(k, 0), tope + 1))
    return float(min(1.0, cola / total))
