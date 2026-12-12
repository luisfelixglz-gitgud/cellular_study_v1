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
