"""Techo empirico de la puerta Go/No-Go: el limite de replica por mitades.

Que es y por que es el techo
----------------------------
[paper M.3.1] Para cada condicion de perturbacion, las celulas perturbadas
OBSERVADAS se parten al azar en dos mitades iguales: una hace de
pseudo-prediccion y la otra de referencia. Evaluado con la misma metrica que el
modelo, eso mide la concordancia maxima esperable entre dos muestras
independientes de la misma distribucion biologica. Ningun modelo puede superarlo
de forma sostenida: por encima esta ajustando ruido de muestreo.

El techo es la mitad del par que define `Normalized Recovery` [paper Ec. M.13]:
el suelo es el control sin perturbar (predecir cambio cero, se mapea a 0) y el
techo es este limite (se mapea a 1). Sin el techo medido no hay puerta, solo un
numero crudo que no se sabe si es bueno.

Lo que este modulo NO hace
--------------------------
No calcula `Normalized Recovery` ni ninguna metrica concreta: recibe la metrica
como funcion. Asi el techo se mide con EXACTAMENTE la misma metrica que la
prediccion, que es la condicion que lo hace comparable; una metrica distinta a
cada lado daria un cociente sin sentido.

Decisiones que se declaran en vez de esconderse
-----------------------------------------------
- **Varias particiones, no una.** El informe dice "al azar", y una sola particion
  es una muestra de tamano 1 del techo. Se repite `n_repeats` veces y se
  devuelven mediana e IQR (CLAUDE.md §3: medianas e IQR, no medias).
- **Numero impar de celulas:** se descarta una al azar para que las mitades sean
  iguales, y se registra en `n_dropped`. Partir 7 en 4 y 3 sesgaria el techo,
  porque la metrica depende del tamano de muestra.
- **Pocas celulas:** por debajo de `MIN_CELLS` el techo es `None`, no un numero.
  Un valor ausente nunca se rellena con 0.0 ni 1.0 (regla cero).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# Minimo de celulas observadas para que un techo signifique algo: dos mitades de
# dos celulas. Provisional y sin fuente: el informe no fija minimo. Con mitades
# muy pequenas el techo baja por ruido de muestreo y la puerta se vuelve
# optimista, asi que conviene subirlo cuando se mida con datos reales.
MIN_CELLS = 8
N_REPEATS = 25

# La metrica recibe (pseudo-prediccion, referencia) como matrices celulas x genes
# y devuelve un escalar, o None si no es evaluable.
Metric = Callable[[np.ndarray, np.ndarray], float | None]


@dataclass(frozen=True)
class UpperBound:
    """Techo medido, con su dispersion y lo que se descarto para medirlo."""

    median: float | None
    iqr: float | None
    values: tuple[float, ...]
    n_cells: int
    n_per_half: int
    n_dropped: int
    n_repeats: int
    reason: str | None = None

    @property
    def measured(self) -> bool:
        return self.median is not None


def halves(n_cells: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Dos mitades iguales de los indices 0..n_cells-1, y cuantos se descartaron.

    Con n impar se descarta uno al azar: no es el ultimo, porque el orden de las
    celulas en una matriz no es aleatorio (suele venir de la lectura del fichero).
    """
    idx = rng.permutation(n_cells)
    dropped = n_cells % 2
    if dropped:
        idx = idx[:-1]
    half = len(idx) // 2
    return idx[:half], idx[half:], dropped


def split_half_upper_bound(
    observed: np.ndarray,
    metric: Metric,
    *,
    n_repeats: int = N_REPEATS,
    min_cells: int = MIN_CELLS,
    seed: int = 0,
) -> UpperBound:
    """Techo de la metrica entre dos mitades de las celulas observadas.

    `observed` es la matriz celulas x genes de la condicion perturbada REAL, no
    generaciones nuestras: el techo mide el ruido del experimento.

    Devuelve mediana e IQR sobre `n_repeats` particiones. Si la metrica no es
    evaluable en alguna particion (devuelve None), esa particion no cuenta y se
    ve en `n_repeats` frente a `len(values)`; si no queda ninguna, el techo es
    None con el motivo escrito.
    """
    obs = np.asarray(observed, dtype=float)
    if obs.ndim != 2:
        raise ValueError(f"observed debe ser celulas x genes, no {obs.shape}")
    n_cells = obs.shape[0]
    if n_cells < min_cells:
        return UpperBound(
            median=None,
            iqr=None,
            values=(),
            n_cells=n_cells,
            n_per_half=0,
            n_dropped=0,
            n_repeats=0,
            reason=f"solo {n_cells} celulas observadas, hacen falta {min_cells}",
        )

    rng = np.random.default_rng(seed)
    values: list[float] = []
    n_per_half = 0
    n_dropped = 0
    for _ in range(n_repeats):
        a, b, dropped = halves(n_cells, rng)
        n_per_half, n_dropped = len(a), dropped
        v = metric(obs[a], obs[b])
        if v is None or not np.isfinite(v):
            continue
        values.append(float(v))

    if not values:
        return UpperBound(
            median=None,
            iqr=None,
            values=(),
            n_cells=n_cells,
            n_per_half=n_per_half,
            n_dropped=n_dropped,
            n_repeats=n_repeats,
            reason="la metrica no fue evaluable en ninguna particion",
        )
    arr = np.asarray(values, dtype=float)
    return UpperBound(
        median=float(np.median(arr)),
        iqr=float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        values=tuple(values),
        n_cells=n_cells,
        n_per_half=n_per_half,
        n_dropped=n_dropped,
        n_repeats=n_repeats,
    )
