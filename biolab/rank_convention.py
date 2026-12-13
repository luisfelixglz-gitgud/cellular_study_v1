"""Las tres lecturas de `r_g`, el rasgo de rango del decoder.

El informe lo define como `r_g in {1, 2, ...}` sobre "the residual response
sequence s_res" [paper M.1.3, literal]. De ahi salen dos lecturas posibles, y una
tercera que es lo que el codigo hace hoy y que NO se corresponde con el informe:

- `cero_por_lista`: lo que hace `cellgemma.decoder_features` hoy. `enumerate`
  empieza en 0, y la numeracion se REINICIA para la lista de bajados, asi que el
  primer gen bajado recibe el mismo rango que el primer subido. Se aparta del
  informe por dos sitios.
- `uno_por_lista`: 1-based, pero cada lista con su propia numeracion.
- `uno_global`: 1-based sobre la concatenacion up + down, que es la lectura mas
  literal de "the residual response sequence", porque es UNA secuencia.

Por que no es un detalle: el rango entra en un `BatchNorm1d` con pesos ya
entrenados, asi que un desplazamiento de uno en una entrada normalizada mueve
TODOS los deltas a la vez. Afecta a la magnitud, no a la seleccion, que es la
asimetria que medimos en RISK 4y y 4z.

La convencion se elige por lo que dice el informe, NUNCA por el resultado que da
(RISK 6.1). Este modulo solo las calcula.
"""

from __future__ import annotations

from collections.abc import Sequence

CONVENCIONES = ("cero_por_lista", "uno_por_lista", "uno_global")
CONVENCION_ACTUAL = "cero_por_lista"


def ranks(up: Sequence[str], down: Sequence[str], convencion: str) -> tuple[list[float], list[float]]:
    """Rangos de `up` y de `down` segun la convencion. Falla ruidoso con una
    convencion que no existe, en vez de caer a la actual en silencio."""
    if convencion not in CONVENCIONES:
        raise ValueError(f"convencion {convencion!r} desconocida; las validas son {CONVENCIONES}")
    n_up = len(up)
    if convencion == "cero_por_lista":
        return [float(i) for i in range(n_up)], [float(i) for i in range(len(down))]
    if convencion == "uno_por_lista":
        return [float(i + 1) for i in range(n_up)], [float(i + 1) for i in range(len(down))]
    return (
        [float(i + 1) for i in range(n_up)],
        [float(n_up + i + 1) for i in range(len(down))],
    )
