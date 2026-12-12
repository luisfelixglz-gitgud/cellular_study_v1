"""Donde empieza la cola degenerada de una lista de genes, en un solo sitio.

Vivia en `scripts/analyze_repeat_profile.py`, pero lo necesitan dos caminos: el
analizador del informe y la propia generacion, que tiene que contar PREFIJOS
APROVECHABLES en vez de replicas con EOS. Dos copias del criterio se separan en
cuanto se toca una, y entonces el informe diria una cosa y el dataset otra. Mismo
motivo que la regla de deduplicacion (`cellgemma.dedupe_keep_first`): una regla,
un sitio.

Por que EOS no sirve como criterio (medido, no supuesto)
-------------------------------------------------------
- Una replica puede cerrar con EOS y venir degenerada: 2026-12-11, semilla 4, EOS
  con 93 genes repetidos de 1344.
- Una replica truncada en el tope de tokens puede traer un prefijo limpio largo y
  perfectamente usable.

El criterio
-----------
Tasa del SUFIJO con escalon: se corta en la posicion que maximiza
(tasa de la cola - tasa del prefijo) entre los cortes con tasa de cola >=
`THRESHOLD` y tasa de prefijo por debajo, con al menos `MIN_SEGMENT` genes a cada
lado. Exigir el escalon evita cortar en el gen 1 una lista degenerada entera,
pero deja un agujero: `degeneration_start` devuelve None tanto en una lista
limpia como en una sucia desde el principio. `degenerate_throughout` separa esos
dos casos, y `usable_prefix` es la unica puerta que deberia usarse fuera.

La primera version cortaba en la primera VENTANA de 50 genes por encima del 8 % y
recortaba listas limpias: la replica nf4/3 tenia 8 repetidos en 649 genes, cerro
con EOS, y aun asi le marcaba degeneracion en el gen 351, tirando 299 genes
validos. Con 8 repetidos sueltos basta que 4 caigan por azar en la misma ventana.

`THRESHOLD` y `MIN_SEGMENT` son PROVISIONALES y sin fuente: caen en el hueco entre
lo medido el 2026-12-11 (colas limpias 0.000-0.020, degeneradas 0.109-0.260). Se
fijan con mas perturbaciones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW = 50
THRESHOLD = 0.05
MIN_SEGMENT = 100


def gene_sequence(text: str) -> list[str]:
    """Genes nombrados en orden, con su signo quitado. Mantiene los repetidos."""
    out = []
    for piece in text.split():
        if piece[:1] not in "+-":
            continue
        name = piece[1:].strip().upper()
        if name:
            out.append(name)
    return out


def duplicate_flags(genes: list[str]) -> list[int]:
    """1 si el gen ya habia aparecido antes en la lista, 0 si es nuevo."""
    seen: set[str] = set()
    flags = []
    for gene in genes:
        flags.append(1 if gene in seen else 0)
        seen.add(gene)
    return flags


def density_profile(flags: list[int], window: int = WINDOW) -> list[float]:
    """Densidad de repetidos en ventanas consecutivas (no solapadas) de `window`.

    No solapadas a proposito: una media movil suavizaria justo el escalon que se
    quiere localizar.
    """
    return [float(np.mean(flags[i : i + window])) for i in range(0, len(flags) - window + 1, window)]


def degeneration_start(
    flags: list[int],
    window: int = WINDOW,
    threshold: float = THRESHOLD,
    min_segment: int = MIN_SEGMENT,
) -> int | None:
    """Posicion (1-based) del primer gen de la cola degenerada, o None si no hay.

    Punto de cambio sobre la tasa de repetidos: de los cortes candidatos (multiplos
    de `window`, con al menos `min_segment` genes a cada lado) se eligen los que
    tienen la cola en `threshold` o por encima Y el prefijo por debajo, y de esos el
    que maximiza la diferencia entre ambas tasas. Ese maximo es el escalon.
    """
    n = len(flags)
    if n < 2 * min_segment:
        return None
    cum = np.cumsum([0, *flags])
    best: int | None = None
    best_gap = 0.0
    for k in range(window, n - min_segment + 1, window):
        if k < min_segment:
            continue
        prefix_rate = float(cum[k]) / k
        tail_rate = float(cum[n] - cum[k]) / (n - k)
        if tail_rate < threshold or prefix_rate >= threshold:
            continue
        gap = tail_rate - prefix_rate
        if gap > best_gap:
            best_gap = gap
            best = k + 1
    return best


def degenerate_throughout(flags: list[int], threshold: float = THRESHOLD, min_segment: int = MIN_SEGMENT) -> bool:
    """La replica esta degenerada de principio a fin y no hay prefijo que salvar.

    Medido el 2026-12-12 en la L4: con T=0.7 la mitad de las replicas degeneran,
    tambien en bf16 nativo, asi que el caso no es teorico.
    """
    if len(flags) < min_segment:
        return False
    return (sum(flags) / len(flags)) >= threshold


@dataclass(frozen=True)
class UsablePrefix:
    """Parte aprovechable de una replica y por que se corto donde se corto."""

    genes: tuple[str, ...]
    n_genes_total: int
    n_duplicates: int
    degeneration_start: int | None
    degenerate_throughout: bool

    @property
    def usable(self) -> bool:
        return bool(self.genes)

    @property
    def n_genes(self) -> int:
        return len(self.genes)


def usable_prefix(
    text: str,
    window: int = WINDOW,
    threshold: float = THRESHOLD,
    min_segment: int = MIN_SEGMENT,
) -> UsablePrefix:
    """Puerta unica: de un texto de replica al prefijo que se puede usar.

    Una replica degenerada de principio a fin devuelve `genes` vacio y
    `usable=False`: no se puede salvar nada de ella, y devolverla entera la
    colaria como buena.
    """
    genes = gene_sequence(text)
    flags = duplicate_flags(genes)
    start = degeneration_start(flags, window, threshold, min_segment)
    throughout = start is None and degenerate_throughout(flags, threshold, min_segment)
    kept: list[str] = [] if throughout else (genes[: start - 1] if start else genes)
    return UsablePrefix(
        genes=tuple(kept),
        n_genes_total=len(genes),
        n_duplicates=sum(flags),
        degeneration_start=start,
        degenerate_throughout=throughout,
    )


def prefix_text(text: str) -> str:
    """El texto de la replica recortado a su prefijo aprovechable, CON signos.

    `usable_prefix().genes` quita el signo, y el decodificador lo necesita: el
    signo es el primer rasgo del vector de entrada [paper M.1.3]. Aqui se cuentan
    las mismas piezas con signo que conto `gene_sequence`, en el mismo orden, y
    se devuelven las primeras `n_genes`. Una replica degenerada de principio a
    fin devuelve cadena vacia, no el texto entero.
    """
    keep = usable_prefix(text).n_genes
    if keep == 0:
        return ""
    out: list[str] = []
    for piece in text.split():
        if piece[:1] not in "+-" or not piece[1:].strip():
            continue
        out.append(piece)
        if len(out) == keep:
            break
    return " ".join(out)
