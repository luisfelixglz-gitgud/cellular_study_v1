"""Elige las dianas del piloto con un criterio declarado ANTES de ver resultados.

Por que importa el orden
------------------------
Si las dianas del piloto se eligen mirando que tal predice el modelo, el numero
del Go/No-Go deja de significar nada: se mide el acierto sobre los casos donde
ya se sabia que acierta. Por eso este script no mira ninguna prediccion. Solo
usa dos cosas, las dos conocidas antes de generar: el conjunto retenido y la
expresion del propio gen diana en el control de la linea celular.

El criterio, en dos pasos
-------------------------
1. **Se quitan las dianas que no se detectan en NINGUNA celula de control.**
   Silenciar un gen que la celula no expresa no puede producir respuesta, asi
   que ahi la recuperacion mediria ruido y no capacidad del modelo. No es cribar
   por resultado: la expresion basal del control no dice nada de lo que el
   modelo vaya a predecir.

   El criterio es la TASA DE DETECCION sobre todas las celulas de
   `controls_sample.json`, no la expresion de una celula suelta. Medido el
   2026-12-12: mirando solo `cells[0]`, el filtro tiraba 22 de 96 dianas, entre
   ellas CTBP2, PIAS1, MED23, NCKAP1, ADNP, BRPF1, INO80B y NCAPH2, que son
   ubicuos. En scRNA-seq de una sola celula un gen de expresion media sale 0 la
   mayor parte de las veces por dropout: "0 en la celula 0" significa "no
   capturado ahi", no "no expresado". Ese filtro sesgaba el piloto hacia los
   genes mas expresados y ademas rompia los tercios, que se calculaban sobre un
   vector dominado por ceros.
2. **Muestreo reproducible estratificado por nivel de expresion.** Las dianas que
   quedan se reparten en tres tercios por expresion y se toma la misma
   proporcion de cada uno, ordenando dentro de cada tercio por un hash estable
   del simbolo. Asi el piloto no se concentra en los genes mas expresados, que
   son los mas faciles, y la seleccion sale igual en cualquier maquina sin
   depender del orden del fichero ni de `random`.

Lo que NO decide este script: cuantas dianas. Eso es presupuesto de GPU y lo
decide el propietario (`--n`).

Uso:
    uv run python scripts/select_pilot_targets.py --holdout data/holdout/k562_holdout_targets.json \
        --n 20 --out data/holdout/pilot_20.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Expresion minima del propio gen diana en el control para que su silenciamiento
# pueda dar respuesta. PROVISIONAL y sin fuente: > 0 es el minimo defendible (el
# gen se detecta), y se sube si se ve que los genes apenas detectados no dan
# senal. Cambiarlo cambia el conjunto del piloto, asi que queda en el JSON.
MIN_EXPRESSION = 0.0
# Tasa de deteccion minima: fraccion de celulas de control donde el gen sale
# distinto de cero. > 0.0 = "detectado en al menos una celula". PROVISIONAL, y
# el minimo defendible: cualquier valor mayor exigiria una fuente que diga a
# partir de que tasa un gen cuenta como expresado en K562.
MIN_DETECTION = 0.0
N_STRATA = 3


@dataclass(frozen=True)
class Pilot:
    """Dianas elegidas y todo lo necesario para reproducir la eleccion."""

    targets: tuple[str, ...]
    n_requested: int
    n_available: int
    dropped_not_expressed: tuple[str, ...]
    missing_expression: tuple[str, ...]
    strata_sizes: tuple[int, ...]
    strata_taken: tuple[int, ...]
    min_expression: float
    n_strata: int
    # Como se decidio la pertenencia: por tasa de deteccion sobre varias celulas
    # (lo correcto) o por el valor de expresion suelto que se paso en --expression.
    filter_basis: str = "expression"
    min_detection: float | None = None
    n_control_cells: int | None = None
    note: str = (
        "seleccion declarada antes de generar: ninguna prediccion intervino. "
        "El piloto es un subconjunto del conjunto retenido, asi que sus replicas "
        "cuentan igual si despues se amplia al conjunto completo."
    )


def _rank_key(symbol: str) -> str:
    """Hash estable del simbolo: ordena sin depender del orden del fichero ni de
    `random`, y da la misma seleccion en cualquier maquina y version de Python
    (`hash()` de str esta aleatorizado por proceso)."""
    return hashlib.sha256(symbol.encode("utf-8")).hexdigest()


def select_pilot(
    targets: Sequence[str],
    expression: Mapping[str, float],
    n: int,
    *,
    min_expression: float = MIN_EXPRESSION,
    n_strata: int = N_STRATA,
    detection: Mapping[str, float] | None = None,
    min_detection: float = MIN_DETECTION,
    n_control_cells: int | None = None,
) -> Pilot:
    """Aplica el criterio de dos pasos. No mira ninguna prediccion.

    Con `detection` (tasa de deteccion por gen sobre las celulas de control), la
    pertenencia la decide ESA tasa y no el valor de expresion: una celula suelta
    esta dominada por dropout y da ceros que no son ausencia de expresion. Sin
    ella se cae al valor de expresion, que es lo que se puede hacer cuando el
    usuario pasa un fichero con un valor por gen.

    La estratificacion usa siempre el valor de expresion (la media sobre las
    celulas cuando viene de `controls_sample.json`): es la magnitud, no la
    pertenencia.

    Una diana sin dato NO se asume expresada: se aparta en `missing_expression`,
    porque suponerla expresada seria inventar el dato que decide si entra.
    """
    if n < 1:
        raise ValueError(f"n debe ser >= 1, no {n}")
    basis = "detection_rate" if detection is not None else "expression"
    known = detection if detection is not None else expression
    missing = tuple(t for t in targets if t not in known or t not in expression)
    with_expr = [t for t in targets if t not in missing]
    floor = min_detection if detection is not None else min_expression
    not_expressed = tuple(t for t in with_expr if known[t] <= floor)
    usable = sorted((t for t in with_expr if known[t] > floor), key=lambda t: expression[t])

    if not usable:
        return Pilot(
            targets=(),
            n_requested=n,
            n_available=0,
            dropped_not_expressed=not_expressed,
            missing_expression=missing,
            strata_sizes=(),
            strata_taken=(),
            min_expression=min_expression,
            n_strata=n_strata,
            filter_basis=basis,
            min_detection=min_detection if detection is not None else None,
            n_control_cells=n_control_cells,
        )

    k = min(n_strata, len(usable))
    bounds = [round(len(usable) * i / k) for i in range(k + 1)]
    strata = [usable[bounds[i] : bounds[i + 1]] for i in range(k)]

    # Cuota por estrato, repartiendo el resto de los estratos mas bajos a los mas
    # altos solo si sobran huecos: asi un estrato corto no roba al resto.
    want = min(n, len(usable))
    quota = [want // k] * k
    for i in range(want % k):
        quota[i] += 1

    chosen: list[str] = []
    taken: list[int] = []
    deficit = 0
    for stratum, q in zip(strata, quota, strict=True):
        q += deficit
        picks = sorted(stratum, key=_rank_key)[:q]
        deficit = q - len(picks)
        taken.append(len(picks))
        chosen.extend(picks)

    return Pilot(
        targets=tuple(sorted(chosen)),
        n_requested=n,
        n_available=len(usable),
        dropped_not_expressed=not_expressed,
        missing_expression=missing,
        strata_sizes=tuple(len(s) for s in strata),
        strata_taken=tuple(taken),
        min_expression=min_expression,
        n_strata=k,
        filter_basis=basis,
        min_detection=min_detection if detection is not None else None,
        n_control_cells=n_control_cells,
    )


def read_expression(path: Path) -> dict[str, float]:
    """`{gen: expresion}` de un JSON, o de un TSV `gen<TAB>valor`."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return {str(k).upper(): float(v) for k, v in json.loads(text).items()}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        gene, _, value = line.partition("\t")
        out[gene.strip().upper()] = float(value)
    return out


def aggregate_control_cells(
    genes: Sequence[str], cells: Sequence[Mapping]
) -> tuple[dict[str, float], dict[str, float], int]:
    """(expresion media, tasa de deteccion, n celulas) sobre TODAS las celulas.

    La tasa de deteccion es la fraccion de celulas donde el gen sale > 0. Es lo
    que decide si un gen se expresa: una sola celula de scRNA-seq esta dominada
    por dropout y sus ceros no son ausencia de expresion.
    """
    import numpy as np

    if not cells:
        raise ValueError("controls_sample.json no trae celulas de control")
    mat = np.array([list(c["expression"]) for c in cells], dtype=np.float64)
    if mat.shape[1] != len(genes):
        raise ValueError(f"expresion de {mat.shape[1]} genes frente a {len(genes)} nombres")
    mean = mat.mean(axis=0)
    detected = (mat > 0).mean(axis=0)
    up = [str(g).upper() for g in genes]
    return (
        dict(zip(up, (float(x) for x in mean), strict=True)),
        dict(zip(up, (float(x) for x in detected), strict=True)),
        len(cells),
    )


def _expression_from_hub(dataset: str, model_id: str) -> tuple[dict[str, float], dict[str, float], int]:
    from biolab import cellgemma as cg

    controls = cg.load_hub_json("controls_sample.json", model_id)
    return aggregate_control_cells(controls[dataset]["genes"], controls[dataset]["cells"])


def read_targets(path: Path) -> list[str]:
    """Las dianas usables del JSON de `build_holdout_set.py`, o un gen por linea."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        return [str(g).upper() for g in data["usable"]]
    return [ln.strip().upper() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holdout", type=Path, required=True, help="JSON de build_holdout_set.py, o lista de genes")
    p.add_argument("--n", type=int, required=True, help="cuantas dianas generar (presupuesto de GPU)")
    p.add_argument("--expression", type=Path, default=None, help="expresion del control en local (JSON o TSV)")
    p.add_argument("--dataset", default="k562")
    p.add_argument("--model-id", default="google/cellgemma-e4b")
    p.add_argument(
        "--min-detection",
        type=float,
        default=MIN_DETECTION,
        help="tasa de deteccion minima sobre las celulas de control (> 0.0 = detectado en alguna)",
    )
    p.add_argument("--min-expression", type=float, default=MIN_EXPRESSION, help="solo con --expression")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(list(argv) if argv is not None else None)

    targets = read_targets(a.holdout)
    if a.expression is not None:
        expression, detection, n_cells = read_expression(a.expression), None, None
    else:
        expression, detection, n_cells = _expression_from_hub(a.dataset, a.model_id)
    pilot = select_pilot(
        targets,
        expression,
        a.n,
        min_expression=a.min_expression,
        detection=detection,
        min_detection=a.min_detection,
        n_control_cells=n_cells,
    )

    print(f"dianas del conjunto retenido: {len(targets)}")
    if n_cells is not None:
        print(f"celulas de control agregadas: {n_cells} (criterio: tasa de deteccion, no una celula suelta)")
    floor_txt = (
        f"deteccion por encima de {a.min_detection}" if detection is not None else f"expresion > {a.min_expression}"
    )
    print(f"descartadas por no superar {floor_txt}: {len(pilot.dropped_not_expressed)}")
    if pilot.dropped_not_expressed:
        print(f"  {list(pilot.dropped_not_expressed)}")
    if pilot.missing_expression:
        print(f"sin dato de expresion (apartadas, no se asumen expresadas): {list(pilot.missing_expression)}")
    print(f"disponibles tras el filtro: {pilot.n_available}")
    print(f"estratos por expresion: tamanos {list(pilot.strata_sizes)}, tomadas {list(pilot.strata_taken)}")
    print(f"ELEGIDAS ({len(pilot.targets)}): {list(pilot.targets)}")
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(asdict(pilot), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"escrito: {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
