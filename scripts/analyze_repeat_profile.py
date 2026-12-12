"""Donde empieza la cola degenerada, y cuanto se solapan las replicas.

Lee el informe JSON que ya escribio `calibrate_precision.py` y no gasta GPU: el
texto completo de cada replica esta guardado ahi, asi que todo lo que sigue sale
de datos ya generados.

Responde a tres preguntas que la corrida del 2026-12-11 dejo abiertas (R7 y R8 de
`RISK_ASSESSMENT_AND_MITIGATION.md`):

1. **EOS no es criterio de calidad.** Medido: la semilla 4 cerro con EOS y traia 93
   genes repetidos de 1344. Hace falta un criterio sobre la densidad de repetidos.
2. **La degeneracion es progresiva.** La densidad global medida es ~1.2 % en las
   replicas cortas (461 y 649 genes) y 6.9 %, 15.3 % y 17.7 % en las largas. Este
   script localiza, por ventanas, donde sube.
3. **La cobertura es dispar** (461 a 2042 genes, factor 4.4). Aqui se mide cuantas
   replicas nombran cada gen, cuanto mide la interseccion y cuantos genes del panel
   del juego quedan dentro.

CRITERIO (corregido el 2026-12-12 tras medirlo). La primera version cortaba en la
primera VENTANA de 50 genes que pasaba el 8 %, y eso recortaba listas limpias: la
replica nf4/3 tiene 8 repetidos en 649 genes, cerro con EOS, y aun asi le marcaba
degeneracion en el gen 351, tirando 299 genes validos. Con 8 repetidos sueltos
basta que 4 caigan por azar en la misma ventana. Reintroducia el mismo sesgo que
quitamos al retirar la parada por primer gen repetido.

El criterio que lo sustituye mira la tasa del SUFIJO, no la de una ventana, y
exige un escalon: se corta en la posicion k que maximiza (tasa de la cola - tasa
del prefijo), entre las que cumplen tasa de la cola >= `--threshold` (5 %) y tasa
del prefijo por debajo de ese mismo umbral, con al menos `--min-segment` genes
(100) a cada lado. Si ninguna posicion lo cumple, no hay cola que recortar y la
lista entera se conserva.

Medido sobre la corrida del 2026-12-11 (MYC, NF4, M=5), tasas de cola a partir del
punto que marcaba la version anterior: nf4/3 0.020 y nf4/0 sin corte, frente a
nf4/4 0.109, nf4/1 0.199 y nf4/2 0.260. La separacion es de un orden de magnitud,
asi que el 5 % cae en el hueco; sigue siendo provisional, sin fuente, y se fija
con mas perturbaciones.

Uso:
    uv run python scripts/analyze_repeat_profile.py
    uv run python scripts/analyze_repeat_profile.py --report otro.json --window 50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WINDOW = 50
# Tasa de repetidos en la COLA que marca degeneracion. Provisional, sin fuente: cae
# en el hueco entre lo medido el 2026-12-11 (colas limpias 0.000-0.020, colas
# degeneradas 0.109-0.260). Se reporta en el informe y se puede cambiar.
THRESHOLD = 0.05
# Genes minimos a cada lado del corte. Sin este minimo, los ultimos genes de
# cualquier lista disparan el umbral por ruido de muestra pequena.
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

    Ventanas consecutivas y no solapadas: una media movil suavizaria justo el
    escalon que se quiere localizar.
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

    Pedir el escalon, y no solo una cola sucia, es lo que evita el fallo de la
    version anterior: si se devolviera el primer corte con la cola por encima del
    umbral, una lista degenerada de principio a fin (tasa global 0.177 en nf4/2) se
    cortaria en el gen 1 y se perderia entera.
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

    `degeneration_start` devuelve None en dos situaciones opuestas que hay que
    separar: una lista limpia (ninguna cola pasa el umbral) y una lista sucia
    desde el primer gen (no hay escalon porque no hay parte limpia). Devolver la
    lista entera en el segundo caso la colaria como buena, que es justo el agujero
    que deja exigir el escalon. Medido el 2026-12-12 en la L4: con T=0.7 la mitad
    de las replicas degeneran, asi que el caso no es teorico.
    """
    if len(flags) < min_segment:
        return False
    return (sum(flags) / len(flags)) >= threshold


def analyze_replica(
    text: str,
    window: int = WINDOW,
    threshold: float = THRESHOLD,
    min_segment: int = MIN_SEGMENT,
) -> dict:
    genes = gene_sequence(text)
    flags = duplicate_flags(genes)
    start = degeneration_start(flags, window, threshold, min_segment)
    throughout = start is None and degenerate_throughout(flags, threshold, min_segment)
    prefix = [] if throughout else (genes[: start - 1] if start else genes)
    return {
        "degenerate_throughout": throughout,
        "usable": bool(prefix),
        "n_genes": len(genes),
        "n_duplicates": sum(flags),
        "duplicate_rate": (sum(flags) / len(genes)) if genes else None,
        "degeneration_start": start,
        "n_genes_prefix": len(prefix),
        "duplicate_rate_prefix": (sum(duplicate_flags(prefix)) / len(prefix)) if prefix else None,
        "density_profile": [round(d, 3) for d in density_profile(flags, window)],
        "tail_rate": (sum(flags[start - 1 :]) / (len(flags) - start + 1)) if start else None,
        "prefix_genes": prefix,
    }


def coverage(replicas: dict[str, dict], panel: list[str] | None = None) -> dict:
    """Cuantas replicas nombran cada gen, y que queda en la interseccion.

    Se usa el PREFIJO de cada replica (la parte no degenerada): agregar la cola
    repetida contaminaria la cobertura.
    """
    sets = {k: set(v["prefix_genes"]) for k, v in replicas.items()}
    if not sets:
        return {"n_replicas": 0}
    counts = Counter()
    for genes in sets.values():
        counts.update(genes)
    hist = Counter(counts.values())
    inter = set.intersection(*sets.values())
    union = set.union(*sets.values())
    out = {
        "n_replicas": len(sets),
        "n_union": len(union),
        "n_intersection": len(inter),
        # genes nombrados por exactamente k replicas, k = 1..n
        "genes_by_coverage": {k: hist.get(k, 0) for k in range(1, len(sets) + 1)},
        "sizes": {k: len(v) for k, v in sets.items()},
    }
    if panel:
        out["panel_size"] = len(panel)
        out["panel_in_union"] = sorted(set(panel) & union)
        out["panel_in_intersection"] = sorted(set(panel) & inter)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "data" / "reports" / "calibrate_precision.json")
    ap.add_argument("--window", type=int, default=WINDOW, help="genes por ventana")
    ap.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help="tasa de repetidos en la cola que marca degeneracion (provisional, sin fuente)",
    )
    ap.add_argument(
        "--min-segment",
        type=int,
        default=MIN_SEGMENT,
        help="genes minimos a cada lado del corte",
    )
    ap.add_argument("--cell-line", default="K562", help="linea del panel del juego en basal_profiles.json")
    ap.add_argument("--out", type=Path, default=None, help="guardar el analisis en JSON")
    args = ap.parse_args(argv)

    if not args.report.exists():
        print(f"FALLO: no existe {args.report}. Corre primero calibrate_precision.py")
        return 2
    report = json.loads(args.report.read_text(encoding="utf-8"))
    raw = report.get("raw")
    if not raw:
        print("FALLO: el informe no trae 'raw' (texto de las replicas); se genero con una version antigua")
        return 2

    basal = json.loads((REPO_ROOT / "shared_data" / "basal_profiles.json").read_text(encoding="utf-8"))
    panel = sorted(basal.get(args.cell_line, {}))

    analysis: dict = {
        "window": args.window,
        "threshold": args.threshold,
        "min_segment": args.min_segment,
        "threshold_note": (
            "tasa de la cola, no de una ventana; provisional, sin fuente: cae en el hueco entre "
            "las colas limpias (0.000-0.020) y las degeneradas (0.109-0.260) medidas el 2026-12-11"
        ),
        "per_target": {},
    }
    for target, replicas in raw.items():
        per_replica = {}
        for key, row in replicas.items():
            text = row.get("text", "") if isinstance(row, dict) else ""
            per_replica[key] = analyze_replica(text, args.window, args.threshold, args.min_segment)
        cov = coverage(per_replica, panel)
        for v in per_replica.values():
            v.pop("prefix_genes", None)  # no se vuelca la lista entera al informe
        analysis["per_target"][target] = {"replicas": per_replica, "coverage": cov}

        print(f"\n=== {target} ===")
        print(
            f"{'replica':<12}{'genes':>7}{'reps':>6}{'tasa':>8}{'degen':>8}"
            f"{'prefijo':>9}{'tasa_pref':>11}{'tasa_cola':>11}"
        )
        for key, v in sorted(per_replica.items()):
            rate = "-" if v["duplicate_rate"] is None else f"{v['duplicate_rate']:.3f}"
            pref = "-" if v["duplicate_rate_prefix"] is None else f"{v['duplicate_rate_prefix']:.3f}"
            tail = "-" if v["tail_rate"] is None else f"{v['tail_rate']:.3f}"
            start = v["degeneration_start"] if v["degeneration_start"] else "-"
            print(
                f"{key:<12}{v['n_genes']:>7}{v['n_duplicates']:>6}{rate:>8}"
                f"{str(start):>8}{v['n_genes_prefix']:>9}{pref:>11}{tail:>11}"
            )
        print(f"\ncobertura sobre los prefijos: union {cov.get('n_union')}, interseccion {cov.get('n_intersection')}")
        print(f"genes por numero de replicas que los nombran: {cov.get('genes_by_coverage')}")
        if panel:
            print(
                f"panel del juego ({cov.get('panel_size')} genes de {args.cell_line}): "
                f"{len(cov.get('panel_in_union', []))} en la union, "
                f"{len(cov.get('panel_in_intersection', []))} en la interseccion"
            )
            if cov.get("panel_in_intersection"):
                print(f"  en las {cov['n_replicas']} replicas: {', '.join(cov['panel_in_intersection'])}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nAnalisis: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
