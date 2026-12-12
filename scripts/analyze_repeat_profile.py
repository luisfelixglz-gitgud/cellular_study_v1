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

El umbral de densidad es un parametro, no un numero a dedo: por defecto
`--threshold 0.08`, que es ~6 veces la densidad de fondo medida (~1.2 %), y queda
marcado como provisional hasta fijarlo con mas perturbaciones.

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
# ~6x la densidad de fondo medida el 2026-12-11 (6 y 8 repetidos en 461 y 649
# genes = 1.3 % y 1.2 %). Provisional, sin fuente: se reporta y se puede cambiar.
THRESHOLD = 0.08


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


def degeneration_start(flags: list[int], window: int = WINDOW, threshold: float = THRESHOLD) -> int | None:
    """Posicion (1-based) donde empieza la primera ventana que pasa el umbral.

    None si ninguna lo pasa: entonces la lista entera esta por debajo del umbral y
    no hay cola que recortar.
    """
    for w, density in enumerate(density_profile(flags, window)):
        if density >= threshold:
            return w * window + 1
    return None


def analyze_replica(text: str, window: int = WINDOW, threshold: float = THRESHOLD) -> dict:
    genes = gene_sequence(text)
    flags = duplicate_flags(genes)
    start = degeneration_start(flags, window, threshold)
    prefix = genes[: start - 1] if start else genes
    return {
        "n_genes": len(genes),
        "n_duplicates": sum(flags),
        "duplicate_rate": (sum(flags) / len(genes)) if genes else None,
        "degeneration_start": start,
        "n_genes_prefix": len(prefix),
        "duplicate_rate_prefix": (sum(duplicate_flags(prefix)) / len(prefix)) if prefix else None,
        "density_profile": [round(d, 3) for d in density_profile(flags, window)],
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
        help="densidad de repetidos que marca el inicio de la cola degenerada (provisional, sin fuente)",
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
        "threshold_note": "provisional, sin fuente: ~6x la densidad de fondo medida (~1.2 %)",
        "per_target": {},
    }
    for target, replicas in raw.items():
        per_replica = {}
        for key, row in replicas.items():
            text = row.get("text", "") if isinstance(row, dict) else ""
            per_replica[key] = analyze_replica(text, args.window, args.threshold)
        cov = coverage(per_replica, panel)
        for v in per_replica.values():
            v.pop("prefix_genes", None)  # no se vuelca la lista entera al informe
        analysis["per_target"][target] = {"replicas": per_replica, "coverage": cov}

        print(f"\n=== {target} ===")
        print(f"{'replica':<12}{'genes':>7}{'reps':>6}{'tasa':>8}{'degen':>8}{'prefijo':>9}{'tasa_pref':>11}")
        for key, v in sorted(per_replica.items()):
            rate = "-" if v["duplicate_rate"] is None else f"{v['duplicate_rate']:.3f}"
            pref = "-" if v["duplicate_rate_prefix"] is None else f"{v['duplicate_rate_prefix']:.3f}"
            start = v["degeneration_start"] if v["degeneration_start"] else "-"
            print(
                f"{key:<12}{v['n_genes']:>7}{v['n_duplicates']:>6}{rate:>8}"
                f"{str(start):>8}{v['n_genes_prefix']:>9}{pref:>11}"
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
