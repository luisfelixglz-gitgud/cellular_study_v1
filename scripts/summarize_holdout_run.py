"""Resumen del lote retenido: motivos de parada, degeneracion y cobertura.

Lee los JSON por diana que escribe `scripts/generate_holdout_batch.py` y contesta
las tres preguntas que deciden si el lote sirve, SIN tocar la GPU y sin mirar
ninguna verdad experimental:

1. **Por que paro cada replica.** `eos`, `density`, `max_tokens` u `other`. Solo
   `max_tokens` mutila una lista legitima (RISK 4n). En ficheros anteriores al
   2026-12-12 el motivo se reconstruye de `truncated` y `stopped_by_density`.
2. **Donde empieza la cola degenerada.** Distribucion de `degeneration_start` en
   genes. Si se amontona cerca del minimo del criterio (`MIN_SEGMENT`), el
   umbral esta cortando prefijos legitimos y hay que revisarlo; si se reparte,
   esta midiendo degeneracion de verdad.
3. **Amputacion.** Dentro de cada diana se compara la longitud de las replicas
   que cerraron solas (`eos`) con la de los prefijos que corto el cortador
   (`density`). Si el cortador amputa, sus prefijos saldran sistematicamente mas
   cortos que las listas que el modelo cerro por su cuenta. Si salen parecidos o
   mas largos, esta cortando donde la lista ya se habia acabado.
4. **Cobertura por gen (R8).** Un gen nombrado en m de M replicas arrastra la
   linea base en las M-m restantes, asi que su varianza mide cobertura y no
   biologia. Se informa, por diana, de cuantos genes aparecen en TODAS las
   replicas y cuantos en una sola.

Uso:
    uv run python scripts/summarize_holdout_run.py --out-dir data/holdout_runs/k562
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import cellgemma as cg  # noqa: E402
from biolab import degeneration as dg  # noqa: E402


def infer_stop_reason(row: dict) -> str:
    """Motivo de parada de una replica, tambien en ficheros viejos.

    Antes de RISK 4n no habia `stop_reason` y `truncated` valia `not
    stopped_at_eos`, asi que marcaba igual el tope de tokens y el corte por
    densidad. Aqui se reconstruye con la informacion que si estaba.
    """
    reason = row.get("stop_reason")
    if reason:
        return str(reason)
    if row.get("stopped_at_eos"):
        return "eos"
    if row.get("stopped_by_density"):
        return "density"
    n_new, cap = row.get("n_new_tokens"), row.get("max_new_tokens")
    if isinstance(n_new, int) and isinstance(cap, int) and n_new >= cap:
        return "max_tokens"
    return "other"


def quartiles(values: Sequence[float]) -> dict:
    """Mediana e IQR, o None si no hay datos: nunca un 0.0 inventado."""
    if not values:
        return {"n": 0, "median": None, "iqr": None, "min": None, "max": None}
    a = np.asarray(values, dtype=float)
    return {
        "n": len(a),
        "median": float(np.median(a)),
        "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def gene_coverage(texts: Sequence[str]) -> dict:
    """Cuantas replicas nombran cada gen (R8).

    Se cuenta sobre el PREFIJO APROVECHABLE de cada replica, no sobre el texto
    entero: la cola degenerada no es cobertura. La regla de deduplicacion es la
    unica del repositorio.
    """
    n = len(texts)
    if n == 0:
        return {"n_replicates": 0, "n_genes_union": 0, "in_all": 0, "in_one": 0, "mean_fraction": None}
    counts: Counter[str] = Counter()
    for text in texts:
        # `genes` del prefijo ya viene sin signo y cortado donde empieza la cola
        counts.update(dict.fromkeys(dg.usable_prefix(text).genes).keys())  # cada gen, una vez
    return {
        "n_replicates": n,
        "n_genes_union": len(counts),
        "in_all": sum(1 for c in counts.values() if c == n),
        "in_one": sum(1 for c in counts.values() if c == 1),
        "mean_fraction": float(np.mean([c / n for c in counts.values()])) if counts else None,
    }


@dataclass(frozen=True)
class TargetSummary:
    target: str
    precision: str | None
    n_replicates: int
    n_usable: int
    complete: bool
    stop_reasons: dict
    prefix_genes: dict
    # Mismo dato separado por motivo de parada: es la prueba de si el cortador
    # amputa listas legitimas o corta donde ya no habia lista.
    prefix_by_stop_reason: dict
    degeneration_start: dict
    coverage: dict


def summarize_target(data: dict) -> TargetSummary:
    rows = list(data.get("replicates") or [])
    usable_rows = [r for r in rows if (r.get("stats") or {}).get("usable")]
    starts = [
        r["stats"]["degeneration_start"] for r in rows if (r.get("stats") or {}).get("degeneration_start") is not None
    ]
    return TargetSummary(
        target=str(data.get("target", "?")),
        precision=data.get("precision"),
        n_replicates=len(rows),
        n_usable=len(usable_rows),
        complete=bool(data.get("complete")),
        stop_reasons=dict(Counter(infer_stop_reason(r) for r in rows)),
        prefix_genes=quartiles([r["stats"]["n_genes_prefix"] for r in usable_rows if r.get("stats")]),
        prefix_by_stop_reason={
            reason: quartiles(
                [r["stats"]["n_genes_prefix"] for r in usable_rows if r.get("stats") and infer_stop_reason(r) == reason]
            )
            for reason in sorted({infer_stop_reason(r) for r in usable_rows})
        },
        degeneration_start=quartiles(starts),
        coverage=gene_coverage([r.get("text", "") for r in usable_rows]),
    )


def read_run(out_dir: Path) -> list[dict]:
    """Los JSON por diana del directorio, en orden de nombre. Un fichero ilegible
    se informa aparte en vez de romper el resumen."""
    out: list[dict] = []
    for path in sorted(out_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append({"target": path.stem, "error": "ilegible"})
            continue
        if isinstance(data, dict) and "replicates" in data:
            out.append(data)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True, help="directorio de scripts/generate_holdout_batch.py")
    ap.add_argument("--json", type=Path, default=None, help="escribir el resumen completo aqui")
    a = ap.parse_args(argv)

    runs = read_run(a.out_dir)
    broken = [r["target"] for r in runs if r.get("error")]
    summaries = [summarize_target(r) for r in runs if not r.get("error")]
    if not summaries:
        print(f"No hay ficheros de diana legibles en {a.out_dir}")
        return 2

    reasons: Counter[str] = Counter()
    for s in summaries:
        reasons.update(s.stop_reasons)
    all_starts = [s.degeneration_start["median"] for s in summaries if s.degeneration_start["median"] is not None]
    all_prefix = [s.prefix_genes["median"] for s in summaries if s.prefix_genes["median"] is not None]
    incomplete = [s.target for s in summaries if not s.complete]

    print(f"dianas: {len(summaries)}   completas: {sum(s.complete for s in summaries)}")
    print(f"replicas: {sum(s.n_replicates for s in summaries)}   aprovechables: {sum(s.n_usable for s in summaries)}")
    print(f"motivos de parada: {dict(reasons)}")
    print(f"MIN_SEGMENT del criterio: {dg.MIN_SEGMENT} genes, umbral {dg.THRESHOLD}")
    print(f"inicio de la cola degenerada (mediana por diana): {quartiles(all_starts)}")
    print(f"prefijo aprovechable en genes (mediana por diana): {quartiles(all_prefix)}")
    print(f"tope del contrato: {cg.OFFICIAL_MAX_NEW_TOKENS} tokens")
    if incomplete:
        print(f"AVISO: dianas por debajo del minimo: {incomplete}")
    if broken:
        print(f"AVISO: ficheros ilegibles: {broken}")
    print("\n  diana        usab/rep  prefijo mediana [min-max]   degen mediana   genes union  en todas  en una")
    for s in summaries:
        p, d, c = s.prefix_genes, s.degeneration_start, s.coverage
        rng = f"[{p['min']:.0f}-{p['max']:.0f}]" if p["min"] is not None else "[-]"
        print(
            f"  {s.target:<12} {s.n_usable}/{s.n_replicates:<7} "
            f"{p['median'] if p['median'] is not None else '-':>7} {rng:<12} "
            f"{d['median'] if d['median'] is not None else '-':>8}      "
            f"{c['n_genes_union']:>8}  {c['in_all']:>8}  {c['in_one']:>6}"
        )
    # Amputacion: dentro de cada diana, mediana del prefijo segun quien corto.
    pairs = [
        (s.target, s.prefix_by_stop_reason["eos"]["median"], s.prefix_by_stop_reason["density"]["median"])
        for s in summaries
        if s.prefix_by_stop_reason.get("eos", {}).get("median") is not None
        and s.prefix_by_stop_reason.get("density", {}).get("median") is not None
    ]
    print("\n¿Amputa el cortador? Mediana del prefijo por quien corto, dentro de cada diana:")
    if not pairs:
        print("  Sin dianas que tengan los dos motivos: no se puede comparar.")
    else:
        shorter = [t for t, eos, den in pairs if den < eos]
        ratios = [den / eos for _t, eos, den in pairs if eos]
        print(
            f"  dianas comparables: {len(pairs)}   con el prefijo cortado MAS CORTO que el cerrado solo: {len(shorter)}"
        )
        print(f"  razon densidad/eos: {quartiles(ratios)}")
        print("  Una razon por debajo de 1 de forma sistematica es amputacion; alrededor de 1 o por")
        print("  encima significa que el cortador corta donde la lista ya se habia acabado.")
        for t, eos, den in pairs:
            print(f"    {t:<12} eos {eos:>7.1f}   densidad {den:>7.1f}   razon {den / eos:.2f}" if eos else f"    {t}")
    if a.json is not None:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_targets": len(summaries),
            "stop_reasons": dict(reasons),
            "min_segment": dg.MIN_SEGMENT,
            "threshold": dg.THRESHOLD,
            "degeneration_start_of_medians": quartiles(all_starts),
            "prefix_genes_of_medians": quartiles(all_prefix),
            "amputation": {
                "n_comparable": len(pairs),
                "n_density_shorter": sum(1 for _t, eos, den in pairs if den < eos),
                "ratio_density_over_eos": quartiles([den / eos for _t, eos, den in pairs if eos]),
                "by_target": {t: {"eos": eos, "density": den} for t, eos, den in pairs},
            },
            "incomplete": incomplete,
            "unreadable": broken,
            "by_target": [asdict(s) for s in summaries],
        }
        a.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\nResumen: {a.json}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
