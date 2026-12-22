"""Consistencia entre replicas del lote retenido: senal frente a ruido de muestreo.

La pregunta que contesta, que NO es la del Normalized Recovery: ¿sirve este
modelo para deducir variables propias? Para eso hacen falta dos cosas distintas
y esta es solo la primera:

(a) **Reproducibilidad.** Dos replicas de la MISMA diana a T=0.7 tienen que
    parecerse mas entre si que dos replicas de dianas DISTINTAS. Si no, lo que
    el modelo emite es ruido de muestreo y cualquier variable que se lea encima
    mide la semilla. Esto se mide aqui, con los JSON ya generados y sin GPU.
(b) **Acierto.** Que lo reproducible sea ademas correcto. Eso solo lo dice la
    verdad (`scripts/normalized_recovery.py`): un modelo puede repetir el mismo
    error seis veces.

Esta medida es una COTA OPTIMISTA del ruido, por una razon concreta del piloto:
sus replicas comparten la celula control (`Source:` identico), asi que su
dispersion mide muestreo a T=0.7 y no variacion de estado celular. Si la senal
no separa aqui, separa aun peor con celulas distintas.

Se mide sobre el PREFIJO APROVECHABLE de cada replica (misma puerta que el
lote), nunca sobre el texto entero.

Uso:
    uv run python scripts/replicate_consistency.py \
        --run-dir data/holdout_runs/k562 \
        --out data/reports/replicate_consistency.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import agreement as ag  # noqa: E402
from biolab import degeneration as dg  # noqa: E402
from biolab import run_dir as rd  # noqa: E402

EXIT_ENV, EXIT_LOAD = 2, 4
# Mezclar precisiones o contratos en un directorio contamina la mediana en silencio.
EXIT_MIXED = 7
# Parejas entre dianas distintas que se muestrean. Todas serian O(n^2 m^2): con
# 20 dianas y 6 replicas son 6.840 parejas y cada una decodifica dos vectores.
MAX_INTER_PAIRS = 400
SEED = 0
METRICAS = ("sign_agreement", "jaccard_topk", "rank_spearman", "lfc_spearman")


def read_replicates(run_dir: Path) -> dict[str, list[str]]:
    """`{diana: [prefijo aprovechable, ...]}`, solo replicas con prefijo."""
    out: dict[str, list[str]] = {}
    for path in sorted(run_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aviso] JSON ilegible omitido: {path} ({exc})", file=sys.stderr)
            continue
        target = str(data.get("target", path.stem)).upper()
        textos = []
        for r in data.get("replicates", []):
            if not (r.get("stats") or {}).get("usable"):
                continue
            prefijo = dg.prefix_text(str(r.get("text", "")))
            if prefijo:
                textos.append(prefijo)
        if textos:
            out[target] = textos
    return out


def pair_metrics(a: dict, b: dict) -> dict:
    """Las cuatro metricas de acuerdo para una pareja de replicas ya parseadas."""
    agree, n_shared = ag.sign_agreement(a["signs"], b["signs"])
    rho, _p, n_rank = ag.signed_rank_spearman(a["weights"], b["weights"])
    fila = {
        "sign_agreement": agree,
        "n_shared": n_shared,
        "jaccard_topk": ag.jaccard(a["up"] + a["down"], b["up"] + b["down"]),
        "rank_spearman": rho,
        "n_rank": n_rank,
        "lfc_spearman": None,
    }
    if a["lfc"] is not None and b["lfc"] is not None:
        fila["lfc_spearman"] = ag.vector_spearman(a["lfc"], b["lfc"])[0]
    return fila


def resumen(filas: list[dict]) -> dict:
    """Mediana e IQR por metrica. Sin valores, None: nunca un 0.0 inventado."""
    out: dict = {"n_pares": len(filas)}
    for m in METRICAS:
        vals = [f[m] for f in filas if f.get(m) is not None]
        out[m] = (
            {
                "n": len(vals),
                "median": float(np.median(vals)),
                "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            }
            if vals
            else {"n": 0, "median": None, "iqr": None}
        )
    return out


def separacion(intra: dict, inter: dict) -> dict:
    """Mediana intra menos mediana inter, por metrica.

    Positivo es lo que tiene que pasar: dos replicas de la misma diana se
    parecen MAS que dos de dianas distintas. Cero o negativo significa que la
    diana no cambia la salida, y entonces no hay variable que deducir.
    """
    out = {}
    for m in METRICAS:
        a, b = intra[m]["median"], inter[m]["median"]
        out[m] = None if a is None or b is None else float(a - b)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0)
    ap.add_argument(
        "--no-decoder",
        action="store_true",
        help="solo metricas de lista (signo, jaccard, rango): no baja el decoder",
    )
    ap.add_argument("--max-inter-pairs", type=int, default=MAX_INTER_PAIRS)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "replicate_consistency.json")
    a = ap.parse_args(argv)

    if not a.run_dir.is_dir():
        print(f"FALLO: no existe el directorio {a.run_dir}")
        return EXIT_ENV
    try:
        homog = rd.assert_homogeneous(
            sorted(a.run_dir.glob("*.json")), lambda p: json.loads(p.read_text(encoding="utf-8"))
        )
    except rd.MixedRunDirError as exc:
        print(f"FALLO: {exc}")
        return EXIT_MIXED
    print(f"directorio homogeneo: precision {homog['precision']}, {homog['n_ficheros']} ficheros")
    replicas = read_replicates(a.run_dir)
    if not replicas:
        print(f"FALLO: {a.run_dir} no tiene ninguna replica con prefijo aprovechable")
        return EXIT_ENV

    from biolab import cellgemma as cg

    control = decoder = None
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        genes = tuple(g.upper() for g in controls[a.dataset]["genes"])
        if not a.no_decoder:
            decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
            control = cg.load_control_cell(a.dataset, a.cell_idx, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando: {type(exc).__name__}: {exc}")
        return EXIT_LOAD

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    parsed: dict[str, list[dict]] = {}
    for target, textos in replicas.items():
        filas = []
        for texto in textos:
            up, down = cg.parse_output_sentence(texto, gene_to_idx)
            signs, weights = ag.as_signed(up, down)
            filas.append(
                {
                    "up": up,
                    "down": down,
                    "signs": signs,
                    "weights": weights,
                    "lfc": cg.decode_lfc(texto, control, decoder).lfc if decoder is not None else None,
                }
            )
        parsed[target] = filas

    n_rep = {t: len(v) for t, v in parsed.items()}
    print(f"replicas con prefijo: {sum(n_rep.values())} en {len(n_rep)} dianas {sorted(set(n_rep.values()))}")

    intra_filas, por_diana = [], {}
    for target, filas in parsed.items():
        propias = [pair_metrics(x, y) for x, y in itertools.combinations(filas, 2)]
        intra_filas += propias
        por_diana[target] = {"n_replicas": len(filas), **resumen(propias)} if propias else {"n_replicas": len(filas)}

    # Parejas entre dianas distintas, muestreadas con semilla fija para que la
    # cifra sea reproducible y no dependa del orden del directorio.
    todas = [
        ((ta, i), (tb, j))
        for ta, tb in itertools.combinations(sorted(parsed), 2)
        for i in range(len(parsed[ta]))
        for j in range(len(parsed[tb]))
    ]
    rnd = random.Random(SEED)
    muestra = todas if len(todas) <= a.max_inter_pairs else rnd.sample(todas, a.max_inter_pairs)
    inter_filas = [pair_metrics(parsed[ta][i], parsed[tb][j]) for (ta, i), (tb, j) in muestra]

    intra, inter = resumen(intra_filas), resumen(inter_filas)
    sep = separacion(intra, inter)
    report = {
        "run_dir": str(a.run_dir),
        "dataset": a.dataset,
        "con_decoder": decoder is not None,
        "inter_pares_totales": len(todas),
        "inter_pares_muestreados": len(muestra),
        "semilla_muestreo": SEED,
        "intra_diana": intra,
        "inter_diana": inter,
        "separacion_intra_menos_inter": sep,
        "por_diana": por_diana,
        "caveats": [
            "Esto es REPRODUCIBILIDAD, no acierto: dos replicas pueden repetir el mismo error. "
            "El acierto lo mide scripts/normalized_recovery.py contra la verdad.",
            "Cota OPTIMISTA del ruido: las replicas del piloto comparten celula control, asi que "
            "su dispersion mide muestreo a T=0.7 y no variacion de estado celular.",
            "Medido sobre el prefijo aprovechable de cada replica, nunca sobre el texto entero.",
        ],
    }

    print("\nmetrica            intra (misma diana)   inter (dianas distintas)   separacion")
    for m in METRICAS:
        col = [f"{v:.4f}" if v is not None else "None" for v in (intra[m]["median"], inter[m]["median"])]
        col.append(f"{sep[m]:+.4f}" if sep[m] is not None else "None")
        print(f"  {m:<17} {col[0]:>12}{col[1]:>22}{col[2]:>14}")
    print(
        "\nLectura: la separacion tiene que ser POSITIVA en las cuatro. Cero o negativa significa "
        "que la diana no cambia la salida, y entonces no hay variable que deducir."
    )
    for c in report["caveats"]:
        print(f"  AVISO: {c}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nInforme: {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
