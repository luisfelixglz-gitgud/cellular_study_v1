"""¿Los genes que CellGemma nombra son los que de verdad responden? (RISK 4z)

Segunda pregunta del lote de 25, con las reglas fijadas en RISK 4z ANTES de
calcular nada. La primera (RISK 4y) medía si el vector completo correlaciona
mejor que el prior y la respuesta fue que no; esta mide si la SELECCION de
genes del modelo es especifica de la diana.

Dos condiciones, y hacen falta las dos:

1. Los genes nombrados estan enriquecidos en los top-200 por |delta| verdadero,
   por encima de lo que daria el azar (hipergeometrico).
2. El top-200 del modelo, ordenado por |delta| PREDICHO, supera al top-200 del
   PRIOR, que es identico para las 25 dianas. Esa es la propiedad que hay que
   batir: la seleccion del modelo si cambia con la diana.

La condicion 1 sola no bastaria: nombrar los genes mas expresados de la celula
ya produce solapamiento sin saber nada de la perturbacion.

Sustitucion declarada: el informe compara contra los DEG significativos a
FDR < 0.05 [paper M.3.3.1] y el pseudobulk de Replogle 2022 no trae p ajustado,
asi que el conjunto verdadero son los de mayor MAGNITUD. No es equivalente.

Cero GPU: usa los JSON ya generados. Necesita el decoder (CPU) y la verdad.

Uso:
    uv run python scripts/named_gene_enrichment.py \
        --run-dir /content/drive/MyDrive/cellgemma/holdout_k562_efecto25 \
        --truth-bulk /content/truth_gwps/K562_gwps_raw_bulk_01.h5ad \
        --out informes/named_gene_enrichment.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import degeneration as dg  # noqa: E402
from biolab import named_genes as ng  # noqa: E402
from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_TRUTH = 2, 4, 5
EXIT_MIXED = 7
MIN_TARGETS = 10


def named_and_predicted(texts: list[str], control, decoder) -> tuple[set[str], dict[str, float], int]:
    """Genes nombrados (union de las replicas) y delta predicho medio.

    La union, sin umbral de "nombrado en k de 6": cualquier k seria una
    constante inventada (CLAUDE.md seccion 1). Se decodifica el PREFIJO
    aprovechable, la misma puerta que el lote.
    """
    from biolab import cellgemma as cg

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    nombrados: set[str] = set()
    stack: list[np.ndarray] = []
    for text in texts:
        prefix = dg.prefix_text(text)
        if not prefix:
            continue
        # parse_output_sentence devuelve NOMBRES (ya filtrados al vocabulario),
        # no indices.
        up, down = cg.parse_output_sentence(prefix, gene_to_idx)
        nombrados |= set(up) | set(down)
        stack.append(cg.decode_lfc(prefix, control, decoder).lfc)
    if not stack:
        return set(), {}, 0
    media = np.mean(np.vstack(stack), axis=0)
    return nombrados, dict(zip(control.genes, (float(x) for x in media), strict=True)), len(stack)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--truth-bulk", type=Path, required=True, help="K562_gwps_raw_bulk_01.h5ad")
    ap.add_argument("--core-control", action="store_true")
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "named_gene_enrichment.json")
    a = ap.parse_args(argv)

    if not a.run_dir.is_dir():
        print(f"FALLO: no existe el directorio {a.run_dir}")
        return EXIT_ENV
    if not a.truth_bulk.exists():
        print(f"FALLO: no existe la verdad {a.truth_bulk}")
        return EXIT_ENV
    runs = sorted(a.run_dir.glob("*.json"))
    if not runs:
        print(f"FALLO: {a.run_dir} no tiene ningun JSON de lote")
        return EXIT_ENV

    try:
        homog = rd.assert_homogeneous(runs, lambda p: json.loads(p.read_text(encoding="utf-8")))
    except rd.MixedRunDirError as exc:
        print(f"FALLO: {exc}")
        return EXIT_MIXED
    print(f"directorio homogeneo: precision {homog['precision']}, {homog['n_ficheros']} ficheros")

    from biolab import cellgemma as cg
    from biolab import truth_bulk as tb

    dianas = {str(json.loads(p.read_text(encoding="utf-8")).get("target", p.stem)).upper() for p in runs}
    try:
        bulk = tb.read_bulk_truth(a.truth_bulk, wanted=dianas, core_control_only=a.core_control)
    except Exception as exc:
        print(f"FALLO leyendo la verdad: {type(exc).__name__}: {exc}")
        return EXIT_TRUTH
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
        control = cg.load_control_cell(a.dataset, a.cell_idx, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando el decoder/control: {type(exc).__name__}: {exc}")
        return EXIT_LOAD

    fondo = set(bulk.genes) & set(control.genes)
    md = np.array([float(mean_deltas[g]) for g in control.genes], dtype=float)
    prior_delta = dict(zip(control.genes, (float(x) for x in rec.mean_shift_delta(md, control.ctrl_expr)), strict=True))
    prior_top = ng.top_by_magnitude({g: v for g, v in prior_delta.items() if g in fondo}, ng.TOP_N_PRIMARIO)

    print(f"fondo: {len(fondo)} genes medidos y en el vocabulario; top-N primario {ng.TOP_N_PRIMARIO}")
    print(f"el conjunto del prior es el MISMO para todas las dianas: {len(prior_top)} genes\n")
    print(f"{'diana':<10}{'nombrados':>10}{'fold':>8}{'p':>10}{'J modelo':>10}{'J prior':>9}{'margen':>9}")

    filas, folds, margenes = {}, [], []
    for path in runs:
        data = json.loads(path.read_text(encoding="utf-8"))
        target = str(data.get("target", path.stem)).upper()
        if target not in bulk.delta:
            filas[target] = {"skipped": "la diana no esta en la verdad"}
            continue
        texts = [r.get("text", "") for r in data.get("replicates", []) if (r.get("stats") or {}).get("usable")]
        nombrados, pred, n_used = named_and_predicted(texts, control, decoder)
        if not nombrados:
            filas[target] = {"skipped": "ninguna replica con prefijo"}
            continue

        verdad = {g: v["delta"] for g, v in bulk.as_mapping(target).items() if g in fondo}
        verdad_top = ng.top_by_magnitude(verdad, ng.TOP_N_PRIMARIO)
        modelo_top = ng.top_by_magnitude({g: v for g, v in pred.items() if g in fondo}, ng.TOP_N_PRIMARIO)

        enr = ng.enrichment(nombrados, verdad_top, fondo)
        ov_modelo = ng.enrichment(modelo_top, verdad_top, fondo)
        ov_prior = ng.enrichment(prior_top, verdad_top, fondo)
        margen = (
            None
            if ov_modelo["jaccard"] is None or ov_prior["jaccard"] is None
            else ov_modelo["jaccard"] - ov_prior["jaccard"]
        )
        filas[target] = {
            "n_replicas_usadas": n_used,
            "nombrados": enr,
            "overlap_modelo": ov_modelo,
            "overlap_prior": ov_prior,
            "margen_jaccard": margen,
            "secundarios": {
                str(n): {
                    "modelo": ng.enrichment(
                        ng.top_by_magnitude({g: v for g, v in pred.items() if g in fondo}, n),
                        ng.top_by_magnitude(verdad, n),
                        fondo,
                    )["jaccard"],
                    "prior": ng.enrichment(
                        ng.top_by_magnitude({g: v for g, v in prior_delta.items() if g in fondo}, n),
                        ng.top_by_magnitude(verdad, n),
                        fondo,
                    )["jaccard"],
                }
                for n in ng.TOP_N_SECUNDARIOS
            },
        }
        if enr["log2_fold"] is not None:
            folds.append(enr["log2_fold"])
        if margen is not None:
            margenes.append(margen)
        print(
            f"{target:<10}{enr['n_seleccion']:>10}{enr['fold']:>8.2f}{enr['p_hipergeometrico']:>10.2g}"
            f"{ov_modelo['jaccard']:>10.3f}{ov_prior['jaccard']:>9.3f}{margen:>9.3f}"
        )

    cond = ng.resumen_condiciones(folds, margenes)
    print("\n--- RISK 4z, las dos condiciones ---")
    c1, c2 = cond["condicion_1_enriquecimiento"], cond["condicion_2_supera_al_prior"]
    print(
        f"1. enriquecimiento de los nombrados: mediana log2(fold) {c1['mediana_log2_fold']}, "
        f"Wilcoxon {c1['wilcoxon']['metodo']} p = {c1['wilcoxon']['p']} -> {'PASA' if c1['pasa'] else 'NO PASA'}"
    )
    print(
        f"2. supera al conjunto del prior:     mediana del margen {c2['mediana_margen_jaccard']}, "
        f"Wilcoxon {c2['wilcoxon']['metodo']} p = {c2['wilcoxon']['p']} -> {'PASA' if c2['pasa'] else 'NO PASA'}"
    )
    print(f"\nRESPUESTA: {'SI' if cond['contestada_que_si'] else 'NO'} (hacen falta las dos)")
    if len(folds) < MIN_TARGETS:
        print(f"\n  AVISO: solo {len(folds)} dianas evaluables, menos de {MIN_TARGETS}. No decide nada.")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "prerregistro": "RISK 4z",
                "run_dir": str(a.run_dir),
                "verdad": str(a.truth_bulk),
                "top_n_primario": ng.TOP_N_PRIMARIO,
                "n_fondo": len(fondo),
                "sustitucion_declarada": (
                    "el conjunto verdadero son los top-N por |delta|, no los DEG significativos a "
                    "FDR<0.05 del informe [paper M.3.3.1]: el pseudobulk de Replogle 2022 no trae p ajustado"
                ),
                "condiciones": cond,
                "by_target": filas,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nEscrito {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
