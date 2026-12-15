"""¿El margen contra el mean-shift depende de la celula control? CERO GPU.

DESCRIPTIVO Y NO PRERREGISTRADO. Lo abre RISK 14.3 despues de ver que la celula
cambia lo que el modelo nombra, asi que no puede decidir nada: se calcula, se
reporta tal cual y no cambia el veredicto de RISK 9, que ya esta publicado.

Que calcula, para cada diana y cada celula por separado:

    margen(celula) = Pearson(delta del modelo con esa celula, verdad)
                   - Pearson(mean-shift de esa celula, verdad)

sobre todos los genes compartidos `[paper M.3.3.2]`, con el tope y la convencion
de rango prerregistrados en RISK 7.2, los mismos de `confirm_truncation.py`.

Despues compara las celulas entre si con Wilcoxon de rangos con signo sobre las
diferencias pareadas por diana (cada diana aporta su propio par), y corrige por
FDR sobre las parejas de celulas. Pareado y no paramétrico: la diana es el
bloque, igual que en RISK 4x.

AVISO QUE HAY QUE LEER ANTES QUE LOS NUMEROS: cada celula aporta `--por-celula`
replicas (2 en el lote actual) contra las 6 que promedia RISK 9. Menos promedio
es mas ruido, asi que **estos margenes no se comparan con el +0,0144 de RISK 9**,
solo entre si.

Uso:
    uv run python scripts/margin_by_cell.py \
        --run-dir /content/drive/MyDrive/cellgemma/holdout_k562_cellidx \
        --truth-bulk /content/drive/MyDrive/cellgemma/verdad/K562_gwps_raw_bulk_01.h5ad \
        --out informes/margin_by_cell.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402
from scripts.cell_consistency import bh_fdr, equilibrar, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_TRUTH, EXIT_MIXED, EXIT_POCAS = 2, 4, 5, 7, 8
MIN_DIANAS = 20


def margenes_por_celula(
    crudas: dict[str, list[dict]],
    bulk,
    controles: dict,
    decoder,
    shifts: dict,
    gene_to_idx: dict[str, int],
    por_celula: int,
) -> dict[str, dict[int, float]]:
    """`{diana: {celula: margen}}`, cada celula con sus propias replicas."""
    from biolab import cellgemma as cg

    control = controles[min(controles)]
    fuera: dict[str, dict[int, float]] = {}
    for target, filas in crudas.items():
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        comunes = [g for g in control.genes if g in verdad]
        if not comunes:
            continue
        idx = np.array([gene_to_idx[g] for g in comunes])
        y = np.array([verdad[g]["delta"] for g in comunes], dtype=float)
        por_diana: dict[int, float] = {}
        for celda in sorted(controles):
            suyas = [f for f in equilibrar(filas, por_celula) if f["celda"] == celda]
            if not suyas:
                continue
            s_ms = rec.pearson(shifts[celda][idx], y).value
            deltas = []
            for f in suyas:
                up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
                deltas.append(ts.delta_con(*ts.truncar(up, down, TOPE), controles[celda], decoder, CONVENCION))
            d = np.mean(np.vstack(deltas), axis=0)
            s_mod = rec.pearson(d[idx], y).value
            if s_ms is None or s_mod is None:
                continue
            por_diana[celda] = float(s_mod - s_ms)
        if por_diana:
            fuera[target] = por_diana
        print(f"  {target}: " + "  ".join(f"c{c} {v:+.4f}" for c, v in sorted(por_diana.items())))
    return fuera


def comparar(por_diana: dict[str, dict[int, float]], celdas: list[int]) -> dict:
    """Wilcoxon pareado por pareja de celulas, con FDR sobre las parejas."""
    pares, ps = [], []
    for i, a in enumerate(celdas):
        for b in celdas[i + 1 :]:
            difs = [v[a] - v[b] for v in por_diana.values() if a in v and b in v]
            w = rec.wilcoxon_signed_rank(difs) if difs else {"p": None}
            pares.append(
                {
                    "celulas": [a, b],
                    "n_dianas": len(difs),
                    "mediana_diferencia": float(np.median(difs)) if difs else None,
                    "gana_la_primera": sum(1 for d in difs if d > 0),
                    "wilcoxon": w,
                }
            )
            ps.append(w.get("p"))
    for par, q in zip(pares, bh_fdr(ps), strict=True):
        par["q_bh"] = q
    return {"parejas": pares}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--truth-bulk", type=Path, required=True)
    ap.add_argument("--core-control", action="store_true")
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0, help="celula de las replicas sin cell_idx")
    ap.add_argument("--por-celula", type=int, default=2)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "margin_by_cell.json")
    a = ap.parse_args(argv)

    if not a.run_dir.is_dir():
        print(f"FALLO: no existe el directorio {a.run_dir}")
        return EXIT_ENV
    if not a.truth_bulk.exists():
        print(f"FALLO: no existe la verdad {a.truth_bulk}")
        return EXIT_ENV
    runs = sorted(a.run_dir.glob("*.json"))
    try:
        homog = rd.assert_homogeneous(runs, lambda p: json.loads(p.read_text(encoding="utf-8")))
    except rd.MixedRunDirError as exc:
        print(f"FALLO: {exc}")
        return EXIT_MIXED
    print(f"directorio homogeneo: precision {homog['precision']}, {homog['n_ficheros']} ficheros")
    print("DESCRIPTIVO, no prerregistrado (RISK 14.3). No decide nada y no toca RISK 9.")

    crudas = replicas_por_diana(a.run_dir, a.cell_idx)
    celdas = sorted({f["celda"] for filas in crudas.values() for f in filas})
    if len(celdas) < 2:
        print("FALLO: con una sola celula no hay nada que comparar.")
        return EXIT_POCAS

    from biolab import cellgemma as cg
    from biolab import truth_bulk as tb

    try:
        bulk = tb.read_bulk_truth(a.truth_bulk, wanted=set(crudas), core_control_only=a.core_control)
    except Exception as exc:
        print(f"FALLO leyendo la verdad: {type(exc).__name__}: {exc}")
        return EXIT_TRUTH
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
        controles = ts.cargar_controles(a.dataset, celdas, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando el decoder/control: {type(exc).__name__}: {exc}")
        return EXIT_LOAD
    shifts = ts.shifts_por_celula(controles, mean_deltas)
    gene_to_idx = {g: i for i, g in enumerate(controles[celdas[0]].genes)}

    print(f"\ncelulas {celdas}; {a.por_celula} replicas por celula; tope {TOPE}, convencion {CONVENCION}")
    por_diana = margenes_por_celula(crudas, bulk, controles, decoder, shifts, gene_to_idx, a.por_celula)
    if len(por_diana) < MIN_DIANAS:
        print(f"FALLO: solo {len(por_diana)} dianas medibles (minimo {MIN_DIANAS}).")
        return EXIT_POCAS

    print(f"\n{'celula':>8}{'n':>6}{'mediana margen':>17}{'gana':>9}")
    resumen_celda = {}
    for c in celdas:
        vals = [v[c] for v in por_diana.values() if c in v]
        if not vals:
            continue
        gana = sum(1 for x in vals if x > 0)
        resumen_celda[c] = {"n": len(vals), "mediana": st.median(vals), "gana": gana}
        print(f"{c:>8}{len(vals):>6}{st.median(vals):>+17.4f}{f'{gana}/{len(vals)}':>9}")

    comp = comparar(por_diana, celdas)
    print(f"\n{'celulas':>10}{'n':>5}{'mediana dif':>14}{'gana 1a':>9}{'p':>10}{'q (BH)':>10}")
    for par in comp["parejas"]:
        p = par["wilcoxon"].get("p")
        print(
            f"{str(par['celulas']):>10}{par['n_dianas']:>5}{par['mediana_diferencia']:>+14.4f}"
            f"{f'{par["gana_la_primera"]}/{par["n_dianas"]}':>9}"
            f"{'None' if p is None else f'{p:.4f}':>10}"
            f"{'None' if par['q_bh'] is None else f'{par["q_bh"]:.4f}':>10}"
        )
    print(
        f"\nRecordatorio: {a.por_celula} replicas por celula contra las 6 de RISK 9. "
        "Estos margenes se comparan ENTRE SI, nunca con el +0,0144 publicado."
    )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "descriptivo_no_prerregistrado": "RISK 14.3",
                "run_dir": str(a.run_dir),
                "precision": homog["precision"],
                "celdas": celdas,
                "por_celula": a.por_celula,
                "tope": TOPE,
                "convencion": CONVENCION,
                "por_celula_resumen": {str(k): v for k, v in resumen_celda.items()},
                "comparacion": comp,
                "margenes_por_diana": {t: {str(c): v for c, v in d.items()} for t, d in por_diana.items()},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nescrito {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
