"""Prueba prerregistrada del tope 400 en un lote nuevo (RISK secciones 7 y 8). CERO GPU.

Esto NO busca nada. La combinacion ya esta elegida y escrita antes de generar:
tope 400 y rangos `cero_por_lista`. Aqui solo se calcula el margen pareado de
cada diana (modelo menos mean-shift, Pearson sobre todos los genes compartidos
`[paper M.3.3.2]`) y se aplica UNA prueba.

Protocolo, fijado en RISK 7.2 y enmendado en 8.3:

- Primaria: prueba de SIGNOS bilateral, alfa 0,05, sobre todas las dianas del
  lote. Con n = 61 hacen falta 39 aciertos; con n = 57, 37. El script calcula el
  umbral exacto para la n que haya, no para la que esperabamos.
- Secundaria: Wilcoxon de rangos con signo. Si las dos discrepan se reporta la
  discrepancia, como en RISK 4z, y no se elige la que mas convenga.
- Una diana que no se pueda medir NO se sustituye: baja la n y se dice (RISK 8.4).

Antes de calcular nada exige que el lote nuevo tenga el MISMO contrato que el de
referencia. Si difiere en un solo campo, los dos lotes no son comparables y el
script se niega: esa comprobacion es `scripts/contract_diff.py`, y aqui se llama
sola para que nadie se la salte con las prisas.

Uso:
    uv run python scripts/confirm_truncation.py \
        --run-dir  /content/drive/MyDrive/cellgemma/holdout_k562_oficial \
        --referencia /content/drive/MyDrive/cellgemma/holdout_k562_efecto25 \
        --truth-bulk /content/truth_gwps/K562_gwps_raw_bulk_01.h5ad \
        --out informes/confirmacion_tope400.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from math import comb
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts import contract_diff as cd  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_TRUTH, EXIT_DIFF, EXIT_MIXED, EXIT_POCAS = 2, 4, 5, 6, 7, 8

#: Prerregistrados en RISK 7.2. Cambiarlos despues de ver numeros es elegir el
#: resultado, asi que no son argumentos de linea de comandos a proposito.
TOPE: int | None = 400
CONVENCION = "cero_por_lista"
ALFA = 0.05
MIN_DIANAS = 20


def umbral_signos(n: int, alfa: float = ALFA) -> int | None:
    """Aciertos necesarios para rechazar con la prueba de signos bilateral.

    Se calcula para la n que haya de verdad, no para la planeada: si cuatro
    dianas se caen, el umbral baja solo y nadie tiene que recordar ajustarlo.
    """
    for k in range(n // 2, n + 1):
        if 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n <= alfa:
            return k
    return None


def p_signos(valores: list[float]) -> tuple[int, int, float]:
    """n sin ceros, aciertos y p bilateral exacta de la prueba de signos."""
    n = sum(1 for v in valores if v != 0.0)
    k = sum(1 for v in valores if v > 0.0)
    if n == 0:
        return 0, 0, 1.0
    cola = sum(comb(n, i) for i in range(0, min(k, n - k) + 1))
    return n, k, min(1.0, 2 * cola / 2**n)


def margenes(run_dir: Path, bulk, controles, decoder, shifts, gene_to_idx, defecto: int = 0) -> dict[str, float]:
    """Margen pareado por diana con la combinacion prerregistrada.

    Cada replica se re-decodifica con el control de SU celula (`cell_idx` de la
    fila) y el mean-shift se promedia sobre esas mismas replicas, para que los dos
    competidores vean exactamente la misma mezcla de celulas."""
    out: dict[str, float] = {}
    control = controles[next(iter(sorted(controles)))]

    for path in sorted(run_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        target = str(data.get("target", path.stem)).upper()
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        comunes = [g for g in control.genes if g in verdad]
        idx = np.array([gene_to_idx[g] for g in comunes])
        y = np.array([verdad[g]["delta"] for g in comunes], dtype=float)
        listas = ts.listas_de(data, gene_to_idx, defecto)
        if not listas:
            continue
        s_ms = rec.pearson(ts.shift_medio(listas, shifts)[idx], y).value
        if s_ms is None:
            continue
        deltas = [
            ts.delta_con(*ts.truncar(up, down, TOPE), controles[c], decoder, CONVENCION) for c, up, down in listas
        ]
        d = np.mean(np.vstack(deltas), axis=0)
        s_mod = rec.pearson(d[idx], y).value
        if s_mod is None:
            continue
        out[target] = float(s_mod - s_ms)
        print(f"  {target}: margen {out[target]:+.4f}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="el lote nuevo, el que se juzga")
    ap.add_argument("--referencia", type=Path, required=True, help="el lote ya medido, para igualar contrato")
    ap.add_argument("--truth-bulk", type=Path, required=True)
    ap.add_argument("--core-control", action="store_true")
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "confirmacion_tope400.json")
    a = ap.parse_args(argv)

    for p in (a.run_dir, a.referencia):
        if not p.is_dir():
            print(f"FALLO: no existe el directorio {p}")
            return EXIT_ENV
    if not a.truth_bulk.exists():
        print(f"FALLO: no existe la verdad {a.truth_bulk}")
        return EXIT_ENV

    try:
        ra, rb = cd.resumen(a.referencia), cd.resumen(a.run_dir)
    except rd.MixedRunDirError as exc:
        print(f"FALLO de homogeneidad: {exc}")
        return EXIT_MIXED
    difs = cd.diferencias(ra["plano"], rb["plano"])
    if difs:
        print("FALLO: los dos lotes NO son comparables, difieren en:")
        for k, va, vb in difs:
            print(f"  {k:<16} referencia={va!r}  nuevo={vb!r}")
        print("Juntar o comparar estos dos lotes daria un numero sin significado (RISK 7.2).")
        return EXIT_DIFF
    print(
        f"contrato identico al de la referencia; precision {rb['plano'].get('precision')}, {rb['n_ficheros']} ficheros"
    )

    from biolab import cellgemma as cg
    from biolab import truth_bulk as tb

    runs = sorted(a.run_dir.glob("*.json"))
    datas = [json.loads(p.read_text(encoding="utf-8")) for p in runs]
    dianas = {str(d.get("target", p.stem)).upper() for p, d in zip(runs, datas, strict=True)}
    try:
        bulk = tb.read_bulk_truth(a.truth_bulk, wanted=dianas, core_control_only=a.core_control)
    except Exception as exc:
        print(f"FALLO leyendo la verdad: {type(exc).__name__}: {exc}")
        return EXIT_TRUTH
    celdas = ts.celdas_del_lote(datas, a.cell_idx)
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
        controles = ts.cargar_controles(a.dataset, celdas, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando el decoder/control: {type(exc).__name__}: {exc}")
        return EXIT_LOAD

    shifts = ts.shifts_por_celula(controles, mean_deltas)
    gene_to_idx = {g: i for i, g in enumerate(controles[celdas[0]].genes)}

    print(f"\ncombinacion prerregistrada: tope {TOPE}, convencion {CONVENCION}")
    print(f"celulas de control en el lote: {list(celdas)}")
    por_diana = margenes(a.run_dir, bulk, controles, decoder, shifts, gene_to_idx, a.cell_idx)
    vals = list(por_diana.values())
    n_medidas, n_lote = len(vals), len(runs)
    print(f"\ndianas medidas {n_medidas} de {n_lote} en el lote")
    if n_medidas < MIN_DIANAS:
        print(f"FALLO: con {n_medidas} dianas la prueba no tiene sentido (minimo {MIN_DIANAS}).")
        return EXIT_POCAS

    n_sin_ceros, gana, p_sig = p_signos(vals)
    umbral = umbral_signos(n_sin_ceros)
    w = rec.wilcoxon_signed_rank(vals)
    rechaza = umbral is not None and gana >= umbral

    print(f"\n--- PRIMARIA: prueba de signos bilateral, alfa {ALFA} ---")
    print(f"  gana {gana} de {n_sin_ceros}; hacian falta {umbral}; p = {p_sig:.4f}")
    print(f"  mediana del margen {st.median(vals):+.4f}")
    print(f"  VEREDICTO: {'se rechaza la nula, el tope 400 mejora' if rechaza else 'no se rechaza la nula'}")
    print(f"\n--- SECUNDARIA: Wilcoxon ({w.get('metodo')}) ---")
    print(f"  p = {w.get('p'):.4f}" if w.get("p") is not None else "  p no disponible")
    if w.get("p") is not None and (w["p"] <= ALFA) != rechaza:
        print("  DISCREPANCIA entre primaria y secundaria: manda la primaria y esto se reporta (RISK 4z).")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "prerregistro": "RISK secciones 7 y 8",
                "tope": TOPE,
                "convencion": CONVENCION,
                "run_dir": str(a.run_dir),
                "referencia": str(a.referencia),
                "precision": rb["plano"].get("precision"),
                "celdas": list(celdas),
                "dianas_en_lote": n_lote,
                "dianas_medidas": n_medidas,
                "signos": {"n": n_sin_ceros, "gana": gana, "umbral": umbral, "p": p_sig, "rechaza": rechaza},
                "wilcoxon": w,
                "mediana_margen": st.median(vals),
                "margenes_por_diana": por_diana,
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
