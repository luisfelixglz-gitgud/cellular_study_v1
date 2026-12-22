"""Prueba prerregistrada de RISK 11: ¿la celula control cambia lo que genera el
modelo, o las replicas solo miden ruido de muestreo? CERO GPU.

La pregunta no es la de `scripts/replicate_consistency.py`, que compara parejas
de la MISMA diana contra parejas de dianas DISTINTAS. Aqui TODAS las parejas son
de la misma diana, y lo que se compara es:

- **intra celula**: dos replicas con el mismo `cell_idx`. Su diferencia es solo
  muestreo a T=0.7.
- **inter celula**: dos replicas con `cell_idx` distinto. Su diferencia es
  muestreo MAS el estado de la celula control.

Si la celula no aporta nada, las dos distribuciones coinciden, y entonces la
limitacion 6 de RISK 5 (celula fija) no estaba escondiendo ruido.

Protocolo, fijado en RISK 11 antes de generar y en RISK 13.5 antes de ver
numeros, y que este script no deja negociar:

- La unidad es la PAREJA, y las parejas se agregan sobre todas las dianas.
- Una prueba por metrica, Mann-Whitney bilateral, con FDR de Benjamini-Hochberg
  sobre la familia de las cuatro.
- PRIMARIA equilibrada: de cada celula se toman las `--por-celula` primeras
  replicas aprovechables POR ORDEN DE SEMILLA. Con 2 por celula cada una aporta
  un par intra, asi que la mediana intra no la decide la celula que mas replicas
  tenga (el lote quedo 4 + 2 + 2).
- SENSIBILIDAD: lo mismo con todas las replicas. Si discrepan, manda la primaria
  y se reporta la discrepancia.

El `lfc` de cada replica se decodifica con el control de SU celula; usar uno solo
mezclaria regimenes (RISK 13).

Uso:
    uv run python scripts/cell_consistency.py \
        --run-dir /content/drive/MyDrive/cellgemma/holdout_k562_cellidx \
        --out informes/cell_consistency.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import agreement as ag  # noqa: E402
from biolab import degeneration as dg  # noqa: E402
from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts.replicate_consistency import METRICAS, pair_metrics, resumen  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_MIXED, EXIT_POCAS = 2, 4, 7, 8

#: Replicas por celula de la primaria. Fijado en RISK 13.5 antes de ver numeros.
POR_CELULA = 2
ALFA = 0.05
#: Por debajo de esto la prueba no tiene sentido y el script lo dice.
MIN_PARES = 20


def bh_fdr(ps: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg sobre los p que existen; los None salen None."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    if not idx:
        return [None] * len(ps)
    vals = np.array([ps[i] for i in idx], dtype=float)
    orden = np.argsort(vals)
    n = vals.size
    q = vals[orden] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    fuera: list[float | None] = [None] * len(ps)
    for pos, i in enumerate(orden):
        fuera[idx[i]] = float(min(1.0, q[pos]))
    return fuera


def replicas_por_diana(run_dir: Path, defecto: int = 0) -> dict[str, list[dict]]:
    """`{diana: [{celda, seed, prefijo}, ...]}` ordenado por semilla.

    El orden por semilla es lo que hace reproducible la eleccion de la primaria:
    el orden del fichero depende de en que pasada se genero cada replica.
    """
    fuera: dict[str, list[dict]] = {}
    for path in sorted(run_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[aviso] JSON ilegible omitido: {path} ({exc})", file=sys.stderr)
            continue
        raw_target = data.get("target") or data.get("drug") or data.get("id") or path.stem
        target = str(raw_target).strip().upper()
        filas = []
        for r in data.get("replicates", []):
            is_usable = bool((r.get("stats") or {}).get("usable") or r.get("usable"))
            if not is_usable:
                continue
            prefijo = dg.prefix_text(str(r.get("text", "")))
            if not prefijo:
                continue
            celda = r.get("cell_idx")
            filas.append(
                {
                    "celda": defecto if celda is None else int(celda),
                    "seed": int(r.get("seed", -1)),
                    "prefijo": prefijo,
                    "n_genes_usable": len(dg.gene_sequence(prefijo)),
                }
            )
        if filas:
            fuera[target] = sorted(filas, key=lambda f: f["seed"])
    return fuera


def equilibrar(filas: list[dict], por_celula: int) -> list[dict]:
    """Las `por_celula` primeras replicas de cada celula, por orden de semilla.

    Una celula con menos de `por_celula` aporta las que tenga: se reporta, no se
    rellena ni se descarta la diana entera.
    """
    vistas: dict[int, int] = {}
    fuera = []
    for f in filas:
        n = vistas.get(f["celda"], 0)
        if n >= por_celula:
            continue
        vistas[f["celda"]] = n + 1
        fuera.append(f)
    return fuera


def parejas(parsed: list[dict]) -> tuple[list[dict], list[dict]]:
    """Parejas intra celula e inter celula de UNA diana."""
    intra, inter = [], []
    for a, b in itertools.combinations(parsed, 2):
        fila = pair_metrics(a, b)
        (intra if a["celda"] == b["celda"] else inter).append(fila)
    return intra, inter


def contraste(intra: list[dict], inter: list[dict]) -> dict:
    """Mann-Whitney por metrica + FDR sobre la familia de las cuatro."""
    crudos, filas = [], {}
    for m in METRICAS:
        x = [f[m] for f in intra if f.get(m) is not None]
        y = [f[m] for f in inter if f.get(m) is not None]
        mw = rec.mann_whitney_u(x, y)
        mediana = {
            "intra": float(np.median(x)) if x else None,
            "inter": float(np.median(y)) if y else None,
        }
        mediana["intra_menos_inter"] = (
            None if mediana["intra"] is None or mediana["inter"] is None else mediana["intra"] - mediana["inter"]
        )
        filas[m] = {"medianas": mediana, "mann_whitney": mw}
        crudos.append(mw.get("p"))
    for m, q in zip(METRICAS, bh_fdr(crudos), strict=True):
        filas[m]["q_bh"] = q
    return filas


def analizar(parsed_por_diana: dict[str, list[dict]]) -> dict:
    intra_todas, inter_todas = [], []
    for filas in parsed_por_diana.values():
        a, b = parejas(filas)
        intra_todas += a
        inter_todas += b
    return {
        "n_dianas": len(parsed_por_diana),
        "n_pares_intra": len(intra_todas),
        "n_pares_inter": len(inter_todas),
        "intra": resumen(intra_todas),
        "inter": resumen(inter_todas),
        "contraste": contraste(intra_todas, inter_todas),
    }


def imprimir(titulo: str, res: dict) -> None:
    print(f"\n--- {titulo} ---")
    print(f"dianas {res['n_dianas']}, pares intra {res['n_pares_intra']}, pares inter {res['n_pares_inter']}")
    print(f"{'metrica':<18}{'intra':>10}{'inter':>10}{'dif':>10}{'p':>10}{'q (BH)':>10}")
    for m in METRICAS:
        c = res["contraste"][m]
        med, mw = c["medianas"], c["mann_whitney"]

        def f(v, d=4):
            return "None" if v is None else f"{v:.{d}f}"

        print(
            f"{m:<18}{f(med['intra']):>10}{f(med['inter']):>10}"
            f"{f(med['intra_menos_inter']):>10}{f(mw.get('p')):>10}{f(c['q_bh']):>10}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0, help="celula de las replicas sin cell_idx (lotes viejos)")
    ap.add_argument("--por-celula", type=int, default=POR_CELULA)
    ap.add_argument("--no-decoder", action="store_true", help="salta lfc_spearman; no necesita el decoder")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "cell_consistency.json")
    a = ap.parse_args(argv)

    if not a.run_dir.is_dir():
        print(f"FALLO: no existe el directorio {a.run_dir}")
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

    crudas = replicas_por_diana(a.run_dir, a.cell_idx)
    if not crudas:
        print("FALLO: ninguna replica con prefijo aprovechable")
        return EXIT_ENV
    celdas = sorted({f["celda"] for filas in crudas.values() for f in filas})
    reparto: dict[str, int] = {}
    for filas in crudas.values():
        clave = "+".join(str(sum(1 for f in filas if f["celda"] == c)) for c in celdas)
        reparto[clave] = reparto.get(clave, 0) + 1
    print(f"celulas en el lote: {celdas}; reparto por diana {reparto}")
    if len(celdas) < 2:
        print("FALLO: con una sola celula no hay parejas inter que comparar.")
        return EXIT_POCAS

    from biolab import cellgemma as cg

    controles: dict[int, object] = {}
    decoder = None
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        genes = tuple(g.upper() for g in controls[a.dataset]["genes"])
        if not a.no_decoder:
            decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
            controles = {c: cg.load_control_cell(a.dataset, c, controls, mean_deltas) for c in celdas}
    except Exception as exc:
        print(f"FALLO cargando el decoder/control: {type(exc).__name__}: {exc}")
        return EXIT_LOAD
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    def parsear(filas: list[dict]) -> list[dict]:
        fuera = []
        for f in filas:
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            signs, weights = ag.as_signed(up, down)
            fuera.append(
                {
                    "celda": f["celda"],
                    "seed": f["seed"],
                    "up": up,
                    "down": down,
                    "signs": signs,
                    "weights": weights,
                    # cada replica con el control de SU celula (RISK 13)
                    "lfc": (
                        cg.decode_lfc(f["prefijo"], controles[f["celda"]], decoder).lfc if decoder is not None else None
                    ),
                }
            )
        return fuera

    primaria_in = {t: parsear(equilibrar(filas, a.por_celula)) for t, filas in crudas.items()}
    sens_in = {t: parsear(filas) for t, filas in crudas.items()}
    primaria, sensibilidad = analizar(primaria_in), analizar(sens_in)

    if min(primaria["n_pares_intra"], primaria["n_pares_inter"]) < MIN_PARES:
        print(f"FALLO: menos de {MIN_PARES} parejas en algun grupo; la prueba no tiene sentido.")
        return EXIT_POCAS

    imprimir(f"PRIMARIA equilibrada ({a.por_celula} replicas por celula)", primaria)
    imprimir("SENSIBILIDAD (todas las replicas)", sensibilidad)

    sig_p = [m for m in METRICAS if (primaria["contraste"][m]["q_bh"] or 1.0) <= ALFA]
    sig_s = [m for m in METRICAS if (sensibilidad["contraste"][m]["q_bh"] or 1.0) <= ALFA]
    print(f"\nmetricas con q <= {ALFA}: primaria {sig_p or 'ninguna'}; sensibilidad {sig_s or 'ninguna'}")
    if sig_p != sig_s:
        print("DISCREPANCIA entre primaria y sensibilidad: manda la primaria y esto se reporta (RISK 13.5).")
    if not sig_p:
        print("Lectura: no hay evidencia de que la celula control cambie la salida. NO es prueba de equivalencia.")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "prerregistro": "RISK secciones 11 y 13.5",
                "run_dir": str(a.run_dir),
                "precision": homog["precision"],
                "celdas": celdas,
                "reparto_por_diana": reparto,
                "por_celula": a.por_celula,
                "con_decoder": decoder is not None,
                "primaria": primaria,
                "sensibilidad": sensibilidad,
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
