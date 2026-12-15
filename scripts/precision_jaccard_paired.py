"""`jaccard_topk` entre bf16 y NF4 sobre lotes YA generados (DESCRIPTIVO, sin GPU).

Por que existe. Nuestra auditoria de precision reporta `sign_agreement` y
`lfc_spearman`, que son exactamente el tipo de metrica que Lee (2026,
doi:10.64898/2026.12.05.771555) acusa de ocultar el problema: en su medicion la
correlacion de rango se mantiene por encima de 0,94 mientras el Jaccard de la
lista nombrada cae a ~0,52 en K562. Mientras no midamos el Jaccard entre
precisiones en el contrato vigente, no podemos decir que respondemos a ese
trabajo; solo que lo confirmamos en el eje de la celula control (RISK §14).

Lo unico que hay hoy es la calibracion del 2026-12-12, sobre un contrato
superado y con las colas degeneradas dentro, asi que no sirve de linea base.

Que mide, y la unica comparacion que tiene sentido. El Jaccard entre dos
replicas de la MISMA precision ya es bajo por el muestreo a T=0,7 (RISK §14:
0,336 intra celula). Un Jaccard entre precisiones solo se interpreta **contra
ese fondo**, asi que el script da los tres grupos de parejas y los contrasta:

- `intra_bf16`: parejas de replicas bf16 entre si.
- `intra_nf4`: parejas de replicas NF4 entre si.
- `inter`: cada replica bf16 contra cada replica NF4.

Criterio de lectura, escrito ANTES de calcular nada:

- Si la mediana de `inter` NO baja respecto al minimo de las dos `intra`, la
  precision no degrada la lista mas de lo que ya la mueve el muestreo. Eso NO es
  equivalencia: un Mann-Whitney no significativo no la prueba, y asi se imprime.
- Si `inter` baja con `q (BH) <= 0.05` sobre la familia de las metricas
  reportadas, queda medido que cambiar de precision cambia los genes nombrados,
  que es el resultado de Lee reproducido de forma independiente.
- Por defecto (`--pair-by cell`) las parejas `inter` se emparejan por
  `(target, cell_idx)`: todas las combinaciones `(bf16, NF4)` sobre la misma
  celula control, en igualdad de condiciones con `intra_bf16` e `intra_nf4`
  (necesario cuando `bf16` corre con `batch=2` y `NF4` con `batch=1`, que
  desplaza las semillas por celula). `--pair-by seed_cell` conserva el
  emparejamiento estricto por `(seed, cell_idx)` cuando las semillas coinciden.

Esto NO mezcla precisiones en un informe de resultados: es un informe de
calibracion, que es el unico sitio donde la regla del proyecto permite ponerlas
en la misma tabla (RISK §5.1). Los lotes siguen en sus directorios separados.

Uso:

    uv run python scripts/precision_jaccard_paired.py \
        --bf16-dir .../holdout_hepg2_cellidx --nf4-dir .../holdout_hepg2_cellidx_nf4 \
        --dataset hepg2 --controls-json shared_data/hepg2_controls_sample.json \
        --out .../precision_jaccard_hepg2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts.cell_consistency import bh_fdr, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

ALFA = 0.05
MIN_PAREJAS = 10
GRUPOS = ("intra_bf16", "intra_nf4", "inter")


def jaccard(a: Sequence[str], b: Sequence[str]) -> float | None:
    """Jaccard de dos listas de genes nombrados. `None` si las dos estan vacias."""
    sa, sb = set(a), set(b)
    union = sa | sb
    if not union:
        return None
    return len(sa & sb) / len(union)


def _med_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "q25": float(q25), "q75": float(q75)}


PAIR_MODES = ("cell", "seed_cell")


def parejas_por_grupo(
    bf16: dict[str, list[dict]],
    nf4: dict[str, list[dict]],
    *,
    pair_by: str = "cell",
) -> dict[str, list[float]]:
    """Jaccard de cada pareja, repartido en los tres grupos.

    - `pair_by="cell"` (defecto): empareja `inter` por `(target, celda)` — todos
      los pares `(bf16, nf4)` sobre la misma celula control y la misma diana,
      en igualdad de condiciones con `intra_bf16` e `intra_nf4` incluso cuando
      `batch=2` vs `batch=1` cambia las semillas asignadas por celula.
    - `pair_by="seed_cell"`: empareja `inter` estrictamente por `(seed, celda)`.
    """
    if pair_by not in PAIR_MODES:
        raise ValueError(f"pair_by debe ser uno de {PAIR_MODES}, recibido {pair_by!r}")
    fuera: dict[str, list[float]] = {g: [] for g in GRUPOS}
    sin_pareja = 0
    for target in sorted(set(bf16) & set(nf4)):
        a, b = bf16[target], nf4[target]
        for filas, grupo in ((a, "intra_bf16"), (b, "intra_nf4")):
            for i in range(len(filas)):
                for j in range(i + 1, len(filas)):
                    if filas[i]["celda"] != filas[j]["celda"]:
                        continue  # el cambio de celula ya se midio en RISK §14
                    val = jaccard(filas[i]["genes"], filas[j]["genes"])
                    if val is not None:
                        fuera[grupo].append(val)
        if pair_by == "seed_cell":
            indice = {(f["seed"], f["celda"]): f for f in b}
            for fa in a:
                fb = indice.get((fa["seed"], fa["celda"]))
                if fb is None:
                    sin_pareja += 1
                    continue
                val = jaccard(fa["genes"], fb["genes"])
                if val is not None:
                    fuera["inter"].append(val)
        else:
            por_celda_b: dict[int, list[dict]] = {}
            for fb in b:
                por_celda_b.setdefault(fb["celda"], []).append(fb)
            for fa in a:
                contrapartes = por_celda_b.get(fa["celda"])
                if not contrapartes:
                    sin_pareja += 1
                    continue
                for fb in contrapartes:
                    val = jaccard(fa["genes"], fb["genes"])
                    if val is not None:
                        fuera["inter"].append(val)
    fuera["_sin_pareja"] = [float(sin_pareja)]  # type: ignore[index]
    return fuera


def contrastar(grupos: dict[str, list[float]]) -> dict[str, Any]:
    """Mann-Whitney de `inter` contra cada `intra`, con FDR sobre las dos."""
    pruebas = [("inter_vs_intra_bf16", "intra_bf16"), ("inter_vs_intra_nf4", "intra_nf4")]
    crudos: list[float | None] = []
    detalle: dict[str, Any] = {}
    for nombre, clave in pruebas:
        mw = rec.mann_whitney_u(grupos["inter"], grupos[clave])
        detalle[nombre] = {"p": mw.get("p")}
        crudos.append(mw.get("p"))
    for (nombre, _), q in zip(pruebas, bh_fdr(crudos), strict=True):
        detalle[nombre]["q_bh"] = q
    return detalle


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="jaccard_topk pareado bf16 vs NF4 (descriptivo, sin GPU).")
    p.add_argument("--bf16-dir", type=Path, required=True)
    p.add_argument("--nf4-dir", type=Path, required=True)
    p.add_argument("--dataset", default="k562")
    p.add_argument("--controls-json", type=Path, default=None)
    p.add_argument("--model-id", default="google/cellgemma-e4b")
    p.add_argument("--tope", type=int, default=TOPE)
    p.add_argument(
        "--pair-by",
        choices=PAIR_MODES,
        default="cell",
        help="Emparejamiento de `inter`: `cell` por (target, cell_idx) [defecto] o `seed_cell` por (seed, cell_idx).",
    )
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from scripts import truncation_sweep as ts

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8-sig"))

    homog = {
        "bf16": rd.assert_homogeneous(sorted(args.bf16_dir.glob("*.json")), _load),
        "nf4": rd.assert_homogeneous(sorted(args.nf4_dir.glob("*.json")), _load),
    }
    for esperada, blk in (("bf16", homog["bf16"]), ("nf4", homog["nf4"])):
        if blk.get("precision") not in (None, esperada):
            print(f"FALLO: --{esperada}-dir lleva precision {blk.get('precision')!r}. No se mezclan lotes.")
            return 2

    controls = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", args.model_id)
    )
    genes = tuple(g.upper() for g in controls[args.dataset]["genes"])
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    def nombrados(crudas: dict[str, list[dict]]) -> dict[str, list[dict]]:
        fuera: dict[str, list[dict]] = {}
        for target, filas in crudas.items():
            acc = []
            for f in filas:
                up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
                up_d, down_d, _ = cg.dedupe_keep_first(up, down)
                up_t, down_t = ts.truncar(up_d, down_d, args.tope)
                orden = list(up_t) + list(down_t)
                acc.append({"seed": f["seed"], "celda": f["celda"], "genes": orden})
            fuera[target] = acc
        return fuera

    bf16 = nombrados(replicas_por_diana(args.bf16_dir))
    nf4 = nombrados(replicas_por_diana(args.nf4_dir))
    comunes = sorted(set(bf16) & set(nf4))
    if not comunes:
        print("FALLO: los dos lotes no comparten ninguna diana.")
        return 2

    grupos = parejas_por_grupo(bf16, nf4, pair_by=args.pair_by)
    sin_pareja = int(grupos.pop("_sin_pareja", [0.0])[0])  # type: ignore[arg-type]
    resumen = {g: _med_iqr(grupos[g]) for g in GRUPOS}
    detalle = contrastar(grupos)

    print("DESCRIPTIVO, no prerregistrado. Informe de CALIBRACION: los lotes siguen separados (RISK §5.1).")
    print(
        f"dataset={args.dataset} pair_by={args.pair_by} dianas comunes={len(comunes)} "
        f"tope={args.tope} replicas sin pareja={sin_pareja}"
    )
    for g in GRUPOS:
        med = resumen[g]["median"]
        print(f"  {g:12s} n={resumen[g]['n']:5d} mediana={med if med is None else f'{med:.4f}'}")
    for nombre, blk in detalle.items():
        print(f"  {nombre:22s} p={blk['p']} q={blk['q_bh']}")

    if min(resumen[g]["n"] or 0 for g in GRUPOS) < MIN_PAREJAS:
        print(f"AVISO: menos de {MIN_PAREJAS} parejas en algun grupo; no se lee nada de este informe.")
    baja = [n for n, b in detalle.items() if b["q_bh"] is not None and float(b["q_bh"]) <= ALFA]
    if baja:
        print(f"LECTURA: inter difiere de intra en {baja} -> cambiar de precision cambia los genes nombrados.")
        print("         Es el resultado de Lee (2026) reproducido de forma independiente.")
    else:
        print("LECTURA: inter no se separa de intra. NO es prueba de equivalencia; falta TOST o IC bootstrap.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "descriptivo_no_prerregistrado": True,
                "informe": "calibracion de precision",
                "bf16_dir": str(args.bf16_dir),
                "nf4_dir": str(args.nf4_dir),
                "dataset": args.dataset,
                "pair_by": args.pair_by,
                "tope": args.tope,
                "convencion": CONVENCION,
                "n_dianas_comunes": len(comunes),
                "replicas_sin_pareja": sin_pareja,
                "resumen": resumen,
                "contraste": detalle,
                "aviso": "Un Mann-Whitney no significativo no prueba equivalencia de precisiones.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\ninforme -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover - entrada de script
    raise SystemExit(main())
