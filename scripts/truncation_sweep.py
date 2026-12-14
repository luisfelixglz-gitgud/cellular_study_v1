"""Barrido de truncado y convencion de rango (RISK seccion 6). CERO GPU.

Responde al eje 2 del plan de alcance: la magnitud, que no bate al prior en RISK
4y, esta descartada o la rompimos nosotros? Dos sospechas, las dos sobre rasgos
ENTRENADOS del decoder [paper M.1.3]:

1. `N_up` y `N_down` fuera del rango de entrenamiento. Las secuencias objetivo de
   Nadig & Replogle solo admiten DEGs con Wilcoxon Score >= 3.7 [paper Tabla M.4],
   o sea listas cortas, y las nuestras tienen mediana 750 genes. Como el decoder
   normaliza sus entradas con un `BatchNorm1d` de pesos entrenados, unos recuentos
   fuera de rango desplazan TODOS los deltas a la vez.
2. El rango `r_g`. El informe lo define en {1, 2, ...} y nuestro codigo empieza en
   0 y reinicia la numeracion por lista. Es una CORRECCION del contrato, no una
   busqueda: se aplica porque el informe lo dice y su efecto se reporta sea cual
   sea (ver `biolab/rank_convention`).

El protocolo esta fijado en RISK 6.2 ANTES de ver numeros, y este script lo
ejecuta sin margen de maniobra:

- Las dianas se parten por `sha256(nombre)` y el bit de paridad. Par = EXPLORACION,
  impar = CONFIRMACION. Ni alfabetico ni orden de seleccion, que correlacionan con
  la fuerza del efecto.
- En exploracion se calculan las 15 combinaciones SIN prueba estadistica.
- Se elige UNA, la de mayor mediana del margen.
- En confirmacion se calcula solo esa y se aplica Wilcoxon bilateral. Es la UNICA
  prueba inferencial del ejercicio.

Uso (CPU; necesita el decoder y la verdad, nada de GPU):
    uv run python scripts/truncation_sweep.py \
        --run-dir /content/drive/MyDrive/cellgemma/holdout_k562_efecto25 \
        --truth-bulk /content/truth_gwps/K562_gwps_raw_bulk_01.h5ad \
        --out informes/truncation_sweep.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import degeneration as dg  # noqa: E402
from biolab import rank_convention as rc  # noqa: E402
from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_TRUTH, EXIT_MIXED, EXIT_SPLIT = 2, 4, 5, 7, 8

# Fijados en RISK 6.2 antes de ver ningun numero. Mover estos valores despues de
# ver resultados es elegir el resultado.
TOPES: tuple[int | None, ...] = (50, 100, 200, 400, None)
MIN_POR_MITAD = 5


def mitad(target: str) -> str:
    """Particion determinista por `sha256`, fijada en RISK 6.2.

    No se usa el orden alfabetico (podria correlacionar con cualquier cosa) ni el
    orden de seleccion (correlaciona con la fuerza del efecto, porque las dianas
    se eligieron por norma del delta)."""
    h = hashlib.sha256(target.encode("utf-8")).digest()
    return "exploracion" if h[-1] % 2 == 0 else "confirmacion"


def truncar(up: list[str], down: list[str], tope: int | None) -> tuple[list[str], list[str]]:
    """Deja los primeros `tope` genes de la secuencia up + down, conservando el
    orden, porque la posicion ES el rango. `None` no trunca."""
    if tope is None:
        return list(up), list(down)
    return list(up[:tope]), list(down[: max(0, tope - len(up))])


def celda_de(replica: Mapping[str, object], defecto: int = 0) -> int:
    """Celula de control con la que se genero una replica.

    Los lotes anteriores al PR 80 no escriben `cell_idx` por replica: ahi vale el
    unico valor del contrato, que llega como `defecto`."""
    v = replica.get("cell_idx")
    return defecto if v is None else int(v)  # type: ignore[arg-type]


def celdas_del_lote(datas: Iterable[Mapping[str, object]], defecto: int = 0) -> tuple[int, ...]:
    """Celulas distintas que aparecen en las replicas APROVECHABLES del lote."""
    vistas: set[int] = set()
    for data in datas:
        for r in data.get("replicates", []) or []:  # type: ignore[union-attr]
            if (r.get("stats") or {}).get("usable"):
                vistas.add(celda_de(r, defecto))
    return tuple(sorted(vistas)) or (defecto,)


def cargar_controles(dataset: str, celdas: Iterable[int], controls, mean_deltas, cargador=None) -> dict:
    """Un control por celula, exigiendo que todas compartan la lista de genes.

    Si dos celulas trajeran listas distintas, `gene_to_idx` dejaria de ser unico y
    los indices del decoder apuntarian a genes distintos segun la replica."""
    if cargador is None:  # pragma: no cover - se inyecta en los tests
        from biolab import cellgemma as cg

        cargador = cg.load_control_cell
    ctrls = {int(c): cargador(dataset, int(c), controls, mean_deltas) for c in celdas}
    if len({tuple(k.genes) for k in ctrls.values()}) > 1:
        raise ValueError("las celulas de control no comparten la misma lista de genes")
    return ctrls


def shifts_por_celula(controles: Mapping[int, object], mean_deltas) -> dict[int, np.ndarray]:
    """Mean-shift de cada celula. El prior es el mismo, pero `x_ctrl` no, asi que
    el competidor determinista cambia con la celula igual que el modelo."""
    out: dict[int, np.ndarray] = {}
    for c, ctrl in controles.items():
        md = np.array([float(mean_deltas[g]) for g in ctrl.genes], dtype=float)  # type: ignore[attr-defined]
        out[c] = rec.mean_shift_delta(md, ctrl.ctrl_expr)  # type: ignore[attr-defined]
    return out


def listas_de(data: Mapping[str, object], gene_to_idx: Mapping[str, int], defecto: int = 0) -> list[tuple]:
    """`(celula, up, down)` de cada replica aprovechable, en orden de fichero."""
    from biolab import cellgemma as cg

    salida: list[tuple] = []
    for r in data.get("replicates", []) or []:  # type: ignore[union-attr]
        if not (r.get("stats") or {}).get("usable"):
            continue
        prefijo = dg.prefix_text(str(r.get("text", "")))
        if not prefijo:
            continue
        up, down = cg.parse_output_sentence(prefijo, gene_to_idx)
        salida.append((celda_de(r, defecto), up, down))
    return salida


def shift_medio(listas: Iterable[tuple], shifts: Mapping[int, np.ndarray]) -> np.ndarray:
    """Mean-shift promediado sobre las MISMAS replicas que el modelo.

    Con una sola celula devuelve exactamente su vector, asi que los numeros de los
    lotes de una celula (RISK 9 y 10) no se mueven."""
    filas = [shifts[c] for c, _, _ in listas]
    return np.mean(np.vstack(filas), axis=0)


def delta_con(up, down, control, decoder, convencion: str) -> np.ndarray:
    """Delta predicho con una convencion de rango dada, sin pasar por
    `decode_lfc`, que fija la convencion actual."""
    import torch

    from biolab import cellgemma as cg

    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    up, down, _ = cg.dedupe_keep_first(up, down)
    r_up, r_down = rc.ranks(up, down, convencion)
    features, indices = [], []
    for is_up, genes, rangos in ((1.0, up, r_up), (0.0, down, r_down)):
        for gene, r in zip(genes, rangos, strict=True):
            features.append([is_up, r, float(len(up)), float(len(down)), *cg.MEAN_GLOBAL_TASK_ONE_HOT])
            indices.append(gene_to_idx[gene])
    residual = np.zeros_like(control.baseline)
    if features:
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(features, dtype=torch.float32),
                torch.tensor([control.baseline[i] for i in indices], dtype=torch.float32),
            )
        residual[indices] = deltas.cpu().numpy().flatten()
    return (control.baseline + residual) - control.ctrl_expr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--truth-bulk", type=Path, required=True)
    ap.add_argument("--core-control", action="store_true")
    ap.add_argument("--dataset", default="k562")
    ap.add_argument("--model-id", default="google/cellgemma-e4b")
    ap.add_argument("--cell-idx", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "truncation_sweep.json")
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
    datas = [json.loads(p.read_text(encoding="utf-8")) for p in runs]
    celdas = celdas_del_lote(datas, a.cell_idx)
    try:
        controls = cg.load_hub_json("controls_sample.json", a.model_id)
        decoder, mean_deltas = cg.load_decoder(a.dataset, a.model_id)
        controles = cargar_controles(a.dataset, celdas, controls, mean_deltas)
    except Exception as exc:
        print(f"FALLO cargando el decoder/control: {type(exc).__name__}: {exc}")
        return EXIT_LOAD

    shifts = shifts_por_celula(controles, mean_deltas)
    control = controles[celdas[0]]
    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    print(f"celulas de control en el lote: {list(celdas)}")

    # margenes[(tope, convencion)][diana] = margen pareado
    margenes: dict[tuple, dict[str, float]] = {}
    particion: dict[str, str] = {}
    for path, data in zip(runs, datas, strict=True):
        target = str(data.get("target", path.stem)).upper()
        if target not in bulk.delta:
            continue
        particion[target] = mitad(target)
        verdad_map = bulk.as_mapping(target)
        comunes = [g for g in control.genes if g in verdad_map]
        idx = np.array([gene_to_idx[g] for g in comunes])
        y = np.array([verdad_map[g]["delta"] for g in comunes], dtype=float)

        listas = listas_de(data, gene_to_idx, a.cell_idx)
        if not listas:
            continue
        s_ms = rec.pearson(shift_medio(listas, shifts)[idx], y).value
        for tope in TOPES:
            for conv in rc.CONVENCIONES:
                deltas = [delta_con(*truncar(up, down, tope), controles[c], decoder, conv) for c, up, down in listas]
                d = np.mean(np.vstack(deltas), axis=0)
                s_mod = rec.pearson(d[idx], y).value
                if s_mod is None or s_ms is None:
                    continue
                margenes.setdefault((tope, conv), {})[target] = float(s_mod - s_ms)
        print(f"  {target}: hecho ({particion[target]})")

    expl = [t for t, m in particion.items() if m == "exploracion"]
    conf = [t for t, m in particion.items() if m == "confirmacion"]
    print(f"\nparticion sha256: {len(expl)} en exploracion, {len(conf)} en confirmacion")
    if min(len(expl), len(conf)) < MIN_POR_MITAD:
        print(f"FALLO: alguna mitad tiene menos de {MIN_POR_MITAD} dianas; el protocolo de RISK 6.2 no aplica")
        return EXIT_SPLIT

    print("\n--- EXPLORACION (busqueda declarada, SIN prueba estadistica) ---")
    print(f"{'tope':>6}{'convencion':>18}{'mediana margen':>17}{'gana':>7}")
    tabla = {}
    for (tope, conv), por_diana in sorted(margenes.items(), key=lambda kv: (kv[0][0] or 10**9, kv[0][1])):
        vals = [v for t, v in por_diana.items() if t in expl]
        if not vals:
            continue
        med = st.median(vals)
        tabla[f"{tope}|{conv}"] = {"mediana": med, "gana": sum(1 for v in vals if v > 0), "n": len(vals)}
        print(f"{str(tope):>6}{conv:>18}{med:>+17.4f}{f'{sum(1 for v in vals if v > 0)}/{len(vals)}':>7}")

    mejor = max(tabla, key=lambda k: tabla[k]["mediana"])
    tope_s, conv = mejor.split("|")
    tope = None if tope_s == "None" else int(tope_s)
    print(f"\nelegida en exploracion: tope {tope_s}, convencion {conv} (mediana {tabla[mejor]['mediana']:+.4f})")

    vals_conf = [v for t, v in margenes[(tope, conv)].items() if t in conf]
    w = rec.wilcoxon_signed_rank(vals_conf)
    gana = sum(1 for v in vals_conf if v > 0)
    pierde = sum(1 for v in vals_conf if v < 0)
    signos = rec.sign_test_p(gana, pierde)
    print("\n--- CONFIRMACION (la UNICA prueba inferencial) ---")
    print(f"n = {len(vals_conf)}, mediana {st.median(vals_conf):+.4f}, gana {gana} pierde {pierde}")
    print(f"Wilcoxon bilateral p = {w['p']} ({w['metodo']}); signos exacta p = {signos}")
    print(f"\nVEREDICTO: {'REPLICA' if (w['p'] or 1) < 0.05 and st.median(vals_conf) > 0 else 'NO REPLICA'}")
    print("  Recordatorio de RISK 6.2: con ~12 dianas el poder es bajo. No replicar no demuestra nada;")
    print("  replicar justifica regenerar con listas cortas y medir en condiciones.")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "prerregistro": "RISK seccion 6",
                "run_dir": str(a.run_dir),
                "precision": homog["precision"],
                "celdas": list(celdas),
                "particion": particion,
                "exploracion": tabla,
                "elegida": {"tope": tope, "convencion": conv},
                "confirmacion": {
                    "n": len(vals_conf),
                    "mediana": st.median(vals_conf) if vals_conf else None,
                    "gana": gana,
                    "pierde": pierde,
                    "wilcoxon": w,
                    "signos_p": signos,
                },
                "margenes_por_diana": {f"{k[0]}|{k[1]}": v for k, v in margenes.items()},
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
