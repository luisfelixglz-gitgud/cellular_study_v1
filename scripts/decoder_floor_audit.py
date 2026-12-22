"""Suelo de expresion cero del decoder: cuanto recorta y si explica el fallo de RPE1.

PRERREGISTRADO (RISK §31). Los cinco criterios si/no y sus zonas indeterminadas
se fijaron por escrito ANTES de calcular nada. Este script no los elige: los
aplica y devuelve el veredicto que salga.

El mecanismo no es una hipotesis sobre codigo ajeno, esta en el nuestro. En
`biolab/cellgemma.py` la linea base es

    baseline = np.maximum(0.0, ctrl_expr + mean_delta_global)

y la prediccion final es `(baseline + residual) - ctrl_expr`. De ahi se sigue,
sin suponer nada, que donde `ctrl_expr + mean_delta_global < 0` el `max(0, .)`
recorta y el prior global pierde su parte negativa justo en los genes de
expresion de control baja. Como la prediccion no puede bajar mas que el
silenciamiento total pero por arriba no tiene tope, el recorte es asimetrico.
RPE1 es una linea sana no tumoral, con otra distribucion basal, asi que deberia
recortar mas que K562, HepG2 o A549. Eso es lo que se mide aqui.

Dos niveles, y el primero no necesita ningun lote generado:

**Nivel A (propiedad del dataset).** Solo `controls_sample.json` y
`decoders/<dataset>/mean_delta_global.json`. Da `frac_clip` (fraccion de genes
recortados) y `frac_neg_prior_clipped` (de las entradas que el prior quiere
bajar, cuantas acaban en recorte duro), global y restringido a una lista de
genes de consenso. **No tiene precision**: `ctrl_expr` y `mean_delta_global` son
entradas, no salidas de generacion, asi que son identicos en bf16 y en NF4. Se
declara en el informe en vez de inventar un reparto por precision que no existe.

**Nivel B (asimetria del error).** Sobre lotes YA generados, sin generar nada.
Separa el error direccional entre los genes que la verdad pone al alza y los que
pone a la baja, y correlaciona el margen por diana con la fraccion de genes
recortados dentro del consenso de esa diana. Una precision por corrida, en su
propio `--out` (RISK §5.1): el script se niega a escribir dos precisiones en el
mismo informe.

Ni un nivel ni el otro usan la GPU, ni logits, ni estados ocultos. Nivel A son
dos JSON; nivel B reutiliza los prefijos ya guardados y el decoder, que es un MLP
de CPU.

Este script MIDE. No corrige el suelo, no toca `delta_con` ni `DATASET_VERSION` y
no regenera ningun lote. Si el veredicto sale `SUELO_EXPLICA_RPE1`, lo que se
haga despues es otra decision y otro PR, porque cambiar la linea base cambia
todas las cifras publicadas.

Uso:

    # Nivel A, offline, con los JSON que ya estan en el repo o en HF_HOME
    uv run python scripts/decoder_floor_audit.py level-a \\
        --dataset rpe1 --controls-json shared_data/rpe1_controls_sample.json \\
        --mean-delta-json <ruta>/decoders/rpe1/mean_delta_global.json \\
        --out data/reports/decoder_floor_level_a_rpe1.json

    # Nivel B, una precision por corrida
    uv run python scripts/decoder_floor_audit.py level-b \\
        --dataset rpe1 --run-dir <ruta>/holdout_rpe1_cellidx_nf4 \\
        --truth-bulk <ruta>/replogle22_rpe1_preprocessed.h5ad \\
        --out data/reports/decoder_floor_level_b_nf4_rpe1.json

    # Veredicto conjunto, con los informes de los dos niveles de los 4 datasets
    uv run python scripts/decoder_floor_audit.py verdict \\
        --level-a data/reports/decoder_floor_level_a_*.json \\
        --level-b data/reports/decoder_floor_level_b_nf4_*.json \\
        --out data/reports/decoder_floor_verdict_nf4.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

EXIT_OK = 0
EXIT_FAIL = 2
EXIT_ENV = 3

# TOPE y CONVENCION se IMPORTAN de scripts/confirm_truncation.py: son las
# mismas del resto del arnes de consenso y no se redefinen aqui, para que un
# cambio alli no deje este script midiendo otra cosa en silencio.

# Umbrales PRERREGISTRADOS. Entre los dos, el criterio es INDETERMINADO y se
# reporta como tal: no se redondea hacia el resultado que conviene.
C1_SI = 1.5  # frac_clip(rpe1) >= 1.5x el maximo de los otros datasets
C1_NO = 1.1  # frac_clip(rpe1) <= 1.1x ese maximo
C2_SI = 0.65  # frac_neg_prior_clipped >= 0.65 en algun dataset
C3_ALPHA = 0.05  # Wilcoxon de la asimetria, tras BH dentro de cada precision
C4_SI = -0.30  # rho_clip <= -0.30 con p < 0.05 en RPE1
C4_NO = 0.15  # |rho_clip| <= 0.15, o p >= 0.05


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clip_stats(
    ctrl_expr: np.ndarray,
    mean_delta: np.ndarray,
    subset: np.ndarray | None = None,
) -> dict[str, Any]:
    """Estadisticos del recorte `max(0, ctrl_expr + mean_delta)`.

    `subset` es una mascara booleana opcional (p. ej. los genes de consenso de
    una diana). Sin ella se mide sobre todos los genes del dataset.
    """
    ctrl = np.asarray(ctrl_expr, dtype=float)
    md = np.asarray(mean_delta, dtype=float)
    if ctrl.shape != md.shape:
        raise ValueError(f"ctrl_expr {ctrl.shape} y mean_delta {md.shape} no casan")
    mask = np.ones(ctrl.size, dtype=bool) if subset is None else np.asarray(subset, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return {"n_genes": 0, "frac_clip": None, "n_neg_prior": 0, "frac_neg_prior_clipped": None}
    clipped = (ctrl + md) < 0.0
    neg_prior = md < 0.0
    n_neg = int((neg_prior & mask).sum())
    return {
        "n_genes": n,
        "frac_clip": float((clipped & mask).sum() / n),
        "n_neg_prior": n_neg,
        # Denominador honesto: de las entradas que el prior quiere BAJAR,
        # cuantas acaban en recorte duro. Es la cifra comparable con el
        # "65-91 %" de la afirmacion externa que motivo el prerregistro.
        "frac_neg_prior_clipped": (None if n_neg == 0 else float((clipped & neg_prior & mask).sum() / n_neg)),
    }


def ctrl_expr_quantiles(ctrl_expr: np.ndarray) -> dict[str, float]:
    """Precondicion del mecanismo, independiente del prior.

    Un gen solo puede recortar si `mean_delta_global < -ctrl_expr`, asi que
    cuanta mas masa haya cerca de cero en `ctrl_expr`, mas margen de recorte.
    Se reporta aparte porque NO es el criterio 1: es la mitad del mecanismo que
    no depende del prior.
    """
    v = np.asarray(ctrl_expr, dtype=float)
    qs = np.percentile(v, [1, 5, 10, 25, 50, 75, 90])
    return {
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p10": float(qs[2]),
        "p25": float(qs[3]),
        "median": float(qs[4]),
        "p75": float(qs[5]),
        "p90": float(qs[6]),
        "frac_le_0_1": float(np.mean(v <= 0.1)),
        "frac_le_0_5": float(np.mean(v <= 0.5)),
    }


def split_accuracy(
    pred: np.ndarray,
    truth: np.ndarray,
) -> tuple[float | None, float | None, int, int]:
    """Exactitud de signo separada entre genes al alza y a la baja en la VERDAD.

    Devuelve `(acc_up, acc_down, n_up, n_down)`. Los ceros exactos se descartan,
    igual que en `sign_accuracy`, y un lado sin genes devuelve None en vez de 0.
    """
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    valid = (p != 0.0) & (t != 0.0) & np.isfinite(p) & np.isfinite(t)
    up = valid & (t > 0.0)
    down = valid & (t < 0.0)
    acc_up = float(np.mean(np.sign(p[up]) == np.sign(t[up]))) if int(up.sum()) else None
    acc_down = float(np.mean(np.sign(p[down]) == np.sign(t[down]))) if int(down.sum()) else None
    return acc_up, acc_down, int(up.sum()), int(down.sum())


def asymmetry(acc_up: float | None, acc_down: float | None) -> float | None:
    """`err_down - err_up`, que con err = 1 - acc es `acc_up - acc_down`.

    Positivo = el lado a la baja se predice PEOR, que es lo que predice el
    mecanismo del suelo.
    """
    if acc_up is None or acc_down is None:
        return None
    return float(acc_up - acc_down)


def _med_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "q25": float(q25), "q75": float(q75)}


def verdict_c1(frac_rpe1: float | None, fracs_otros: Mapping[str, float]) -> dict[str, Any]:
    """Criterio 1: RPE1 recorta mas que los demas."""
    otros = [v for v in fracs_otros.values() if v is not None]
    if frac_rpe1 is None or not otros:
        return {"verdict": "SIN_DATOS", "ratio": None}
    peor = max(otros)
    if peor == 0.0:
        return {"verdict": "SIN_DATOS", "ratio": None, "nota": "el maximo de los otros datasets es 0"}
    ratio = float(frac_rpe1 / peor)
    # El umbral prerregistrado es ">=", asi que un empate exacto cuenta como SI.
    # Sin tolerancia no lo hace: 0.15 / 0.10 da 1.4999999999999998 en coma
    # flotante y un valor que ESTA en el umbral caeria en INDETERMINADO.
    if ratio >= C1_SI or math.isclose(ratio, C1_SI, rel_tol=1e-9):
        v = "SI"
    elif ratio <= C1_NO or math.isclose(ratio, C1_NO, rel_tol=1e-9):
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "ratio": ratio, "frac_rpe1": frac_rpe1, "max_otros": float(peor)}


def verdict_c2(fracs_neg_clipped: Mapping[str, float | None]) -> dict[str, Any]:
    """Criterio 2: el recorte alcanza la escala descrita (>= 0.65 en alguno)."""
    vals = {k: v for k, v in fracs_neg_clipped.items() if v is not None}
    if not vals:
        return {"verdict": "SIN_DATOS", "max": None}
    mx = max(vals.values())
    return {
        "verdict": "SI" if mx >= C2_SI else "NO",
        "max": float(mx),
        "dataset_max": max(vals, key=lambda k: vals[k]),
    }


def verdict_c3(q_value: float | None, median_asym: float | None) -> dict[str, Any]:
    """Criterio 3: el error es asimetrico entre alza y baja, y en el signo previsto."""
    if q_value is None or median_asym is None:
        return {"verdict": "SIN_DATOS", "q": q_value, "median": median_asym}
    if median_asym > 0 and q_value < C3_ALPHA:
        v = "SI"
    else:
        v = "NO"
    return {"verdict": v, "q": float(q_value), "median": float(median_asym)}


def verdict_c4(rho: float | None, p: float | None) -> dict[str, Any]:
    """Criterio 4: el recorte explica las derrotas por diana en RPE1."""
    if rho is None or p is None:
        return {"verdict": "SIN_DATOS", "rho": rho, "p": p}
    if rho <= C4_SI and p < 0.05:
        v = "SI"
    elif abs(rho) <= C4_NO or p >= 0.05:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "rho": float(rho), "p": float(p)}


def verdict_c5(signos: Mapping[str, float | None]) -> dict[str, Any]:
    """Criterio 5: replica el signo en 3 de 4 dominios."""
    vals = [v for v in signos.values() if v is not None]
    if len(vals) < 2:
        return {"verdict": "SIN_DATOS", "n_datasets": len(vals)}
    pos = sum(1 for v in vals if v > 0)
    neg = sum(1 for v in vals if v < 0)
    return {
        "verdict": "SI" if max(pos, neg) >= 3 else "NO",
        "n_positivos": pos,
        "n_negativos": neg,
        "n_datasets": len(vals),
    }


def overall_verdict(c1: str, c3: str, c4: str) -> str:
    """Veredicto conjunto, tal como quedo prerregistrado."""
    if c1 == "SI" and c4 == "SI":
        return "SUELO_EXPLICA_RPE1"
    if c1 == "NO" and c4 == "NO":
        return "SUELO_DESCARTADO"
    if c3 == "SI":
        return "SUELO_CONTRIBUYE"
    return "INDETERMINADO"


# --------------------------------------------------------------------------
# Nivel A
# --------------------------------------------------------------------------


def run_level_a(args: argparse.Namespace) -> int:
    controls_json = _load_json(args.controls_json)
    mean_deltas = _load_json(args.mean_delta_json)
    ds = args.dataset.lower()
    if ds not in controls_json:
        print(f"FALLO: controls_sample.json no trae {ds!r}; disponibles: {sorted(controls_json)}")
        return EXIT_FAIL
    bloque = controls_json[ds]
    genes = [g.upper() for g in bloque["genes"]]
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    faltan = [g for g in genes if g not in md_upper]
    if faltan:
        print(f"FALLO: {len(faltan)} genes del control sin entrada en mean_delta_global (p. ej. {faltan[:3]})")
        return EXIT_FAIL
    md = np.array([md_upper[g] for g in genes], dtype=float)

    subset = None
    consensus_genes: list[str] = []
    if args.consensus_genes is not None:
        consensus_genes = [g.upper() for g in _load_json(args.consensus_genes)]
        idx = {g: i for i, g in enumerate(genes)}
        subset = np.zeros(len(genes), dtype=bool)
        for g in consensus_genes:
            if g in idx:
                subset[idx[g]] = True

    por_celula = []
    for i, celda in enumerate(bloque["cells"]):
        ctrl = np.array(celda["expression"], dtype=float)
        fila: dict[str, Any] = {
            "cell_idx": i,
            "global": clip_stats(ctrl, md),
            "ctrl_expr_quantiles": ctrl_expr_quantiles(ctrl),
        }
        if subset is not None:
            fila["consenso"] = clip_stats(ctrl, md, subset)
        por_celula.append(fila)

    report = {
        "preregistration": "RISK §31",
        "level": "A",
        "dataset": ds,
        # Declarado a proposito: el nivel A NO tiene precision. ctrl_expr y
        # mean_delta_global son ENTRADAS, identicas en bf16 y en NF4.
        "precision": None,
        "precision_nota": "nivel A sin precision: ctrl_expr y mean_delta_global son entradas, no generacion",
        "n_genes": len(genes),
        "n_cells": len(por_celula),
        "n_consensus_genes": len(consensus_genes) if subset is not None else None,
        "por_celula": por_celula,
        "frac_clip_mediana_celulas": float(np.median([f["global"]["frac_clip"] for f in por_celula])),
        "fuentes": {
            "controls_json": str(args.controls_json),
            "mean_delta_json": str(args.mean_delta_json),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[level-a] {ds}: frac_clip mediana = {report['frac_clip_mediana_celulas']:.4f} "
        f"sobre {len(genes)} genes y {len(por_celula)} celulas -> {args.out}"
    )
    return EXIT_OK


# --------------------------------------------------------------------------
# Nivel B
# --------------------------------------------------------------------------


def run_level_b(args: argparse.Namespace) -> int:
    from biolab import cellgemma as cg
    from biolab import recovery as rec
    from biolab import run_dir as rd
    from biolab.config import load_settings
    from biolab.truth_bulk import read_truth
    from scripts import truncation_sweep as ts
    from scripts.cell_consistency import equilibrar, replicas_por_diana

    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load_json)["precision"]
    if args.precision is not None and args.precision != prec:
        print(f"FALLO: --precision {args.precision} pero el lote es {prec}. RISK §5.1: no se mezclan.")
        return EXIT_FAIL
    if args.out.exists():
        previo = _load_json(args.out)
        if previo.get("precision") not in (None, prec):
            print(f"FALLO: {args.out} ya tiene precision {previo.get('precision')!r}, distinta de {prec!r}.")
            return EXIT_FAIL

    crudas = replicas_por_diana(args.run_dir)
    bulk = read_truth(args.truth_bulk, wanted=set(crudas), pseudobulk=args.pseudobulk)
    st = load_settings()
    controls_json = (
        _load_json(args.controls_json)
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)

    celdas = sorted({f["celda"] for filas in crudas.values() for f in filas})
    if not celdas:
        print(f"FALLO: ninguna replica aprovechable en {args.run_dir}")
        return EXIT_FAIL
    controles = {c: cg.load_control_cell(args.dataset, c, controls_json, mean_deltas) for c in celdas}
    c0 = controles[celdas[0]]
    gene_to_idx = {g: i for i, g in enumerate(c0.genes)}
    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md = np.array([md_upper[g] for g in c0.genes], dtype=float)
    shifts = {c: rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in celdas}
    ms_mean = np.mean(np.vstack([shifts[c] for c in celdas]), axis=0)
    # Mascara de recorte promediada sobre las celulas de control del lote.
    clip_frac_gen = np.mean(np.vstack([(controles[c].ctrl_expr + md) < 0.0 for c in celdas]), axis=0)

    per_target: dict[str, dict[str, Any]] = {}
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        gene_cells: dict[str, set[int]] = defaultdict(set)
        deltas = []
        for f in equilibrar(filas, args.por_celula):
            c = f["celda"]
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            for g in set(up_t) | set(down_t):
                if g in verdad:
                    gene_cells[g].add(c)
            deltas.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))
        if not deltas:
            continue
        d_mod = np.mean(np.vstack(deltas), axis=0)
        cons = sorted(g for g, cs in gene_cells.items() if len(cs) == len(celdas))
        if not cons:
            continue
        idx = np.array([gene_to_idx[g] for g in cons], dtype=int)
        y = np.array([verdad[g]["delta"] for g in cons], dtype=float)
        acc_up, acc_down, n_up, n_down = split_accuracy(d_mod[idx], y)
        ms_up, ms_down, _, _ = split_accuracy(ms_mean[idx], y)
        acc_all, _, _, _ = split_accuracy(d_mod[idx], np.abs(y))  # todos cuentan como "up"
        ms_all, _, _, _ = split_accuracy(ms_mean[idx], np.abs(y))
        per_target[target] = {
            "n_consensus": len(cons),
            "acc_up": acc_up,
            "acc_down": acc_down,
            "n_up": n_up,
            "n_down": n_down,
            "asimetria": asymmetry(acc_up, acc_down),
            "ms_acc_up": ms_up,
            "ms_acc_down": ms_down,
            "ms_asimetria": asymmetry(ms_up, ms_down),
            "frac_clip_consenso": float(np.mean(clip_frac_gen[idx])),
            "margen": (None if acc_all is None or ms_all is None else float(acc_all - ms_all)),
        }

    asyms = [r["asimetria"] for r in per_target.values() if r["asimetria"] is not None]
    w = rec.wilcoxon_signed_rank(asyms)
    pares = [(r["margen"], r["frac_clip_consenso"]) for r in per_target.values() if r["margen"] is not None]
    if len(pares) >= 3:
        sc = rec.spearman(np.array([p[0] for p in pares]), np.array([p[1] for p in pares]))
        rho, rho_n = sc.value, sc.n_genes
    else:
        rho, rho_n = None, len(pares)

    report = {
        "preregistration": "RISK §31",
        "level": "B",
        "dataset": args.dataset.lower(),
        "precision": prec,
        "run_dir": str(args.run_dir),
        "n_targets": len(per_target),
        "asimetria": _med_iqr(asyms),
        "asimetria_wilcoxon": w,
        "ms_asimetria": _med_iqr([r["ms_asimetria"] for r in per_target.values()]),
        "rho_margen_vs_clip": {"rho": rho, "n": rho_n},
        "frac_clip_consenso": _med_iqr([r["frac_clip_consenso"] for r in per_target.values()]),
        "per_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    med = report["asimetria"]["median"]
    print(
        f"[level-b] {args.dataset} {prec}: n={len(per_target)} dianas, "
        f"asimetria mediana={med if med is None else round(med, 4)}, "
        f"p={w.get('p')}, rho={rho} -> {args.out}"
    )
    return EXIT_OK


def run_verdict(args: argparse.Namespace) -> int:
    """Aplica los cinco criterios prerregistrados a los informes de los dos niveles.

    No decide nada: los umbrales son constantes del modulo, fijadas antes de
    calcular. Una precision por corrida, igual que el nivel B.
    """
    a_reports = {}
    for p in args.level_a:
        r = _load_json(p)
        a_reports[r["dataset"]] = r
    b_reports = {}
    precisiones = set()
    for p in args.level_b:
        r = _load_json(p)
        b_reports[r["dataset"]] = r
        precisiones.add(r.get("precision"))
    if len(precisiones) > 1:
        print(f"FALLO: los informes de nivel B mezclan precisiones {sorted(precisiones)}. RISK §5.1.")
        return EXIT_FAIL
    prec = precisiones.pop() if precisiones else None

    fracs = {k: v.get("frac_clip_mediana_celulas") for k, v in a_reports.items()}
    neg = {
        k: (v["por_celula"][0]["global"]["frac_neg_prior_clipped"] if v.get("por_celula") else None)
        for k, v in a_reports.items()
    }
    c1 = verdict_c1(fracs.get("rpe1"), {k: v for k, v in fracs.items() if k != "rpe1"})
    c2 = verdict_c2(neg)

    rpe1_b = b_reports.get("rpe1", {})
    c3 = verdict_c3(
        args.q_asimetria if args.q_asimetria is not None else rpe1_b.get("asimetria_wilcoxon", {}).get("p"),
        rpe1_b.get("asimetria", {}).get("median"),
    )
    c4 = verdict_c4(
        rpe1_b.get("rho_margen_vs_clip", {}).get("rho"),
        args.p_rho,
    )
    c5 = verdict_c5({k: v.get("asimetria", {}).get("median") for k, v in b_reports.items()})

    report = {
        "preregistration": "RISK §31",
        "precision": prec,
        "umbrales": {
            "C1_SI": C1_SI,
            "C1_NO": C1_NO,
            "C2_SI": C2_SI,
            "C3_ALPHA": C3_ALPHA,
            "C4_SI": C4_SI,
            "C4_NO": C4_NO,
        },
        "criterio_1_rpe1_recorta_mas": c1,
        "criterio_2_escala_del_recorte": c2,
        "criterio_3_asimetria": c3,
        "criterio_4_recorte_explica_derrotas": c4,
        "criterio_5_replica_en_otros_dominios": c5,
        "veredicto": overall_verdict(c1["verdict"], c3["verdict"], c4["verdict"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verdict] {prec}: {report['veredicto']} -> {args.out}")
    return EXIT_OK


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("level-a", help="recorte como propiedad del dataset (sin lotes, sin precision)")
    a.add_argument("--dataset", required=True)
    a.add_argument("--controls-json", type=Path, required=True)
    a.add_argument("--mean-delta-json", type=Path, required=True)
    a.add_argument("--consensus-genes", type=Path, default=None, help="JSON con una lista de genes")
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(func=run_level_a)

    b = sub.add_parser("level-b", help="asimetria del error sobre lotes ya generados")
    b.add_argument("--dataset", required=True)
    b.add_argument("--run-dir", type=Path, required=True)
    b.add_argument("--truth-bulk", type=Path, required=True)
    b.add_argument("--controls-json", type=Path, default=None)
    b.add_argument("--pseudobulk", default=None)
    b.add_argument("--por-celula", type=int, default=2)
    b.add_argument("--precision", default=None, help="si se da, debe coincidir con la del lote")
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(func=run_level_b)

    v = sub.add_parser("verdict", help="aplica los cinco criterios a los informes de los dos niveles")
    v.add_argument("--level-a", type=Path, nargs="+", required=True)
    v.add_argument("--level-b", type=Path, nargs="+", required=True)
    v.add_argument("--q-asimetria", type=float, default=None, help="q de BH ya corregido para el criterio 3")
    v.add_argument("--p-rho", type=float, default=None, help="p del Spearman del criterio 4")
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(func=run_verdict)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
