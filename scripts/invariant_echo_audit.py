"""Eco invariante: cuanto del filtro de consenso es un conjunto fijo de genes.

PRERREGISTRADO (RISK §32). Los cinco criterios si/no, sus zonas indeterminadas y
la estimacion FUERA DE MUESTRA se fijaron por escrito ANTES de calcular nada.
Este script no los elige: los aplica y devuelve el veredicto que salga.

Esto NO es el suelo del decoder de RISK §31, y la diferencia importa:

- El suelo (§31) es un recorte a cero, `max(0, ctrl_expr + mean_delta_global)`,
  que castiga a los genes de expresion basal baja. Pone en duda el FALLO DE RPE1.
- El eco invariante (aqui) es un conjunto fijo de genes que el modelo nombra casi
  con independencia de la entrada. Como aparece en las listas de las tres celulas
  control, SOBREVIVE POR CONSTRUCCION a la interseccion, asi que pone en duda la
  GANANCIA DEL FILTRO DE CONSENSO (`+5.22 pp` en K562, `+9.41 pp` en Tahoe).

Origen de la hipotesis ajena: Dong et al., `10.64898/2026.12.07.771870` (9-dic),
que miden una mediana del 58 % de cada conjunto predicho a la baja dentro de un
grupo fijo de 1.000 genes, contra un azar del 5,1 %. Eso es `[hipotesis]` sobre
codigo ajeno; lo que se mide aqui es nuestro: nuestras listas, nuestra verdad.

Dos hipotesis enfrentadas, y el script existe para separarlas:

- H0 (la nuestra, manuscrito §3.3): el filtro cancela ruido de muestreo a T=0.7.
- H1 (la de Dong aplicada a nosotros): el filtro enriquece el conjunto invariante
  a la entrada, y la ganancia es un eco, no una cancelacion.

CIRCULARIDAD, y como se evita. Estimar el conjunto invariante en los mismos lotes
que luego se puntuan garantiza el resultado que uno quiera. Por eso las dianas se
parten en dos mitades por hash (misma idea que `dataset.assign_split`, invariante
al orden), `INV` se estima SOLO en una mitad y todas las metricas se calculan en
la otra; luego se intercambian y se reporta la mediana de las dos direcciones,
declarando si discrepan de signo.

DENOMINADOR HONESTO. Junto a cada fraccion va el nivel de azar
`|INV| / |genes nombrables|` del dominio. Sin el, un 58 % no significa nada.

Cero GPU: ni logits, ni estados ocultos, ni generacion nueva. Se reutilizan los
prefijos ya guardados y el decoder, que es un MLP de CPU.

Una precision por corrida y por informe (RISK §5.1): el script se niega a mezclar
`bf16` y `NF4` en el mismo `--out` y ningun veredicto las junta.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts.cell_consistency import bh_fdr, equilibrar, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402
from scripts.named_genes_accuracy import sign_accuracy  # noqa: E402

EXIT_OK = 0
EXIT_FAIL = 2

# --------------------------------------------------------------------------
# Constantes PRERREGISTRADAS (RISK §32). Moverlas pone rojo
# tests/test_invariant_echo_audit.py, que es justo para lo que existe.
# --------------------------------------------------------------------------

#: Frecuencia entre dianas a partir de la cual un gen cuenta como invariante.
F_INV = 0.90
#: Variante homologa al grupo fijo de 1.000 genes de Dong et al.
TOP_INV = 1000
#: Sal del hash de la particion. Fija: cambiarla cambia las mitades.
SALT_MITADES = "biolab-eco-invariante-v1"
#: Replicas por celula de la primaria (RISK §13.5), igual que en el filtro.
POR_CELULA = 2
#: Top-N por consistencia de nombrado, homologo de `top50_named` (RISK §20).
TOP_NAMED = 50

C1_SI = 0.15  # mediana(frac_inv_consenso - frac_inv_1celula) >= +0.15 y q < 0.05
C1_NO = 0.05  # <= +0.05, o q >= 0.05
C2_FRAC_SI = 2.0 / 3.0  # ganancia_excl >= 2/3 de la original y q < 0.05
C2_FRAC_NO = 1.0 / 3.0  # <= 1/3 de la original, o q >= 0.05
C4_SI = 0.65  # precision_flip_sin_inv >= 0.65 con q < 0.05
C4_NO = 0.55  # < 0.55, o q >= 0.05
C5_MIN = 30  # mediana de genes retenidos tras excluir INV
C5_NO_EVAL = 15  # por debajo de esto el criterio 2 es NO EVALUABLE
ALFA = 0.05


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _med_iqr(vals: Sequence[float | None]) -> dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    if arr.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "q25": float(q25), "q75": float(q75)}


# --------------------------------------------------------------------------
# Particion fuera de muestra y conjunto invariante
# --------------------------------------------------------------------------


def half_of(target: str, salt: str = SALT_MITADES) -> int:
    """0 o 1 por hash del nombre de la diana, no al azar.

    Misma idea que `dataset.assign_split`: la misma diana cae siempre en la misma
    mitad, sea cual sea el orden en que se lean los ficheros.
    """
    h = hashlib.sha256(f"{salt}:{target}".encode()).digest()
    return int.from_bytes(h[:8], "big") % 2


def split_halves(targets: Sequence[str], salt: str = SALT_MITADES) -> tuple[list[str], list[str]]:
    """`(mitad_0, mitad_1)`, ordenadas y deterministas."""
    a = sorted(t for t in targets if half_of(t, salt) == 0)
    b = sorted(t for t in targets if half_of(t, salt) == 1)
    return a, b


def invariant_set(
    signos: Mapping[str, Mapping[str, int]],
    targets: Sequence[str],
    f_inv: float = F_INV,
    top_n: int = TOP_INV,
) -> dict[str, Any]:
    """Genes nombrados con el MISMO signo en >= `f_inv` de las dianas dadas.

    `signos[diana][gen]` es +1 o -1. El denominador es el numero de dianas de la
    mitad de estimacion, no el de dianas en que el gen aparece: lo que se busca
    es un gen que salga pase lo que pase con la entrada, que es la afirmacion de
    Dong et al., no un gen con signo estable cuando sale.
    """
    usables = [t for t in targets if t in signos]
    n = len(usables)
    if n == 0:
        return {"n_targets_estimacion": 0, "umbral": [], "top": [], "freq": {}}
    cuenta: dict[tuple[str, int], int] = defaultdict(int)
    for t in usables:
        for gen, s in signos[t].items():
            cuenta[(gen, int(s))] += 1
    freq: dict[str, float] = {}
    for (gen, _s), c in cuenta.items():
        f = c / n
        if f > freq.get(gen, 0.0):
            freq[gen] = f
    umbral = sorted(g for g, f in freq.items() if f >= f_inv or math.isclose(f, f_inv, rel_tol=1e-9))
    top = [g for g, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
    return {
        "n_targets_estimacion": n,
        "umbral": umbral,
        "top": sorted(top),
        "freq": freq,
        "n_umbral": len(umbral),
        "n_top": len(top),
    }


def frac_in(genes: Sequence[str], inv: set[str]) -> float | None:
    """Fraccion de la lista que cae en `inv`; `None` si la lista esta vacia."""
    if not genes:
        return None
    return float(sum(1 for g in genes if g in inv) / len(genes))


def chance_level(inv: set[str], nombrables: int) -> float | None:
    """`|INV| / |genes nombrables|`: el azar contra el que se lee `frac_in`."""
    if nombrables <= 0:
        return None
    return float(len(inv) / nombrables)


def sign_flip_precision(
    d_model: np.ndarray,
    d_prior: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float | None, int]:
    """Donde el modelo contradice al prior, con que frecuencia acierta.

    Devuelve `(precision, n_inversiones)`. Sin inversiones devuelve `(None, 0)`:
    un valor ausente es `None`, nunca un 0.0 inventado.
    """
    sm, sp, sv = np.sign(d_model), np.sign(d_prior), np.sign(y_true)
    flips = (sm != sp) & (sm != 0) & (sv != 0)
    n = int(flips.sum())
    if n == 0:
        return None, 0
    return float((sm[flips] == sv[flips]).sum() / n), n


# --------------------------------------------------------------------------
# Criterios
# --------------------------------------------------------------------------


def verdict_c1(diff_median: float | None, q: float | None) -> dict[str, Any]:
    """Criterio 1: el filtro enriquece el conjunto invariante."""
    if diff_median is None or q is None:
        return {"verdict": "SIN_DATOS", "median": diff_median, "q": q}
    if (diff_median >= C1_SI or math.isclose(diff_median, C1_SI, rel_tol=1e-9)) and q < ALFA:
        v = "SI"
    elif diff_median <= C1_NO or math.isclose(diff_median, C1_NO, rel_tol=1e-9) or q >= ALFA:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "median": float(diff_median), "q": float(q)}


def verdict_c2(
    gain_excl: float | None,
    gain_original: float | None,
    q: float | None,
    n_retenidos_median: float | None,
) -> dict[str, Any]:
    """Criterio 2: la ganancia sobrevive al excluir el conjunto invariante.

    El criterio 5 manda: con listas demasiado cortas el resultado no se emite,
    porque el signo puede aguantar sobre cuatro genes y no significar nada.
    """
    if n_retenidos_median is not None and n_retenidos_median < C5_NO_EVAL:
        return {
            "verdict": "NO_EVALUABLE",
            "motivo": f"mediana de genes retenidos {n_retenidos_median:.1f} < {C5_NO_EVAL}",
            "gain_excl": gain_excl,
            "gain_original": gain_original,
        }
    if gain_excl is None or gain_original is None or q is None:
        return {"verdict": "SIN_DATOS", "gain_excl": gain_excl, "gain_original": gain_original, "q": q}
    if gain_original <= 0:
        return {
            "verdict": "SIN_DATOS",
            "motivo": "la ganancia original no es positiva: no hay nada que sobreviva",
            "gain_excl": float(gain_excl),
            "gain_original": float(gain_original),
        }
    ratio = float(gain_excl / gain_original)
    si = (ratio >= C2_FRAC_SI or math.isclose(ratio, C2_FRAC_SI, rel_tol=1e-9)) and q < ALFA
    no = ratio <= C2_FRAC_NO or math.isclose(ratio, C2_FRAC_NO, rel_tol=1e-9) or q >= ALFA
    if si:
        v = "SI"
    elif no:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {
        "verdict": v,
        "gain_excl": float(gain_excl),
        "gain_original": float(gain_original),
        "ratio": ratio,
        "q": float(q),
    }


def verdict_c4(precision: float | None, q: float | None) -> dict[str, Any]:
    """Criterio 4: la senal de las inversiones de signo aguanta sin `INV`."""
    if precision is None or q is None:
        return {"verdict": "SIN_DATOS", "precision": precision, "q": q}
    if (precision >= C4_SI or math.isclose(precision, C4_SI, rel_tol=1e-9)) and q < ALFA:
        v = "SI"
    elif precision < C4_NO or q >= ALFA:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "precision": float(precision), "q": float(q)}


def verdict_c5(n_retenidos_median: float | None) -> dict[str, Any]:
    """Criterio 5: queda lista suficiente para juzgar."""
    if n_retenidos_median is None:
        return {"verdict": "SIN_DATOS", "median": None}
    if n_retenidos_median >= C5_MIN or math.isclose(n_retenidos_median, C5_MIN, rel_tol=1e-9):
        v = "SI"
    elif n_retenidos_median < C5_NO_EVAL:
        v = "NO"
    else:
        v = "INDETERMINADO"
    return {"verdict": v, "median": float(n_retenidos_median)}


def verdict_c3(signos_c2: Mapping[str, str]) -> dict[str, Any]:
    """Criterio 3: el criterio 2 replica en 3 de 4 dominios."""
    vals = [v for v in signos_c2.values() if v in {"SI", "NO"}]
    if len(vals) < 2:
        return {"verdict": "SIN_DATOS", "n_dominios": len(vals)}
    si = sum(1 for v in vals if v == "SI")
    no = sum(1 for v in vals if v == "NO")
    return {
        "verdict": "SI" if max(si, no) >= 3 else "NO",
        "n_si": si,
        "n_no": no,
        "n_dominios": len(vals),
    }


def overall_verdict(c1: str, c2: str) -> str:
    """Veredicto conjunto, tal como quedo prerregistrado en RISK §32."""
    if c1 == "NO":
        return "CONSENSO_INDEPENDIENTE"
    if c1 == "SI" and c2 == "NO":
        return "CONSENSO_ES_ECO"
    if c1 == "SI" and c2 == "SI":
        return "CONSENSO_PARCIALMENTE_ECO"
    if c1 == "SI" or c2 in {"INDETERMINADO", "NO_EVALUABLE"}:
        return "CONSENSO_PARCIALMENTE_ECO"
    return "INDETERMINADO"


# --------------------------------------------------------------------------
# Auditoria de un dominio, en una precision
# --------------------------------------------------------------------------


def _signo_mayoritario(up: Sequence[str], down: Sequence[str], acc: dict[str, list[int]]) -> None:
    for g in up:
        acc[g].append(+1)
    for g in down:
        acc[g].append(-1)


def _resolver_signos(acc: Mapping[str, list[int]]) -> dict[str, int]:
    """Signo por gen dentro de una diana; los empates exactos se descartan."""
    fuera: dict[str, int] = {}
    for gen, votos in acc.items():
        pos = sum(1 for v in votos if v > 0)
        neg = len(votos) - pos
        if pos == neg:
            continue
        fuera[gen] = 1 if pos > neg else -1
    return fuera


def run_audit(args: argparse.Namespace) -> int:
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_truth
    from scripts import truncation_sweep as ts

    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load_json)["precision"]
    if args.precision is not None and args.precision != prec:
        print(f"FALLO: --precision {args.precision!r} no coincide con el lote ({prec!r})")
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
    ms_mean = np.mean(np.vstack([rec.mean_shift_delta(md, controles[c].ctrl_expr) for c in celdas]), axis=0)

    # Paso 1: listas por diana, sin tocar todavia ningun criterio.
    por_diana: dict[str, dict[str, Any]] = {}
    signos: dict[str, dict[str, int]] = {}
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        eq_filas = equilibrar(filas, args.por_celula)
        gene_cells: dict[str, set[int]] = defaultdict(set)
        gene_reps: dict[str, int] = defaultdict(int)
        votos: dict[str, list[int]] = defaultdict(list)
        deltas = []
        for f in eq_filas:
            c = f["celda"]
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            up_t, down_t = ts.truncar(up, down, TOPE)
            up_v = [g for g in up_t if g in verdad]
            down_v = [g for g in down_t if g in verdad]
            for g in set(up_v) | set(down_v):
                gene_cells[g].add(c)
                gene_reps[g] += 1
            _signo_mayoritario(up_v, down_v, votos)
            deltas.append(ts.delta_con(up_t, down_t, controles[c], decoder, CONVENCION))
        if not deltas:
            continue
        signos[target] = _resolver_signos(votos)
        por_diana[target] = {
            "d_mod": np.mean(np.vstack(deltas), axis=0),
            "verdad": verdad,
            "c3": sorted(g for g, cs in gene_cells.items() if len(cs) == len(celdas)),
            "c1": sorted(g for g, cs in gene_cells.items() if len(cs) == 1),
            "top_named": [g for g, _ in sorted(gene_reps.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_NAMED]],
            "nombrables": len(verdad),
        }

    if not por_diana:
        print("FALLO: ninguna diana del lote esta en la verdad")
        return EXIT_FAIL

    # Paso 2: las dos direcciones fuera de muestra.
    mitad_0, mitad_1 = split_halves(sorted(por_diana))
    direcciones: list[dict[str, Any]] = []
    for nombre, estimacion, puntuacion in (("0->1", mitad_0, mitad_1), ("1->0", mitad_1, mitad_0)):
        inv_info = invariant_set(signos, estimacion, args.f_inv, args.top_inv)
        inv = set(inv_info[args.variante])
        filas: list[dict[str, Any]] = []
        for target in puntuacion:
            d = por_diana[target]
            filas.append(_metricas_diana(d, inv, gene_to_idx, ms_mean))
        direcciones.append(
            {
                "direccion": nombre,
                "n_estimacion": len(estimacion),
                "n_puntuacion": len(puntuacion),
                "n_inv": len(inv),
                "chance_level": chance_level(inv, int(np.median([por_diana[t]["nombrables"] for t in puntuacion]))),
                "por_diana": filas,
                "resumen": _resumen_direccion(filas),
            }
        )

    combinado = _combinar_direcciones(direcciones)
    report = {
        "preregistration": "RISK §32",
        "dataset": args.dataset,
        "precision": prec,
        "run_dir": str(args.run_dir),
        "pseudobulk": args.pseudobulk,
        "truth_depth": bulk.depth,
        "celdas": celdas,
        "por_celula": args.por_celula,
        "tope": TOPE,
        "convencion": CONVENCION,
        "variante_inv": args.variante,
        "f_inv": args.f_inv,
        "top_inv": args.top_inv,
        "salt_mitades": SALT_MITADES,
        "ganancia_original_declarada": args.gain_original,
        "n_dianas": len(por_diana),
        "direcciones": [{k: v for k, v in d.items() if k != "por_diana"} for d in direcciones],
        "por_diana": {d["direccion"]: d["por_diana"] for d in direcciones},
        "criterios": combinado["criterios"],
        "veredicto": combinado["veredicto"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    _imprimir(report)
    return EXIT_OK


def _metricas_diana(
    d: Mapping[str, Any],
    inv: set[str],
    gene_to_idx: Mapping[str, int],
    ms_mean: np.ndarray,
) -> dict[str, Any]:
    verdad, d_mod = d["verdad"], d["d_mod"]

    def _acc(glist: Sequence[str]) -> float | None:
        if not glist:
            return None
        idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
        y = np.array([verdad[g]["delta"] for g in glist], dtype=float)
        return sign_accuracy(d_mod[idx], y)

    def _flip(glist: Sequence[str]) -> tuple[float | None, int]:
        if not glist:
            return None, 0
        idx = np.array([gene_to_idx[g] for g in glist], dtype=int)
        y = np.array([verdad[g]["delta"] for g in glist], dtype=float)
        return sign_flip_precision(d_mod[idx], ms_mean[idx], y)

    c3, c1 = list(d["c3"]), list(d["c1"])
    c3_sin = [g for g in c3 if g not in inv]
    c1_sin = [g for g in c1 if g not in inv]
    top_sin = [g for g in d["top_named"] if g not in inv]
    acc_c3, acc_c1 = _acc(c3), _acc(c1)
    acc_c3_sin, acc_c1_sin = _acc(c3_sin), _acc(c1_sin)
    flip_c3_sin, n_flip_c3 = _flip(c3_sin)
    flip_top_sin, n_flip_top = _flip(top_sin)
    return {
        "n_c3": len(c3),
        "n_c1": len(c1),
        "n_c3_sin_inv": len(c3_sin),
        "n_c1_sin_inv": len(c1_sin),
        "n_top_named_sin_inv": len(top_sin),
        "frac_inv_c3": frac_in(c3, inv),
        "frac_inv_c1": frac_in(c1, inv),
        "diff_frac_inv": None
        if (frac_in(c3, inv) is None or frac_in(c1, inv) is None)
        else frac_in(c3, inv) - frac_in(c1, inv),
        "acc_c3": acc_c3,
        "acc_c1": acc_c1,
        "gain": None if (acc_c3 is None or acc_c1 is None) else acc_c3 - acc_c1,
        "acc_c3_sin_inv": acc_c3_sin,
        "acc_c1_sin_inv": acc_c1_sin,
        "gain_sin_inv": None if (acc_c3_sin is None or acc_c1_sin is None) else acc_c3_sin - acc_c1_sin,
        "flip_precision_c3_sin_inv": flip_c3_sin,
        "n_flips_c3_sin_inv": n_flip_c3,
        "flip_precision_top_named_sin_inv": flip_top_sin,
        "n_flips_top_named_sin_inv": n_flip_top,
    }


def _resumen_direccion(filas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def col(k: str) -> list[float | None]:
        return [f[k] for f in filas]

    diffs = [v for v in col("diff_frac_inv") if v is not None]
    gains = [v for v in col("gain") if v is not None]
    gains_sin = [v for v in col("gain_sin_inv") if v is not None]
    flips_c3 = [v for v in col("flip_precision_c3_sin_inv") if v is not None]
    flips_top = [v for v in col("flip_precision_top_named_sin_inv") if v is not None]
    return {
        "diff_frac_inv": _med_iqr(diffs),
        "p_diff_frac_inv": rec.wilcoxon_signed_rank(diffs)["p"],
        "gain": _med_iqr(gains),
        "gain_sin_inv": _med_iqr(gains_sin),
        "p_gain_sin_inv": rec.wilcoxon_signed_rank(gains_sin)["p"],
        "flip_precision_c3_sin_inv": _med_iqr(flips_c3),
        "p_flip_c3": rec.wilcoxon_signed_rank([v - 0.5 for v in flips_c3])["p"],
        "flip_precision_top_named_sin_inv": _med_iqr(flips_top),
        "p_flip_top": rec.wilcoxon_signed_rank([v - 0.5 for v in flips_top])["p"],
        "n_c3_sin_inv": _med_iqr(col("n_c3_sin_inv")),
        "frac_inv_c3": _med_iqr([v for v in col("frac_inv_c3") if v is not None]),
        "frac_inv_c1": _med_iqr([v for v in col("frac_inv_c1") if v is not None]),
    }


def _mediana_direcciones(direcciones: Sequence[Mapping[str, Any]], campo: str, sub: str = "median") -> float | None:
    vals = [d["resumen"][campo][sub] for d in direcciones if d["resumen"][campo][sub] is not None]
    if not vals:
        return None
    return float(np.median(vals))


def _peor_p(direcciones: Sequence[Mapping[str, Any]], campo: str) -> float | None:
    """El p menos favorable de las dos direcciones: no se elige el que conviene."""
    vals = [d["resumen"][campo] for d in direcciones if d["resumen"][campo] is not None]
    if not vals:
        return None
    return float(max(vals))


def _signo_discrepa(direcciones: Sequence[Mapping[str, Any]], campo: str) -> bool:
    vals = [d["resumen"][campo]["median"] for d in direcciones if d["resumen"][campo]["median"] is not None]
    return len(vals) == 2 and (vals[0] > 0) != (vals[1] > 0)


def _combinar_direcciones(direcciones: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Las dos direcciones en una, con BH sobre la familia real de este informe."""
    ps = [
        _peor_p(direcciones, "p_diff_frac_inv"),
        _peor_p(direcciones, "p_gain_sin_inv"),
        _peor_p(direcciones, "p_flip_c3"),
        _peor_p(direcciones, "p_flip_top"),
    ]
    qs = bh_fdr(list(ps))
    diff_med = _mediana_direcciones(direcciones, "diff_frac_inv")
    gain_med = _mediana_direcciones(direcciones, "gain")
    gain_sin_med = _mediana_direcciones(direcciones, "gain_sin_inv")
    n_ret = _mediana_direcciones(direcciones, "n_c3_sin_inv")
    flip_c3 = _mediana_direcciones(direcciones, "flip_precision_c3_sin_inv")
    c1 = verdict_c1(diff_med, qs[0])
    c2 = verdict_c2(gain_sin_med, gain_med, qs[1], n_ret)
    c4 = verdict_c4(flip_c3, qs[2])
    c5 = verdict_c5(n_ret)
    return {
        "criterios": {
            "c1_enriquecimiento": c1,
            "c2_supervivencia": c2,
            "c4_inversiones": c4,
            "c5_lista_suficiente": c5,
            "q_bh": {"diff_frac_inv": qs[0], "gain_sin_inv": qs[1], "flip_c3": qs[2], "flip_top": qs[3]},
            "signo_discrepa_entre_mitades": {
                "diff_frac_inv": _signo_discrepa(direcciones, "diff_frac_inv"),
                "gain_sin_inv": _signo_discrepa(direcciones, "gain_sin_inv"),
            },
        },
        "veredicto": overall_verdict(c1["verdict"], c2["verdict"]),
    }


def run_verdict(args: argparse.Namespace) -> int:
    """Criterio 3 y veredicto conjunto sobre informes ya escritos."""
    informes = [_load_json(p) for p in args.informe]
    precisiones = sorted({i["precision"] for i in informes})
    if len(precisiones) > 1:
        print(f"FALLO: RISK §5.1 — no se mezclan precisiones en un veredicto: {precisiones}")
        return EXIT_FAIL
    por_dataset = {i["dataset"]: i["criterios"]["c2_supervivencia"]["verdict"] for i in informes}
    c3 = verdict_c3(por_dataset)
    veredictos = {i["dataset"]: i["veredicto"] for i in informes}
    out = {
        "preregistration": "RISK §32",
        "precision": precisiones[0],
        "informes": [str(p) for p in args.informe],
        "c2_por_dataset": por_dataset,
        "c3_replicacion": c3,
        "veredicto_por_dataset": veredictos,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[c3 replicacion] {c3['verdict']} (SI={c3.get('n_si')}, NO={c3.get('n_no')})")
    for ds, v in sorted(veredictos.items()):
        print(f"  {ds}: {v}")
    return EXIT_OK


def _fmt(val: float | None, spec: str) -> str:
    return "n/d" if val is None else format(val, spec)


def _imprimir(report: Mapping[str, Any]) -> None:
    cr = report["criterios"]
    for d in report["direcciones"]:
        r = d["resumen"]
        print(
            f"[{d['direccion']}] est={d['n_estimacion']} punt={d['n_puntuacion']} |INV|={d['n_inv']} "
            f"(azar {_fmt(d['chance_level'], '.4f')}) | frac_inv 3c={_fmt(r['frac_inv_c3']['median'], '.4f')} "
            f"vs 1c={_fmt(r['frac_inv_c1']['median'], '.4f')} | ganancia {_fmt(r['gain']['median'], '+.4f')} "
            f"-> sin INV {_fmt(r['gain_sin_inv']['median'], '+.4f')}"
        )
    print(
        f"[criterios] c1={cr['c1_enriquecimiento']['verdict']} c2={cr['c2_supervivencia']['verdict']} "
        f"c4={cr['c4_inversiones']['verdict']} c5={cr['c5_lista_suficiente']['verdict']}"
    )
    print(f"[RISK §32 veredicto] {report['veredicto']}  ({report['dataset']}, {report['precision']})")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Eco invariante del filtro de consenso (RISK §32)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="un dominio, una precision, lotes ya generados")
    a.add_argument("--dataset", required=True)
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--truth-bulk", type=Path, required=True)
    a.add_argument("--controls-json", type=Path, default=None)
    a.add_argument("--pseudobulk", default=None)
    a.add_argument("--por-celula", type=int, default=POR_CELULA)
    a.add_argument("--precision", default=None, help="si se da, debe coincidir con la del lote")
    a.add_argument("--variante", choices=("umbral", "top"), default="umbral")
    a.add_argument("--f-inv", type=float, default=F_INV)
    a.add_argument("--top-inv", type=int, default=TOP_INV)
    a.add_argument(
        "--gain-original",
        type=float,
        default=None,
        help="ganancia publicada de esa corrida, solo para dejarla escrita en el informe",
    )
    a.add_argument("--out", type=Path, required=True)
    a.set_defaults(func=run_audit)

    v = sub.add_parser("veredicto", help="criterio 3 sobre informes ya escritos")
    v.add_argument("--informe", type=Path, nargs="+", required=True)
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(func=run_verdict)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
