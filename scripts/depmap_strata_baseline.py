"""Linea base del `mean-shift` en los estratos de esencialidad de DepMap (DESCRIPTIVO).

NO esta prerregistrado: se escribe despues de ver la estratificacion esencial /
no esencial del consenso de 3 celulas, asi que no decide nada y no toca ningun
veredicto Go/No-Go. Contesta dos preguntas que esa estratificacion deja abiertas:

1. **Atribucion.** Una exactitud de signo del 99 % en genes esenciales no es
   evidencia de senal del modelo si el `mean-shift` acierta lo mismo sobre los
   MISMOS genes. Este script da las dos cifras por estrato y su Wilcoxon
   pareado por diana, que es la unica comparacion legitima.
2. **Confusion con la fuerza de la perturbacion.** Los genes esenciales dan
   respuestas transcriptomicas mas fuertes, y RISK §21 ya midio que la exactitud
   direccional sigue a `delta_l2` (62 % -> 92 %). Si los dos estratos difieren en
   `delta_l2`, la estratificacion por esencialidad puede ser la de fuerza medida
   dos veces. Se reporta la mediana de `delta_l2` por estrato y la Mann-Whitney
   entre estratos para que se vea.

Criterio de lectura, escrito ANTES de calcular nada:

- La ventaja sobre el `mean-shift` dentro de un estrato se declara solo si la
  diferencia pareada por diana es positiva con Wilcoxon `p <= 0.05` sobre ese
  estrato. Una exactitud absoluta alta sin esa diferencia NO se atribuye al
  modelo.
- Si la Mann-Whitney de `delta_l2` entre estratos da `p <= 0.05`, la
  estratificacion por esencialidad queda declarada **confundida** con la fuerza
  de la perturbacion y no se presenta como control independiente.
- Los estratos con `n < 10` dianas se reportan con su `n` a la vista y sin
  ninguna lectura: no hay poder.

Entradas: el JSON de `multicell_consensus_filter.py` (que ya trae
`consensus_3cells_model_acc` y `consensus_3cells_ms_acc` por diana), el
`CRISPRGeneEffect.csv` de DepMap y, opcionalmente, el JSON de dianas con
`delta_l2`. Una precision por corrida: el informe lleva la precision del JSON de
entrada y nunca se mezclan dos (RISK §5.1).

Uso:

    uv run python scripts/depmap_strata_baseline.py \
        --consensus-json .../multicell_consensus_filter_nf4_hepg2.json \
        --depmap .../CRISPRGeneEffect.csv --model-id ACH-000739 \
        --effect-targets .../effect_targets_hepg2.json \
        --out .../depmap_strata_baseline_nf4_hepg2.json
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
from scripts.depmap_essentiality import load_depmap_gene_effects  # noqa: E402

ESSENTIAL_CUTOFF = -0.5
MIN_TARGETS_PARA_LEER = 10


def _med_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None}
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {"n": int(arr.size), "median": float(med), "q25": float(q25), "q75": float(q75)}


def leer_delta_l2(path: Path | None) -> dict[str, float]:
    """`{SYMBOL: delta_l2}` del JSON de seleccion de dianas. Nunca imputa."""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    filas = data.get("targets") or data.get("dianas") or data
    fuera: dict[str, float] = {}
    if isinstance(filas, dict):
        filas = list(filas.values())
    for fila in filas or []:
        if not isinstance(fila, dict):
            continue
        sym = fila.get("gene") or fila.get("target") or fila.get("symbol")
        val = fila.get("delta_l2")
        if sym is not None and val is not None:
            fuera[str(sym).upper()] = float(val)
    return fuera


def estratificar(
    by_target: dict[str, dict[str, Any]],
    gene_effect: dict[str, float],
    delta_l2: dict[str, float],
    cutoff: float = ESSENTIAL_CUTOFF,
) -> dict[str, Any]:
    """Parte las dianas en esenciales / no esenciales y mide modelo vs mean-shift.

    Una diana sin `gene_effect` va a `ausentes` y no se imputa a ningun estrato.
    """
    estratos: dict[str, dict[str, list[float]]] = {
        "essential": {"model": [], "mean_shift": [], "diff": [], "delta_l2": []},
        "non_essential": {"model": [], "mean_shift": [], "diff": [], "delta_l2": []},
    }
    ausentes: list[str] = []
    for target in sorted(by_target):
        fila = by_target[target] or {}
        mod = fila.get("consensus_3cells_model_acc")
        ms = fila.get("consensus_3cells_ms_acc")
        ge = gene_effect.get(target.upper())
        if mod is None or ms is None:
            continue
        if ge is None:
            ausentes.append(target)
            continue
        clave = "essential" if float(ge) <= cutoff else "non_essential"
        estratos[clave]["model"].append(float(mod))
        estratos[clave]["mean_shift"].append(float(ms))
        estratos[clave]["diff"].append(float(mod) - float(ms))
        dl2 = delta_l2.get(target.upper())
        if dl2 is not None:
            estratos[clave]["delta_l2"].append(float(dl2))

    salida: dict[str, Any] = {"ausentes_en_depmap": ausentes, "cutoff": cutoff, "estratos": {}}
    for clave, vals in estratos.items():
        w = rec.wilcoxon_signed_rank(vals["diff"])
        n = len(vals["diff"])
        salida["estratos"][clave] = {
            "n_targets": n,
            "model_acc": _med_iqr(vals["model"]),
            "mean_shift_acc": _med_iqr(vals["mean_shift"]),
            "diff_model_minus_ms": _med_iqr(vals["diff"]),
            "model_wins": sum(1 for d in vals["diff"] if d > 0.0),
            "model_losses": sum(1 for d in vals["diff"] if d < 0.0),
            "wilcoxon_p": w.get("p"),
            "delta_l2": _med_iqr(vals["delta_l2"]),
            "poder_suficiente": n >= MIN_TARGETS_PARA_LEER,
        }
    mw = rec.mann_whitney_u(estratos["essential"]["delta_l2"], estratos["non_essential"]["delta_l2"])
    salida["delta_l2_entre_estratos"] = {
        "mann_whitney_p": mw.get("p"),
        "confundido_con_fuerza": bool(mw.get("p") is not None and float(mw["p"]) <= 0.05),
    }
    return salida


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Linea base mean-shift por estrato DepMap (descriptivo).")
    p.add_argument("--consensus-json", type=Path, required=True, help="salida de multicell_consensus_filter.py")
    p.add_argument("--depmap", type=Path, required=True, help="CRISPRGeneEffect.csv de DepMap")
    p.add_argument("--model-id", required=True, help="DepMap model id (HepG2 ACH-000739, RPE1 ACH-002464)")
    p.add_argument("--effect-targets", type=Path, default=None, help="JSON con delta_l2 por diana")
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    cons = json.loads(args.consensus_json.read_text(encoding="utf-8-sig"))
    by_target = cons.get("by_target") or {}
    if not by_target:
        print("FALLO: el JSON de consenso no trae `by_target`.")
        return 2

    gene_effect = load_depmap_gene_effects(args.depmap, model_id=args.model_id)
    delta_l2 = leer_delta_l2(args.effect_targets)
    res = estratificar(by_target, gene_effect, delta_l2)

    print("DESCRIPTIVO, no prerregistrado: no decide ningun Go/No-Go (RISK §6.4).")
    print(f"precision={cons.get('precision')} dataset={cons.get('dataset')} depmap={args.model_id}")
    for clave, blk in res["estratos"].items():
        mod = blk["model_acc"]["median"]
        ms = blk["mean_shift_acc"]["median"]
        pval = blk["wilcoxon_p"]
        print(
            f"  {clave:14s} n={blk['n_targets']:3d} modelo={mod if mod is None else f'{mod:.4f}'} "
            f"mean_shift={ms if ms is None else f'{ms:.4f}'} "
            f"gana={blk['model_wins']}/{blk['n_targets']} "
            f"p={pval if pval is None else f'{pval:.4f}'} "
            f"delta_l2_med={blk['delta_l2']['median']}"
        )
        if not blk["poder_suficiente"]:
            print(f"    n < {MIN_TARGETS_PARA_LEER}: sin poder, no se lee.")
    if res["delta_l2_entre_estratos"]["confundido_con_fuerza"]:
        print("AVISO: los estratos difieren en delta_l2 -> la esencialidad NO es un control independiente")
        print("       de la fuerza de la perturbacion (RISK §21). No presentarla como tal.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "descriptivo_no_prerregistrado": True,
                "consensus_json": str(args.consensus_json),
                "dataset": cons.get("dataset"),
                "precision": cons.get("precision"),
                "depmap_model_id": args.model_id,
                **res,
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
