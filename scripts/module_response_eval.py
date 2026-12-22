"""Evaluacion de respuesta de modulos biologicos sobre el residual (RISK §16).

Evalua dos modulos con fuente (`mito`: ADN mitocondrial; `antiox`: Hallmark ROS
de MSigDB) mediante puntuacion competitiva no parametrica:

    score(v, M) = median(v[M]) - median(v[fondo])

Pruebas primarias prerregistradas en RISK §16 (sin `scipy`, usando
`biolab.recovery` y `bh_fdr` sobre los 2 modulos):
1. Spearman(score(delta_model - delta_ms, M), score(delta_true - delta_ms, M))
   con p-valor bilateral por permutacion (10.000 permutaciones, semilla 0).
2. Reduccion de error absoluto |score(model) - score(true)| frente a
   |score(mean_shift) - score(true)| con Wilcoxon pareado.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import modules as mod  # noqa: E402
from biolab import recovery as rec  # noqa: E402
from biolab import run_dir as rd  # noqa: E402
from scripts import truncation_sweep as ts  # noqa: E402
from scripts.cell_consistency import bh_fdr, replicas_por_diana  # noqa: E402
from scripts.confirm_truncation import CONVENCION, TOPE  # noqa: E402

HALLMARK_ROS_PATH = REPO_ROOT / "shared_data" / "gene_sets" / "hallmark_reactive_oxygen_species_pathway.tsv"
DEFAULT_PERMUTATIONS = 10_000
DEFAULT_SEED = 0


def competitive_score(vec: np.ndarray, in_mask: np.ndarray) -> float | None:
    """`median(vec[in_mask]) - median(vec[~in_mask])`. Devuelve `None` si falta alguno."""
    if int(in_mask.sum()) == 0 or int((~in_mask).sum()) == 0:
        return None
    return float(np.median(vec[in_mask]) - np.median(vec[~in_mask]))


def _spearman_perm(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> tuple[float | None, float | None]:
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    if xa.size < 3:
        return None, None
    obs = rec.spearman(xa, ya).value
    if obs is None or not math.isfinite(obs):
        return None, None
    rng = np.random.default_rng(seed)
    abs_obs = abs(obs)
    ge = 0
    for _ in range(n_permutations):
        pv = rec.spearman(xa, rng.permutation(ya)).value
        if pv is not None and abs(pv) >= abs_obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_permutations + 1))


def _med_iqr(vals: Sequence[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None}
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def evaluate_modules(
    per_target_scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    module_names: Sequence[str],
    *,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Calcula las dos pruebas primarias de RISK §16 y aplica BH sobre los modulos."""
    summary: dict[str, dict[str, Any]] = {}
    p_resid_list: list[float] = []
    p_resid_keys: list[str] = []
    p_err_list: list[float] = []
    p_err_keys: list[str] = []

    for mname in module_names:
        pred_resid, true_resid = [], []
        err_model, err_ms, err_gain = [], [], []
        for target in sorted(per_target_scores):
            row = per_target_scores[target].get(mname)
            if not row:
                continue
            pr = row.get("pred_resid_score")
            tr = row.get("true_resid_score")
            ms_s = row.get("ms_score")
            mod_s = row.get("model_score")
            tru_s = row.get("true_score")
            if None in (pr, tr, ms_s, mod_s, tru_s):
                continue
            pred_resid.append(float(pr))
            true_resid.append(float(tr))
            em = abs(float(mod_s) - float(tru_s))
            ems = abs(float(ms_s) - float(tru_s))
            err_model.append(em)
            err_ms.append(ems)
            # positivo = el modelo tiene MENOR error absoluto que mean-shift
            err_gain.append(ems - em)

        rho, p_perm = _spearman_perm(pred_resid, true_resid, n_permutations=n_permutations, seed=seed)
        w = rec.wilcoxon_signed_rank(err_gain)
        p_w = w.get("p")

        summary[mname] = {
            "n": len(pred_resid),
            "residual_spearman_rho": rho,
            "residual_spearman_p": p_perm,
            "abs_err_model": _med_iqr(err_model),
            "abs_err_mean_shift": _med_iqr(err_ms),
            "abs_err_reduction": _med_iqr(err_gain),
            "model_lower_error_wins": sum(1 for g in err_gain if g > 0.0),
            "model_higher_error_losses": sum(1 for g in err_gain if g < 0.0),
            "ties": sum(1 for g in err_gain if g == 0.0),
            "wilcoxon_p": p_w,
        }
        if p_perm is not None:
            p_resid_list.append(float(p_perm))
            p_resid_keys.append(mname)
        if p_w is not None:
            p_err_list.append(float(p_w))
            p_err_keys.append(mname)

    if p_resid_list:
        for k, q in zip(p_resid_keys, bh_fdr(p_resid_list), strict=True):
            summary[k]["residual_spearman_q_bh"] = float(q)
    if p_err_list:
        for k, q in zip(p_err_keys, bh_fdr(p_err_list), strict=True):
            summary[k]["wilcoxon_q_bh"] = float(q)

    return summary


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evalua respuesta de modulos biologicos sobre el residual (RISK §16).")
    p.add_argument("--run-dir", type=Path, required=True, help="Directorio del lote (e.g. holdout_k562_oficial).")
    p.add_argument("--truth-bulk", type=Path, required=True, help="Ruta a K562_gwps_raw_bulk_01.h5ad.")
    p.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dataset", default="k562", help="dataset del decoder y de las celulas control")
    p.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="fichero local de celulas control (p. ej. shared_data/hepg2_controls_sample.json); "
        "por defecto se baja controls_sample.json del hub",
    )
    p.add_argument("--out", type=Path, required=True, help="Ruta del JSON de salida.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.truth_bulk import read_bulk_truth

    def _load(p: Path) -> dict:
        return json.loads(p.read_text(encoding="utf-8"))

    prec = rd.assert_homogeneous(sorted(args.run_dir.glob("*.json")), _load)["precision"]
    crudas = replicas_por_diana(args.run_dir)
    bulk = read_bulk_truth(args.truth_bulk, wanted=set(crudas))

    st = load_settings()
    controls = (
        json.loads(args.controls_json.read_text(encoding="utf-8-sig"))
        if args.controls_json is not None
        else cg.load_hub_json("controls_sample.json", st.model_id)
    )
    decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)
    control = cg.load_control_cell(args.dataset, 0, controls, mean_deltas)
    gene_to_idx = {g: i for i, g in enumerate(control.genes)}
    md = np.array([float(mean_deltas[g]) for g in control.genes], dtype=float)
    ms_vec = rec.mean_shift_delta(md, control.ctrl_expr)

    antiox_gs = mod.load_gene_set(HALLMARK_ROS_PATH)
    gene_sets = {
        "mito": {g.upper() for g in mod.MITOCHONDRIAL_DNA.resolve(control.genes)},
        "antiox": {g.upper() for g in antiox_gs.resolve(control.genes)},
    }

    per_target: dict[str, dict[str, dict[str, float | int | None]]] = {}
    for target, filas in sorted(crudas.items()):
        if target not in bulk.delta:
            continue
        verdad = bulk.as_mapping(target)
        comunes = [g for g in control.genes if g in verdad]
        if not comunes:
            continue
        idx = np.array([gene_to_idx[g] for g in comunes])
        y_true = np.array([verdad[g]["delta"] for g in comunes], dtype=float)
        y_ms = ms_vec[idx]

        deltas = []
        for f in filas:
            up, down = cg.parse_output_sentence(f["prefijo"], gene_to_idx)
            deltas.append(ts.delta_con(*ts.truncar(up, down, TOPE), control, decoder, CONVENCION))
        y_mod = np.mean(np.vstack(deltas), axis=0)[idx]

        y_pred_resid = y_mod - y_ms
        y_true_resid = y_true - y_ms

        t_scores: dict[str, dict[str, float | int | None]] = {}
        for mname, mgenes in gene_sets.items():
            mask = np.array([g in mgenes for g in comunes], dtype=bool)
            t_scores[mname] = {
                "n_module_shared": int(mask.sum()),
                "true_score": competitive_score(y_true, mask),
                "model_score": competitive_score(y_mod, mask),
                "ms_score": competitive_score(y_ms, mask),
                "pred_resid_score": competitive_score(y_pred_resid, mask),
                "true_resid_score": competitive_score(y_true_resid, mask),
            }
        per_target[target] = t_scores

    summary = evaluate_modules(
        per_target,
        ["mito", "antiox"],
        n_permutations=args.permutations,
        seed=args.seed,
    )
    report = {
        "preregistration": "RISK §16",
        "precision": prec,
        "dataset": args.dataset,
        "tope": TOPE,
        "convencion": CONVENCION,
        "modules": {
            "mito": {"source": mod.MITOCHONDRIAL_DNA.citation, "n_in_k562": len(gene_sets["mito"])},
            "antiox": {"source": antiox_gs.citation, "n_in_k562": len(gene_sets["antiox"])},
        },
        "summary": summary,
        "by_target": per_target,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for mname, blk in summary.items():
        print(
            f"[{mname}] n={blk['n']} "
            f"resid_rho={blk['residual_spearman_rho']:+.4f} "
            f"(p={blk['residual_spearman_p']:.4f}, q={blk.get('residual_spearman_q_bh', float('nan')):.4f}) | "
            f"err_mod={blk['abs_err_model']['median']:.4f} vs err_ms={blk['abs_err_mean_shift']['median']:.4f} "
            f"wins={blk['model_lower_error_wins']}/{blk['n']} "
            f"(p={blk['wilcoxon_p']:.4f}, q={blk.get('wilcoxon_q_bh', float('nan')):.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
