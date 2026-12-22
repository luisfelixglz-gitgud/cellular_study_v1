"""Control minimo de invariancia de SMILES en Tahoe-100M A549 (HF #35).

Prepara paneles deterministas de n farmacos con tres variantes SMILES
(`original`, `canonical` RDKit y `randomized` RDKit con semilla fija) en
ficheros de objetivos separados para `scripts/generate_tahoe_batch.py`, y
resume de forma no parametrica (mediana, IQR, Wilcoxon pareado) la
diferencia de exactitud direccional tras consenso 3-celulas.

No modifica batches cerrados ni `DATASET_VERSION`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import recovery as rec  # noqa: E402

DEFAULT_TARGETS = REPO_ROOT / "shared_data" / "gene_sets" / "pie_splits_tahoe_a549_unseen_pert.json"
DEFAULT_N_DRUGS = 10
DEFAULT_SEED = 20261217


def _import_rdkit_chem() -> Any:
    try:
        from rdkit import Chem  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("rdkit no esta instalado; instala rdkit para canonicalizar/aleatorizar SMILES") from exc
    return Chem


def canonicalize_smiles(smiles: str) -> str:
    """Devuelve el SMILES canonico RDKit; lanza ValueError si el SMILES es invalido."""
    chem = _import_rdkit_chem()
    mol = chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES invalido para RDKit: {smiles!r}")
    return str(chem.MolToSmiles(mol, canonical=True))


def randomize_smiles(smiles: str, seed: int = DEFAULT_SEED) -> str:
    """Devuelve un SMILES no canonico valido permutando el orden de atomos de forma determinista."""
    chem = _import_rdkit_chem()
    mol = chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES invalido para RDKit: {smiles!r}")
    n_atoms = mol.GetNumAtoms()
    if n_atoms <= 1:
        return str(chem.MolToSmiles(mol, canonical=True))
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_atoms).tolist()
    renumbered = chem.RenumberAtoms(mol, order)
    return str(chem.MolToSmiles(renumbered, canonical=False))


def select_panel(drugs: Sequence[Mapping[str, Any]], n: int = DEFAULT_N_DRUGS, seed: int = DEFAULT_SEED) -> list[dict]:
    """Selecciona `n` farmacos de forma determinista por SHA-256(seed:id) sin sesgo alfabetico."""
    if n < 1:
        raise ValueError("n debe ser >= 1")
    ranked = sorted(
        drugs,
        key=lambda d: hashlib.sha256(f"{seed}:{d['id']}".encode()).hexdigest(),
    )
    return [dict(item) for item in ranked[: min(n, len(ranked))]]


def build_variant_targets(
    raw: Mapping[str, Any],
    *,
    n: int = DEFAULT_N_DRUGS,
    seed: int = DEFAULT_SEED,
    canonical_fn: Callable[[str], str] = canonicalize_smiles,
    random_fn: Callable[[str, int], str] = randomize_smiles,
) -> dict[str, dict[str, Any]]:
    """Construye los 3 payloads de objetivos (`original`, `canonical`, `randomized`)."""
    panel = select_panel(raw["drugs"], n=n, seed=seed)
    variants: dict[str, list[dict[str, Any]]] = {"original": [], "canonical": [], "randomized": []}
    for idx, item in enumerate(panel):
        orig = str(item["smiles"])
        can = canonical_fn(orig)
        rnd = random_fn(orig, seed + idx)
        for name, smi in (("original", orig), ("canonical", can), ("randomized", rnd)):
            entry = dict(item)
            entry["smiles"] = smi
            entry["smiles_variant"] = name
            entry["smiles_original"] = orig
            variants[name].append(entry)

    out: dict[str, dict[str, Any]] = {}
    for name, items in variants.items():
        out[name] = {
            "source": raw.get("source", "tahoe_a549_unseen_pert"),
            "cell_line": raw.get("cell_line", "A549"),
            "cell_line_id": raw.get("cell_line_id", "CVCL_0023"),
            "smiles_variant": name,
            "panel_seed": seed,
            "n_drugs": len(items),
            "drugs": items,
        }
    return out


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


def summarize_invariance(
    baseline_by_target: Mapping[str, Mapping[str, Any]],
    variant_by_target: Mapping[str, Mapping[str, Any]],
    metric_key: str = "consensus_3cells_model_acc",
) -> dict[str, Any]:
    """Compara de forma pareada y no parametrica una variante SMILES frente al original."""
    common = sorted(set(baseline_by_target) & set(variant_by_target))
    base_vals: list[float] = []
    var_vals: list[float] = []
    diffs: list[float] = []
    for target in common:
        b = baseline_by_target[target].get(metric_key)
        v = variant_by_target[target].get(metric_key)
        if b is None or v is None:
            continue
        bf, vf = float(b), float(v)
        base_vals.append(bf)
        var_vals.append(vf)
        diffs.append(vf - bf)

    w = rec.wilcoxon_signed_rank(diffs)
    return {
        "metric": metric_key,
        "n_paired": len(diffs),
        "baseline": _med_iqr(base_vals),
        "variant": _med_iqr(var_vals),
        "diff_variant_minus_baseline": _med_iqr(diffs),
        "variant_higher_count": sum(1 for d in diffs if d > 0.0),
        "variant_lower_count": sum(1 for d in diffs if d < 0.0),
        "wilcoxon_p": w.get("p"),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Control de invariancia SMILES para Tahoe A549 (HF #35).")
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Genera JSONs de objetivos original/canonical/randomized.")
    prep.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    prep.add_argument("--out-dir", type=Path, required=True)
    prep.add_argument("--n", type=int, default=DEFAULT_N_DRUGS)
    prep.add_argument("--seed", type=int, default=DEFAULT_SEED)

    ev = sub.add_parser("compare", help="Compara dos informes de multicell_consensus_filter.py.")
    ev.add_argument("--baseline-report", type=Path, required=True)
    ev.add_argument("--variant-report", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "prepare":
        raw = json.loads(args.targets.read_text(encoding="utf-8-sig"))
        variants = build_variant_targets(raw, n=args.n, seed=args.seed)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, payload in variants.items():
            out_path = args.out_dir / f"tahoe_smiles_{name}_n{args.n}.json"
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[{name}] {payload['n_drugs']} farmacos -> {out_path}")
        return 0

    base = json.loads(args.baseline_report.read_text(encoding="utf-8-sig"))
    var = json.loads(args.variant_report.read_text(encoding="utf-8-sig"))
    report = {
        "baseline_report": str(args.baseline_report),
        "variant_report": str(args.variant_report),
        "consensus_3cells": summarize_invariance(
            base.get("by_target", {}), var.get("by_target", {}), "consensus_3cells_model_acc"
        ),
        "single_cell_only": summarize_invariance(
            base.get("by_target", {}), var.get("by_target", {}), "single_cell_only_model_acc"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    c3 = report["consensus_3cells"]
    print(
        f"[consensus_3cells] n={c3['n_paired']} diff_med={c3['diff_variant_minus_baseline']['median']} p={c3['wilcoxon_p']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
