"""Generador reanudable de perturbaciones con farmacos (Tahoe / A549).

Usa el mismo contrato de muestreo, parada por densidad y 3 celulas control reales
que `generate_holdout_batch.py`, pero construyendo prompts de farmacos via
`biolab.cellgemma.drug_text(drug, smiles, concentration_um)` y los controles
oficiales de `controls_sample.json['tahoe']` (A549 / CVCL_0023).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import biolab.cellgemma as cg  # noqa: E402
import scripts.calibrate_precision as cal  # noqa: E402
from biolab.degeneration import usable_prefix  # noqa: E402

DEFAULT_TARGETS = REPO_ROOT / "shared_data" / "gene_sets" / "pie_splits_tahoe_a549_unseen_pert.json"
DEFAULT_MODEL_ID = "google/cellgemma-e4b"


def safe_filename(drug_id: str) -> str:
    """Convierte un identificador de farmaco en un nombre de fichero seguro para Windows/Linux."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", drug_id).strip("_")
    return f"{cleaned}.json"


def parse_cell_indices(spec: str) -> list[int]:
    celdas = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not celdas:
        raise ValueError("--cell-idx no puede estar vacio")
    return celdas


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Genera predicciones CellGemma para farmacos Tahoe (A549).")
    ap.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")
    ap.add_argument("--offload", default="embed_tokens_per_layer")
    ap.add_argument("--cell-idx", default="0,1,2")
    ap.add_argument("--replicates", type=int, default=6)
    ap.add_argument("--max-attempts", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--max-genes", type=int, default=1000)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--limit", type=int, default=0, help="0 = todos los farmacos del JSON")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    celdas = parse_cell_indices(args.cell_idx)
    if args.replicates % len(celdas) != 0:
        print(f"FALLO: --replicates ({args.replicates}) debe ser multiplo de len(--cell-idx) ({len(celdas)})")
        return 2
    cuota = args.replicates // len(celdas)

    raw = json.loads(args.targets.read_text(encoding="utf-8"))
    drugs = list(raw["drugs"])
    if args.limit > 0:
        drugs = drugs[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    ya_completas = 0
    for item in drugs:
        out_path = args.out_dir / safe_filename(item["id"])
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                n_ok = sum(1 for r in existing.get("replicates", []) if r.get("usable", False))
                if n_ok >= args.replicates:
                    ya_completas += 1
                    continue
            except Exception:
                pass
        todo.append((item, out_path))

    print(f"  dataset                tahoe ({raw.get('cell_line', 'A549')} / {raw.get('cell_line_id', 'CVCL_0023')})")
    print(f"  drugs_total            {len(drugs)}")
    print(f"  ya_completas           {ya_completas}")
    print(f"  por_generar            {len(todo)}")
    print(f"  precision              {args.precision}")
    print(f"  cell_idx               {celdas} (cuota {cuota}/celula, total {args.replicates})")
    print(f"  batch                  {args.batch}")
    print(f"  out_dir                {args.out_dir}")

    if args.dry_run:
        print(f"\nPlan: {len(todo)} farmacos por generar.")
        return 0
    if not todo:
        print("\nNada que generar.")
        return 0

    try:
        controls = cg.load_hub_json("controls_sample.json", args.model_id)
        _decoder, mean_deltas = cg.load_decoder("tahoe", args.model_id)
        controles = {c: cg.load_control_cell("tahoe", c, controls, mean_deltas) for c in celdas}
    except Exception as exc:
        print("".join(traceback.format_exception(exc)).rstrip())
        return 3

    try:
        smp = cal.load_for_precision(args.precision, args.offload)
    except Exception as exc:
        print("".join(traceback.format_exception(exc)).rstrip())
        return 3
    print(f"\n[{args.precision}] modelo cargado")

    for idx_d, (item, out_path) in enumerate(todo, start=1):
        drug_id = item["id"]
        drug_name = item["drug"]
        smiles = item["smiles"]
        conc = float(item["concentration_um"])
        pert_text = cg.drug_text(drug_name, smiles, conc)

        replicates = []
        usable_total = 0
        seed_cursor = 0

        for c in celdas:
            prompt = cg.build_prompt(pert_text, controles[c])
            usable_c = 0
            attempts_c = 0
            while usable_c < cuota and attempts_c < args.max_attempts:
                n_run = min(args.batch, cuota - usable_c)
                seeds = [seed_cursor + i for i in range(n_run)]
                seed_cursor += n_run
                attempts_c += n_run

                got = cal.generate(
                    smp,
                    prompt,
                    seeds,
                    args.max_new_tokens,
                    args.batch,
                    stop_on_density=True,
                    max_genes=args.max_genes or None,
                )
                for row in got:
                    pref = usable_prefix(row["text"])
                    is_ok = bool(pref.usable)
                    replicates.append(
                        {
                            "seed": row["seed"],
                            "cell_idx": c,
                            "text": row["text"],
                            "n_new_tokens": row["n_new_tokens"],
                            "seconds": row["seconds"],
                            "tokens_per_s": row["tokens_per_s"],
                            "usable": is_ok,
                            "n_genes_usable": len(pref.genes),
                        }
                    )
                    if is_ok:
                        usable_c += 1
                        usable_total += 1
                    tag = "aprovechable" if is_ok else "descartada"
                    print(
                        f"  [{idx_d}/{len(todo)}] {drug_name:<24} c{c} s{row['seed']:<2} "
                        f"{row['seconds']:6.1f}s  {row['n_new_tokens']:4d} tok  "
                        f"pref={len(pref.genes):3d}  {tag}  [{usable_total}/{args.replicates}]",
                        flush=True,
                    )

        payload = {
            "dataset": "tahoe",
            "cell_line": raw.get("cell_line", "A549"),
            "cell_line_id": raw.get("cell_line_id", "CVCL_0023"),
            "id": drug_id,
            "drug": drug_name,
            "concentration_um": conc,
            "smiles": smiles,
            "moa_broad": item.get("moa_broad"),
            "human_approved": item.get("human_approved"),
            "precision": args.precision,
            "model_id": args.model_id,
            "max_new_tokens": args.max_new_tokens,
            "max_genes": args.max_genes,
            "cell_idx": celdas,
            "replicates": replicates,
        }
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(out_path)

    print("\nLote Tahoe completado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
