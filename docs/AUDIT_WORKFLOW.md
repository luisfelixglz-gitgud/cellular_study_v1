# Reusable Virtual-Cell Audit Workflow (`scripts/audit_workflow.py`)

This workflow packages the lessons learned from auditing **CellGemma-E4B** across four biological
domains (`K562`, `HepG2`, `hTERT-RPE1`, `Tahoe-100M A549`) and two numerical precisions (`bf16`,
`NF4`) into a single precision-safe CPU command.

## Core Design Rules
1. **Canonicalize drug SMILES with RDKit** before inference. On `Tahoe-100M A549` (`n = 95`),
   converting Kekulized SMILES to RDKit aromatic canonical SMILES increased `3c` directional
   accuracy by `+5.38 pp` (`bf16`, `p = 4.39e-7`) and `+7.30 pp` (`NF4`, `p = 3.48e-6`).
2. **Use the `3×2` multi-cell design** (`3` control cells × `2` replicates per target) with
   per-cell quotas so within-cell sampling noise and between-cell variance stay separated.
3. **Never mix precisions** (`bf16` and `NF4` always live in separate directories and separate
   JSON reports).
4. **Always report the dual invariant-echo check** (`RISK §32`):
   - `umbral` (`F_INV = 0.90`): tests for extreme near-universal genes.
   - `top` (`TOP_INV = 1000`): tests how much of the consensus list lives inside the model's
     1,000 most frequently named genes (shared pan-perturbation programs vs specific targets).

## Usage

Preview the exact planned commands (no reports written):

```bash
uv run --no-sync python scripts/audit_workflow.py \
  --dataset hepg2 \
  --precision nf4 \
  --run-dir runs/holdout_hepg2_cellidx_nf4 \
  --truth-bulk truth/nadig24_hepg2_preprocessed.h5ad \
  --controls-json shared_data/hepg2_controls_sample.json \
  --pseudobulk mean_of_log \
  --out-dir reports/hepg2_nf4 \
  --dry-run
```

Run the full workflow (writes `provenance_<dataset>_<precision>.json` plus all audit JSONs):

```bash
uv run --no-sync python scripts/audit_workflow.py \
  --dataset hepg2 \
  --precision nf4 \
  --run-dir runs/holdout_hepg2_cellidx_nf4 \
  --truth-bulk truth/nadig24_hepg2_preprocessed.h5ad \
  --controls-json shared_data/hepg2_controls_sample.json \
  --pseudobulk mean_of_log \
  --pair-dir runs/holdout_hepg2_cellidx_bf16 \
  --out-dir reports/hepg2_nf4
```

## Outputs
- `provenance_<dataset>_<precision>.json`: `timestamp_utc`, `git_head`, `truth_bulk_sha256`,
  target count, precision, and executed steps.
- `multicell_<dataset>_<precision>.json`: `3c` vs `1c` vs paired `mean-shift`.
- `level_b_<dataset>_<precision>.json`: zero-floor asymmetry audit (`RISK §31`).
- `echo_umbral_<dataset>_<precision>.json`: `RISK §32` (`F_INV = 0.90`).
- `echo_top1000_<dataset>_<precision>.json`: `RISK §32` (`TOP_INV = 1000`).
- `jaccard_paired_<dataset>.json` (only if `--pair-dir` is provided): paired `bf16` vs `NF4`
  list drift (`--pair-by cell`).
