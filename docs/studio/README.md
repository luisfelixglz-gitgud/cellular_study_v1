# CellGemma Virtual Cell Studio (`docs/studio/`)

Standalone, static interactive visualization of the independent audit of `google/cellgemma-e4b`
(`cellular_study_v1`, `v1.4`, `main @ 4d79fc2`).

- **7 views:** animated eukaryotic cell simulation (`3×2` consensus driven by real measured outputs),
  paired `3c` vs `1c` scatter and full precision-separated table (11 cohorts incl. `§3.10` DiD
  `+1.75 pp`), `bf16` vs `NF4` drift & Lee (2026) Jaccard replication (incl. Tahoe canonical `n=95`),
  zero-floor equation simulator (`RISK §31`, `SUELO_DESCARTADO`), `top-1000` invariant-echo view
  (`RISK §32, §32.7 (PR #141)`, `umbral` vs `top-1000`), SMILES representation & `MedGemma` note, and **Workflow
  Studio** (interactive CLI builder for `scripts/audit_workflow.py` with live `EXIT 2` guard
  simulation and 27 verified SHA-256 hashes).
- **13 languages:** `es`, `en`, `zh`, `hi`, `ar` (RTL), `fr`, `bn`, `pt`, `ru`, `ur` (RTL), `de`,
  `ja`, `it`.
- **Standalone theming:** built-in dark and light palettes with a live theme toggle (`localStorage` +
  `prefers-color-scheme`).
- **Static HTML limitation:** no Python, model weights, or GPU run in the browser. Use the Workflow
  Studio command generator to execute `scripts/audit_workflow.py` locally or in Colab.
- **`v1.4` status:** **`RPE1 union80 (NF4)` is complete (`80/80`, `A–C` prefix, `1` overlap
  `CCDC115`)** — `3c` beats `1c` strongly (`+8.58 pp`, `63/80`, `p = 8.11e-11`) and **ties
  `mean-shift` (`0.00 pp`, `31/38/11`, `p = 0.5559`)** (`RISK §33.2`). Open follow-ups (GPU `1×6`
  controls, random-sample union batches, `tahoe_bf16` in `§31`/`§32`, `delta_l2` by DepMap stratum)
  are tracked in [`docs/preprint/MEDICIONES_PENDIENTES.md`](../preprint/MEDICIONES_PENDIENTES.md).

## Enable GitHub Pages

1. Merge the PR into `main`.
2. In GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Wait for the `Deploy Virtual Cell Studio to GitHub Pages` workflow (`.github/workflows/pages.yml`)
   to finish, or trigger it manually via **Actions → Run workflow**.
4. Public URL: `https://luisfelixglz-gitgud.github.io/cellular_study_v1/`
