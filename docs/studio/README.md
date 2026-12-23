# CellGemma Virtual Cell Studio (`docs/studio/`)

Standalone, static interactive visualization of the independent audit of `google/cellgemma-e4b`
(`cellular_study_v1`, `main @ 0de866c`).

- **7 views:** animated eukaryotic cell simulation (`3×2` consensus driven by real measured outputs),
  paired `3c` vs `1c` scatter and full precision-separated table, `bf16` vs `NF4` drift & Lee (2026)
  Jaccard replication, zero-floor equation simulator (`RISK §31`), `top-1000` invariant-echo view
  (`RISK §32`), SMILES representation & `MedGemma` note, and **Workflow Studio** (interactive CLI
  builder for `scripts/audit_workflow.py` with live `EXIT 2` guard simulation and verified SHA-256
  provenance).
- **13 languages:** `es`, `en`, `zh`, `hi`, `ar` (RTL), `fr`, `bn`, `pt`, `ru`, `ur` (RTL), `de`,
  `ja`, `it`.
- **Standalone theming:** built-in dark and light palettes with a live theme toggle (`localStorage` +
  `prefers-color-scheme`).
- **Static HTML limitation:** no Python, model weights, or GPU run in the browser. Use the Workflow
  Studio command generator to execute `scripts/audit_workflow.py` locally or in Colab.
- **Pending v1.4.0 update:** `RPE1 union80 (NF4)` is currently in progress and will be added once the
  batch completes and the updated preprint is ready for public launch.

## Enable GitHub Pages

1. Merge the PR into `main`.
2. In GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Wait for the `Deploy Virtual Cell Studio to GitHub Pages` workflow (`.github/workflows/pages.yml`)
   to finish, or trigger it manually via **Actions → Run workflow**.
4. Public URL: `https://luisfelixglz-gitgud.github.io/cellular_study_v1/`
