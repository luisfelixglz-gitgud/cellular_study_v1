# Independent Multi-Tissue & Pharmacological Audit of CellGemma (`google/cellgemma-e4b`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25264111.svg)](https://doi.org/10.5281/zenodo.25264111)

Reproducible, preregistered **`v1.4`** evaluation of `google/cellgemma-e4b` across **4 biological
domains (`n = 229` consensus-evaluable perturbations; `230` total generated)**: K562 leukemia
(`n = 61` total, `n = 60` non-empty consensus), HepG2 hepatoblastoma (`n = 35` intersection + `n = 80`
`A–C` expansion), non-transformed hTERT-RPE1 retina (`n = 39` intersection + `n = 80` `A–C` expansion),
and Tahoe-100M A549 small-molecule perturbations (`n = 95` unseen drugs at `5.0 µM`), plus full
paired `bf16` vs `NF4` evaluations across all 4 domains.

Explore the interactive 13-language **Virtual Cell Studio**:
[`docs/studio/index.html`](docs/studio/index.html) (GitHub Pages URL once deployed via
`.github/workflows/pages.yml`: `https://luisfelixglz-gitgud.github.io/cellular_study_v1/`).

All statistical tests are non-parametric (medians, IQR, paired Wilcoxon signed-rank, 5,000-resample
bootstrap 95 % CIs, Spearman correlations, Benjamini-Hochberg FDR). `bf16` and `NF4` cohorts are
kept strictly separated in every test and BH-FDR family (`RISK §5.1`). No synthetic surrogates are
used; missing values are reported as `None`/`NaN`, never `0.0`.

---

## 4-Domain Summary: 3-Cell Consensus Filter (`n = 229` evaluable / `230` total, `TOPE = 400`)

Cross-domain BH-FDR `m = 4` adjusts multiplicity across the 4 primary domain summaries (1 `bf16`
domain + 3 `NF4` domains); no samples, profiles, or hypothesis tests pool `bf16` and `NF4`.

| Domain | Precision | `n` | `3c` vs `1c` (median paired diff, 95 % CI) | `p` / `q_BH` | `3c` vs `mean-shift` (median paired diff, 95 % CI) | `p` / `q_BH` | `NF4 vs bf16` (`sign_agr` / `n`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K562** (leukemia, CRISPRi) | `bf16` | 60 | `+5.22 pp` `[+2.14, +8.87]` (`44/60`) | `2.42e-5` / `4.84e-5` | `+1.11 pp` `[+0.00, +2.33]` (`36/60`) | `0.0044` / `0.0087` | `99.54 %` (`n = 61`, `RISK §15.4`) |
| **HepG2** (hepatoblastoma, CRISPRi) | `nf4` | 35 | `+5.85 pp` `[-0.51, +8.97]` (`22/35`) | `0.0503` / `0.0503` | `+0.00 pp` `[-0.57, +0.48]` (`17/35`) | `0.3286` / `0.3286` | `99.88 %` (`n = 5` sent.; `n = 35` `RISK §33.1`) |
| **RPE1** (non-transformed retina, CRISPRi) | `nf4` | 39 | `+4.34 pp` `[+0.55, +8.09]` (`27/39`) | `0.0035` / `0.0047` | `+0.24 pp` `[+0.00, +1.27]` (`25/39`) | `0.0105` / `0.0140` | `100.00 %` (`n = 5` sent.; `n = 39` `RISK §33.1`) |
| **Tahoe A549** (small molecules, `5 µM`) | `nf4` | 95 | **`+9.41 pp`** `[+5.88, +12.42]` (`73/95`) | `2.01e-7` / `8.05e-7` | **`+1.69 pp`** `[+0.64, +3.18]` (`60/95`) | `0.0014` / `0.0055` | `n = 95` (`RISK §27, §33.1`) |

- **Preregistered Tahoe verdict (`RISK §22.4`):** **`FALSA`** (`+9.41 pp > +5.22 pp`), refuting the
  trivial discard-fraction hypothesis and confirming that 3-cell consensus isolates reproducible
  pharmacological signal across cell states.
- **v1.4 `HepG2`/`RPE1` expansion — full `bf16` & `NF4 union80` (`RISK §33`, `A–C` prefixes):**
  - **Full `bf16` intersections (`RISK §33.1`, separate from `NF4`):** `HepG2 inter35 bf16` gives
    `3c = 79.41 %` vs `1c = 71.43 %` (`+0.72 pp`, `p = 0.2071`, NS) and vs `mean-shift = 76.24 %`
    (`+0.58 pp`, `p = 0.0143`, `q_BH = 0.0286`); `RPE1 inter39 bf16` gives `3c = 93.07 %` vs
    `1c = 87.36 %` (`+1.91 pp`, `p = 0.0386`) and vs `mean-shift = 86.27 %` (`+0.41 pp`, `p = 0.0015`,
    `q_BH = 0.0030`). Paired `NF4 − bf16` accuracy ties in both (`HepG2 +0.40 pp`, `p = 0.6680`;
    `RPE1 +0.97 pp`, `p = 0.1583`).
  - **`NF4 union80` (`A–C` alphabetical prefixes, NOT random samples, `RISK §33.2`):**
    - `HepG2 union80 NF4` (`AATF → CDC123`, `n = 80`, **4 overlaps** with `inter35`): `3c = 80.30 %`
      vs `1c = 64.51 %` (**`+6.42 pp`**, `55/80`, `p = 4.20e-7`); vs `mean-shift = 77.83 %`
      (`+0.23 pp`, `40/25/15`, `p = 0.0459`; excluding 4 overlaps, `n = 76`: `p = 0.0815`, NS).
    - **`RPE1 union80 NF4`** (`AASDHPPT → CCDC115`, `n = 80`, **1 overlap `CCDC115`**, `79` new):
      `3c = 87.55 %` vs `1c = 71.53 %` (**`+8.58 pp`**, `63/80`, **`p = 8.11e-11`**), **but ties
      `mean-shift` (`85.20 %`, `Δ = 0.00 pp`, `31/38/11`, `p = 0.5559`)**. Excluding `CCDC115`
      (`n = 79`) gives `+8.39 pp` (`p = 1.52e-10`) vs `1c` and **`0.00 pp` (`p = 0.4937`)** vs
      `mean-shift`. Strong consensus gains over `1c` do not imply beating the prior on expanded RPE1.
- **Preregistered `M = 6` control & `§3.10` DiD closed (`RISK §25, §34`, `n = 94` Tahoe `NF4`):**
  **`DIVERSIDAD_CELULAR_CONFIRMADA`** — at equal compute (`M = 6`), `3 cells × 2 replicates` beats
  `1 cell × 6 replicates` (`+1.26 pp`, 95 % CI `[+0.39, +2.41]`, `57/94`, exact `p = 0.0223`) and
  beats `mean-shift` (`+1.68 pp`, `59/94`, `p = 0.0021`), whereas `1×6` does not (`+0.52 pp`,
  `50/94`, `p = 0.2152`, NS). The **paired diff-in-diff `(3×2 − ms) − (1×6 − ms)`** closes `§3.10`:
  **`+1.75 pp`** (95 % CI `[+1.11, +2.33]`, `62/32/0`, exact Wilcoxon **`p = 1.93e-4`**), with prior
  shift `-0.11 pp` (`p = 0.6990`, NS); `3×2` retains fewer genes (`239.5` vs `292.5`, `-43.5`
  paired, `p = 1.12e-12`). `HepG2` and `RPE1` still lack `1×6` GPU controls.
- **Full `95/95` paired Tahoe `bf16` vs `NF4` sweep (`RISK §27, §33.1`):** 3-cell consensus holds in
  pure `bf16` (`+6.03 pp`, `64/94`, `p = 2.00e-6`, verdict `FALSA`; vs `mean-shift` `+0.00 pp`,
  `p = 0.5450`, NS); `precision_jaccard_paired.py` reproduces Lee (2026) v2 at scale (`inter =
  0.4898` vs `0.5625 / 0.5569`, `q = 6.12e-7 / 2.43e-5`). Against wet-lab truth, raw `1c` ties
  (`p = 0.0651`, NS) and under 3-cell consensus no loss of directional accuracy is detected (`NF4`
  `74.70 %` vs `bf16` `72.30 %`, `+2.22 pp`, `66/95`, asymptotic `p = 3.95e-6` / exact `1.90e-6`).
- **Full `95/95` RDKit canonical SMILES sweep (`RISK §28–§30, §35.4`, HF #35):** converting
  `Tahoe-100M` Kekulized SMILES to RDKit aromatic `canonical` SMILES (`uv.lock` pins **`rdkit
  2026.9.3`** in PEP 735 `chem` dependency-group: `uv sync --group chem`) boosts self-consistency (`intra_bf16`: `0.5625 → 0.6627`,
  `inter`: `0.4898 → 0.6139`) and raises 3-cell consensus accuracy to **`84.96 %`** in `bf16`
  (`+5.38 pp` vs Kekulized, `72/95`, `p = 4.39e-7`, `q_BH = 5.85e-7`; vs `mean-shift` `71/95`,
  `p = 1.02e-7`, `q_BH = 2.04e-7`) and **`86.14 %`** in `NF4` (`+7.30 pp` vs Kekulized, `64/95`,
  `p = 3.48e-6`, `q_BH = 3.48e-6`; vs `mean-shift` `77/95`, `p = 3.69e-12`, `q_BH = 1.48e-11`).
  *Correction:* pilot `§28` `"exclusivamente"` wording is superseded at `n = 95` (`1c` also improves:
  `+5.49 pp` `bf16`, `+6.71 pp` `NF4`); `§28 bf16 3c randomized` is borderline (`q_BH = 0.0455` /
  unrounded `0.0456`, `RISK §30, §35.4`).
- **Decoder floor & invariant-echo audits (`RISK §31–§32, §35.1–§35.2`):**
  - **`RISK §31` (`SUELO_DESCARTADO`):** zero-expression decoder floor does not explain RPE1's
    primary failure under separate `bf16` (`m = 3`) and `NF4` (`m = 4`, both `inter` and `union80`)
    BH-FDR families; every `rho(clip, margin)` is **positive** (opposite sign to hypothesis).
  - **`RISK §32, §32.7` (invariant echo, PR #141):** under `umbral ≥ 90 %`, preregistered `K562 bf16`
    and `Tahoe NF4` return **`CONSENSO_INDEPENDIENTE`**, preregistered `HepG2 inter35` and `RPE1 inter39`
    return **`INDETERMINADO` (`SIN_DATOS`)** (so `C3` is `SIN_DATOS` in each precision), and sensitivity
    `union80 NF4` (`A–C`) returns **`CONSENSO_INDEPENDIENTE`**. Under **`top-1000`**, `Tahoe NF4`
    returns **`CONSENSO_PARCIALMENTE_ECO`** (`70.5 %` overlap, `ratio = 0.648`, `q_activas = 0.2401`)
    and `K562`/`HepG2`/`RPE1` return **`INDETERMINADO_LISTA_CORTA`** (`RPE1 union80`: `98.87 % / 98.75 %`
    overlap leaving median `3.0` genes; `HepG2 union80`: `94.92 % / 95.61 %`, median `6.0` genes) —
    broad-list echo is **NOT** ruled out.
- **Top-50 sign-flip denominators (`RISK §35.3`, `AUDIT §A11`):** CPU verification confirms RPE1/HepG2
  `100.00 %` Top-50 medians rest on sparse denominators (`RPE1 union80 NF4 top50`: median **`0.0`**
  flips/target, `58/80` zero flips, `147/155 = 94.84 %` pooled; `consensus_3cells`: `89.13 %`,
  `p = 0.0791`, NS).
- **Cryptographic provenance:** full SHA-256 manifest in `RISK_ASSESSMENT_AND_MITIGATION.md` §24.4,
  §25.3, §26–§29, §31.6, and **§35.5**.

![Figure 1 — 4-Domain Consensus Gains](docs/preprint/figures/fig1_four_domains_consensus.png)
![Figure 2 — RISK §25 Cellular Diversity vs M=6 Control](docs/preprint/figures/fig2_risk25_diversity_vs_m6.png)
![Figure 3 — Initial Sentinel NF4 vs bf16 Calibration (Tahoe n=9; extended to n=95 in RISK §27)](docs/preprint/figures/fig3_nf4_vs_bf16_tahoe_n9.png)

---

## Detailed K562 Empirical Findings ($n = 61$ held-out targets; $n = 60$ with non-empty 3-cell consensus)

### 1. Predictive signal over the `mean-shift` baseline

| Metric / Evaluation | Result | Details | Reference |
| :--- | :---: | :--- | :--- |
| **Preregistered Pearson $\Delta$ margin** | **41 / 61 wins** | Median margin `+0.0144`, sign test `p = 0.0099`, Wilcoxon `p = 1.17e-5` (tope 400, `cero_por_lista`) | `RISK §9` |
| **Secondary metric: DEG $R^2$ ($k = 20$)** | **36 / 61 wins** | Absolute `log1p(12142)` profiles: model `0.8684` (IQR `0.1363`) vs `mean-shift` `0.8427` (IQR `0.1718`), Wilcoxon `p = 0.0303` | `RISK §15.2` |
| **Effect strength vs margin** | **Positive** | `Spearman(delta_l2, margin) = +0.2813`, permutation `p = 0.0305` ($n = 61$) — model performs *better* on stronger perturbations | `RISK §10.3` |
| **DepMap K562 essentiality (`ACH-000551`)** | **No confound** | DepMap 24Q4 (`n = 60` with 4 HGNC aliases): `Spearman = -0.1672`, `p = 0.2018`; essentiality does not explain losses | `PR #78`, `RISK §35.4` |

### 2. Precision, control cell context, and contract findings

| Finding | Measured Evidence | Reference |
| :--- | :--- | :--- |
| **NF4 (4-bit) vs `bf16` paired calibration** | No significant difference across 61 targets × 3 control cells: cell `q (BH) >= 0.615`, 3-cell mean `dif = +0.0010` (`p = 0.1378`), `Spearman = 0.8473`. A 12 GB consumer GPU (RTX 5070, NF4) matches an L4 (`bf16`) in this regime. | `RISK §15.4` |
| **Control cell (`cell_idx`) sensitivity** | Changing the control cell (`[0, 1, 2]`) significantly shifts *which* genes are named (`jaccard_topk` drops `0.336 → 0.260` in `bf16` and `0.338 → 0.255` in `NF4`, `q < 0.0001`), but **does not** shift the margin against `mean-shift` (`41/61`, `40/61`, `42/61` in `bf16`, `q >= 0.133`; `36/61`, `39/61`, `39/61` in `NF4`, `q = 0.960`). | `RISK §14, §15.1` |
| **Official `Source:` phrase check** | Comparing cell 0 under the official `Source:` phrase (`M = 4`) vs prior `holdout_k562_oficial` (`M = 6`): `diff_med = +0.0000`, `p = 0.7001`. | `RISK §15.3` |
| **HGNC alias audit in `PIE_splits` K562** | Out of 838 unique `unseen_pert` targets in K562, 817 match `kg_sentences.json` exactly and **21 / 21 missing targets are old HGNC symbols** present under their current approved symbols (11 aminoacyl-tRNA synthetases `*ARS → *ARS1`, 2 RNA Pol I subunits). | `shared_data/gene_sets/kg_sentences_k562_alias_audit.json` |
| **Repetition degeneration at `T = 0.7`** | Occurs natively in `bf16` as well as `NF4` (not a quantization artifact); `--batch` affects sampling because seeds are set per group. | `RISK §4, §13` |

### 3. Preregistered biological & heuristic readouts (on named genes / residual $\delta - \text{prior}$)

Because CellGemma names ~750 genes and assigns the global prior to the remaining ~17,500, downstream
variables are constructed on **named genes** or the **specific residual** ($\delta_{\text{model}} - \delta_{\text{mean-shift}}$):

| Preregistered Readout ($n = 60\text{–}61$) | Result | Verdict | Reference |
| :--- | :--- | :---: | :--- |
| **Mitochondrial module (`MT-*`) on residual** | `Spearman = +0.4774` (`q BH = 0.0004`); reduces absolute error vs `mean-shift` in `40/61` targets (`0.0604` vs `0.0671`, `q BH = 0.0140`) | **Passes** | `RISK §16` |
| **Hallmark ROS module (`antiox`) on residual** | `Spearman = +0.0807` (`q BH = 0.5369`); error `0.0087` vs `0.0090` (`q BH = 0.1690`) | **Null** | `RISK §16` |
| **Directional accuracy on `top50_named`** | **`72.00 %`** vs `68.00 %` (`mean-shift`), `36/61` wins, `q BH = 0.0003` (`all_named` residual sign accuracy: `52.64 %`, `39/61`, `q BH = 0.0019`) | **Passes** | `RISK §17` |
| **Multicell consensus filter (`cell_idx 0, 1, 2`)** | Genes named across all 3 control cells (`med = 125`) achieve **`69.47 %`** directional accuracy vs `62.26 %` for single-cell-only genes (`med = 302`): **`+5.22 pp`**, `44/60` wins, `p = 2.42e-5`; also beats `mean-shift` (`67.78 %`, `36/60`, `p = 0.0044`) | **Passes** | `RISK §18` |

---

## Scope & Limitations

- **Domain (`R2`):** Evaluated across **4 domains (`n = 229` evaluable / `230` total perturbations)** plus `A–C` `union80` expansions (`+155` new targets across HepG2/RPE1, non-random prefixes); primary human tissues require independent validation.
- **DepMap `ACH-002464` identity:** `ACH-002464` is `RPE1-SS6` (`CVCL_C8DS`, reversine-treated aneuploid derivative), not parental `hTERT-RPE1` (`CVCL_4388`), which is absent from DepMap (`RISK §35.4`).
- **DEG $R^2$ selection:** `K562_gwps_raw_bulk_01.h5ad` does not include `p_adj`, so top-20 DEGs are selected by `|y_true_abs - x_ctrl|` (declared substitution for Wilcoxon FDR < 0.05).
- **Precision separation:** `bf16` and `NF4` runs are kept in separate directories and never pooled in any test or BH-FDR family.
- **Open items:** see [`docs/preprint/MEDICIONES_PENDIENTES.md`](docs/preprint/MEDICIONES_PENDIENTES.md) (`HepG2`/`RPE1` `1×6` GPU controls, random-sample union batches, `tahoe_bf16` Level B / echo audits, `delta_l2` by DepMap stratum, plus `revision=` in `biolab/cellgemma.py`). `tahoe_bf16` (`§31`–`§32`) and `read_truth()` migration across 10 scripts are complete (`RISK §36`).

---

## Repository Structure & Reproducibility

- `biolab/`: core contract, decoder, recovery metrics, truth loader, degeneration filter, and module definitions.
- `scripts/`: reproducible CPU/GPU evaluation scripts (`confirm_truncation.py`, `margin_by_cell.py`, `cell_consistency.py`, `deg_r2.py`, `depmap_essentiality.py`, `effect_strength_margin.py`, `source_phrase_effect.py`, `nf4_vs_bf16_paired.py`, `precision_jaccard_paired.py`, `module_response_eval.py`, `named_genes_accuracy.py`, `multicell_consensus_filter.py`, `generate_tahoe_batch.py`, `eval_m6_vs_diversity.py`, `smiles_invariance_control.py`, `fdr_smiles_sections.py`, `decoder_floor_audit.py`, `invariant_echo_audit.py`, `audit_workflow.py`, `generate_preprint_figures.py`, `build_preprint_pdf.py`).
- `docs/AUDIT_WORKFLOW.md`: single-command precision-safe CPU audit workflow guide (`scripts/audit_workflow.py`).
- `shared_data/gene_sets/`: curated gene sets and official `PIE_splits` / `kg_sentences.json` alias audit.
- `docs/studio/`: standalone 13-language interactive **Virtual Cell Studio** ([`docs/studio/index.html`](docs/studio/index.html), GitHub Pages-ready via `.github/workflows/pages.yml`: `https://luisfelixglz-gitgud.github.io/cellular_study_v1/`).
- `RISK_ASSESSMENT_AND_MITIGATION.md`: complete preregistrations, statistical tables, SHA-256 manifest, and audit trail (§1–§35).

### Setup & Tests

```bash
uv sync --locked
uv run ruff check .
uv run pytest
```
