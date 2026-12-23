# Independent Multi-Tissue & Pharmacological Audit of CellGemma (`google/cellgemma-e4b`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25264111.svg)](https://doi.org/10.5281/zenodo.25264111)

Reproducible, preregistered evaluation of `google/cellgemma-e4b` across **4 biological domains
(`n = 229` official held-out perturbations)**: K562 leukemia (`n = 60`), HepG2 hepatoblastoma
(`n = 35`), non-transformed hTERT-RPE1 retina (`n = 39`), and Tahoe-100M A549 small-molecule
perturbations (`n = 95` unseen drugs at `5.0 µM`), plus paired `NF4` vs `bf16` sentinel audits.

All statistical tests are non-parametric (medians, IQR, paired Wilcoxon signed-rank, 5,000-resample
bootstrap 95 % CIs, Spearman with permutation p-values, Benjamini-Hochberg FDR). No synthetic
surrogates are used; missing values are reported as `None`/`NaN`, never `0.0`.

---

## 4-Domain Summary: 3-Cell Consensus Filter (`n = 229`, `TOPE = 400`, BH-FDR `m = 4`)

| Domain | Precision | `n` | `3c` vs `1c` (median, 95 % CI) | `p` / `q_BH` | `3c` vs `mean-shift` (median, 95 % CI) | `p` / `q_BH` | `NF4 vs bf16` (`sign_agr`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K562** (leukemia, CRISPRi) | `bf16` | 60 | `+5.22 pp` `[+2.14, +8.87]` (`44/60`) | `2.42e-5` / `4.84e-5` | `+1.11 pp` `[+0.00, +2.33]` (`36/60`) | `0.0044` / `0.0087` | `99.54 %` |
| **HepG2** (hepatoblastoma, CRISPRi) | `nf4` | 35 | `+5.85 pp` `[-0.51, +8.97]` (`22/35`) | `0.0503` / `0.0503` | `+0.00 pp` `[-0.57, +0.48]` (`17/35`) | `0.3286` / `0.3286` | `99.88 %` |
| **RPE1** (non-transformed retina, CRISPRi) | `nf4` | 39 | `+4.34 pp` `[+0.55, +8.09]` (`27/39`) | `0.0035` / `0.0047` | `+0.24 pp` `[+0.00, +1.27]` (`25/39`) | `0.0105` / `0.0140` | `100.00 %` |
| **Tahoe A549** (small molecules, `5 µM`) | `nf4` | 95 | **`+9.41 pp`** `[+5.88, +12.42]` (`73/95`) | `2.01e-7` / `8.05e-7` | **`+1.69 pp`** `[+0.64, +3.18]` (`60/95`) | `0.0014` / `0.0055` | `n = 95` (`RISK §27`) |

- **Preregistered Tahoe verdict (`RISK §22.4`):** **`FALSA`** (`+9.41 pp > +5.22 pp`), refuting the
  trivial discard-fraction hypothesis and confirming that 3-cell consensus isolates reproducible
  pharmacological signal across cell states.
- **Preregistered v1.1 `M = 6` control (`RISK §25`, `scripts/eval_m6_vs_diversity.py`, `n = 94`):**
  **`DIVERSIDAD_CELULAR_CONFIRMADA`** — at identical sample size (`M = 6`), `3 cells × 2 replicates`
  beats `1 cell × 6 replicates` (`+1.26 pp`, 95 % CI `[+0.39, +2.41]`, `57/94`, **`p = 0.0223`**).
  Moreover, `3×2` beats `mean-shift` (`+1.68 pp`, `59/94`, **`p = 0.0021`**) whereas `1×6` does not
  (`+0.52 pp`, `50/94`, `p = 0.2152`, NS).
  *Caveat:* the preregistered `§3.10` diff-in-diff control `(3×2 − mean-shift) − (1×6 − mean-shift)` remains pending (`docs/preprint/MEDICIONES_PENDIENTES.md`).
- **Full `95/95` paired Tahoe `bf16` vs `NF4` sweep (`RISK §27`, v1.2):** 3-cell consensus holds in
  full `bf16` (`+6.03 pp`, `64/94`, **`p = 2.00e-6`**, verdict `FALSA`); `precision_jaccard_paired.py`
  reproduces Lee (2026) at scale (`inter = 0.4898` vs `0.5625 / 0.5569`, **`q = 6.12e-7 / 2.43e-5`**);
  and against wet-lab truth, raw `1c` ties (`p = 0.0651`, NS) while under 3-cell consensus `NF4`
  outperforms `bf16` (`74.70 %` vs `72.30 %`, **`+2.22 pp`**, `66/95`, **`p = 3.95e-6`**).
- **Full `95/95` RDKit canonical SMILES sweep (`RISK §28–§29`, `scripts/smiles_invariance_control.py`,
  HF #35, v1.3):** converting `Tahoe-100M` Kekulized SMILES to RDKit aromatic `canonical` SMILES
  across **all 95 drugs** boosts self-consistency (`intra_bf16`: `0.5625 → 0.6627`, `inter`:
  `0.4898 → 0.6139`) and raises 3-cell consensus accuracy to **`84.96 %`** in `bf16` (`+5.38 pp`
  vs Kekulized, `72/95`, **`p = 4.39e-7`**; beating `mean-shift` `71/95`, **`p = 1.02e-7`**) and
  **`86.14 %`** in `NF4` (`+7.30 pp` vs Kekulized, `64/95`, **`p = 3.48e-6`**; beating `mean-shift`
  `77/95`, **`p = 3.69e-12`**). See **`RISK §30`** for BH-FDR (`q_BH`) corrections across `§28–§29`.
- **Additional audits (`RISK §31–§32`):** **`RISK §31`** records the `SUELO_DESCARTADO` finding;
  **`RISK §32`** defines the preregistered invariant-echo audit (`scripts/invariant_echo_audit.py`,
  execution pending across the 4 domains).
- **Cryptographic provenance:** full SHA-256 manifest in `RISK_ASSESSMENT_AND_MITIGATION.md` §24.4, §25.3, and §26–§29.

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
| **DepMap K562 essentiality (`ACH-000551`)** | **No confound** | DepMap 24Q4 (`n = 60` with 4 HGNC aliases): `Spearman = -0.1672`, `p = 0.2018`; essentiality does not explain losses | `PR #78` |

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
| **Multicell consensus filter (`cell_idx 0, 1, 2`)** | Genes named across all 3 control cells (`med = 125`) achieve **`69.47 %`** directional accuracy vs `62.26 %` for single-cell-only genes (`med = 302`): **`+5.22 pp`**, `44/60` wins, `p < 0.0001`; also beats `mean-shift` (`67.78 %`, `36/60`, `p = 0.0044`) | **Passes** | `RISK §18` |

---

## Scope & Limitations

- **Domain (`R2`):** Validated across **4 domains (`n = 229` official perturbations)**: K562, HepG2, hTERT-RPE1, and Tahoe-100M A549; primary human tissues require independent validation.
- **DEG $R^2$ selection:** `K562_gwps_raw_bulk_01.h5ad` does not include `p_adj`, so top-20 DEGs are selected by `|y_true_abs - x_ctrl|` (declared substitution for Wilcoxon FDR < 0.05).
- **Precision separation:** `bf16` and `NF4` runs are kept in separate directories and never mixed.

---

## Repository Structure & Reproducibility

- `biolab/`: core contract, decoder, recovery metrics, truth loader, degeneration filter, and module definitions.
- `scripts/`: reproducible CPU/GPU evaluation scripts (`confirm_truncation.py`, `margin_by_cell.py`, `cell_consistency.py`, `deg_r2.py`, `depmap_essentiality.py`, `effect_strength_margin.py`, `source_phrase_effect.py`, `nf4_vs_bf16_paired.py`, `precision_jaccard_paired.py`, `module_response_eval.py`, `named_genes_accuracy.py`, `multicell_consensus_filter.py`, `generate_tahoe_batch.py`, `eval_m6_vs_diversity.py`, `smiles_invariance_control.py`, `generate_preprint_figures.py`, `build_preprint_pdf.py`).
- `shared_data/gene_sets/`: curated gene sets and official `PIE_splits` / `kg_sentences.json` alias audit.
- `docs/studio/`: standalone 13-language interactive Virtual Cell Studio ([`docs/studio/index.html`](docs/studio/index.html), GitHub Pages-ready via `.github/workflows/pages.yml`).
- `RISK_ASSESSMENT_AND_MITIGATION.md`: complete preregistrations, statistical tables, SHA-256 manifest, and audit trail (§1–§32).

### Setup & Tests

```bash
uv sync --locked
uv run ruff check .
uv run pytest
```
