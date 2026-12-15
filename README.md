# Independent Empirical Evaluation of CellGemma (`google/cellgemma-e4b`) in K562

Reproducible, preregistered evaluation of `google/cellgemma-e4b` on held-out single-gene CRISPRi
perturbations in K562 (`arcinstitute/PIE_splits`, `replogle_wdataset/unseen_pert`, evaluated
against Replogle 2022 pseudobulk `K562_gwps_raw_bulk_01.h5ad`, Figshare 20029387).

All statistical tests are non-parametric (medians, IQR, paired Wilcoxon signed-rank, Spearman
with permutation p-values, Benjamini-Hochberg FDR). No synthetic surrogates are used; missing
values are reported as `None`/`NaN`, never `0.0`.

---

## Key Empirical Findings ($n = 61$ held-out K562 targets)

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

- **Domain (`R2`):** All results are validated in **K562** only; other cell lines require independent validation.
- **DEG $R^2$ selection:** `K562_gwps_raw_bulk_01.h5ad` does not include `p_adj`, so top-20 DEGs are selected by `|y_true_abs - x_ctrl|` (declared substitution for Wilcoxon FDR < 0.05).
- **Precision separation:** `bf16` and `NF4` runs are kept in separate directories and never mixed.

---

## Repository Structure & Reproducibility

- `biolab/`: core contract, decoder, recovery metrics, truth loader, degeneration filter, and module definitions.
- `scripts/`: reproducible CPU/GPU evaluation scripts (`confirm_truncation.py`, `margin_by_cell.py`, `cell_consistency.py`, `deg_r2.py`, `depmap_essentiality.py`, `effect_strength_margin.py`, `source_phrase_effect.py`, `nf4_vs_bf16_paired.py`, `module_response_eval.py`, `named_genes_accuracy.py`, `multicell_consensus_filter.py`).
- `shared_data/gene_sets/`: curated gene sets and official `PIE_splits` / `kg_sentences.json` alias audit.
- `RISK_ASSESSMENT_AND_MITIGATION.md`: complete preregistrations, statistical tables, and audit trail (§1–§18).

### Setup & Tests

```bash
uv sync --locked
uv run ruff check .
uv run pytest
```
