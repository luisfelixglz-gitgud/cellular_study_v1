# Named-gene consensus across control cells improves directional accuracy over single-cell lists without ruling out a broad-list echo: an independent audit of CellGemma

**Preprint v1.5 (2026-12-29) — Zenodo concept DOI: `https://doi.org/10.5281/zenodo.25264110`
(versioned records: v1.0 `10.5281/zenodo.25264111`, v1.1 `10.5281/zenodo.25292964`). Code, commit
lineage, SHA-256 provenance manifests, and preregistrations are centralized in Section 6 (Data and
Code Availability).**

Author: Luis Fernando Felix Gonzalez (ORCID: `0009-0009-3354-2248`).
Repository: `https://github.com/luisfelixglz-gitgud/cellular_study_v1`. `DATASET_VERSION = 3.2.0`
(`biolab/dataset.py`).

---

## Abstract

Virtual-cell models are scored by whole-profile correlations, yet users act on named gene lists. I
report an independent, preregistered audit of CellGemma (`google/cellgemma-e4b` with per-dataset
`ExpressionDecoder`) across four held-out domains: K562 (n=61 total; n=60 paired after CDC6 had zero
single-cell-only genes), HepG2 (n=35), hTERT-RPE1 (n=39), and Tahoe-100M A549 (n=95 unseen drugs at
5.0 μM, 24 h 3D spheroid villages, DMSO vehicle; n=94 paired in M=6 after Daidzin yielded 5/6 usable
replicates). On the CRISPRi primary endpoint (exact two-sided binomial sign test on condition-level
Pearson Δ versus mean-shift, precision-separated FDR), K562 bf16 passes (m=1: 41/61, median +0.0144,
p=0.0099), whereas in NF4 (m=2) HepG2 fails multiplicity (24/35, +0.0109, sign p=0.0410,
q<sub>BH</sub>=0.0819; paired Wilcoxon p=0.0015) and RPE1 fails with inverted sign (16/39, −0.0158,
p=0.3368, q<sub>BH</sub>=0.3368), diverging eightfold from Table A.5/A.9 k=3 micro-pseudobulk means
in K562 and HepG2.

Changing the prompt control cell shifts named lists (top-K Jaccard 0.336 vs 0.260 in bf16; 0.338 vs
0.255 in NF4; both Mann-Whitney q<0.0001). Three-cell consensus raises directional accuracy over
single-cell lists in K562 (bf16: +5.22 pp, q<sub>BH</sub>=4.84×10⁻⁵; 125 vs 302 retained genes),
Tahoe (NF4: +9.41 pp, q<sub>BH</sub>=8.05×10⁻⁷; matched 3×2 vs 1×6 difference-in-differences
+1.75 pp, n=94, exact Wilcoxon p=1.93×10⁻⁴), and non-random alphabetical A–C NF4 expansions
(union80, n=80: HepG2 +6.42 pp, RPE1 +8.58 pp). However, consensus does not rule out a broad-list
pan-perturbation echo: excluding top-1,000 frequent genes yields an echo in Tahoe bf16 (ratio
0.118), partial echo in Tahoe NF4 (ratio 0.648, q<sub>activas</sub>=0.2401), and indeterminate short
lists in K562, HepG2, and RPE1. It also shows no significant gain over mean-shift on RPE1 union80
(+0.00 pp, Wilcoxon p=0.5559) or overlap-excluded HepG2 (+0.23 pp, p=0.0815). Decoder
zero-expression clipping does not explain RPE1 (all ten ρ>0). RDKit canonical SMILES raise Tahoe
consensus accuracy (84.96% bf16, 86.14% NF4). I release code, preregistrations, failure modes, and
SHA-256 provenance records.

---

## 1. Introduction

Virtual-cell models predict transcriptional responses to perturbations that were not in their
training data. CellGemma is a two-stage system: a Gemma-family language model emits a ranked,
signed list of gene symbols, and a small per-dataset `ExpressionDecoder` maps sign, rank, and list
length into a per-gene log-fold change, assigning the training-set mean shift to every gene the
model did not name `[paper M.1.3]`. The published benchmark for the cell "unseen perturbation in a
seen cell line" reports, as a **mean (± s.e.m.) over `k = 3` balanced PCA micro-pseudobulks**
`[paper M.2.2, Table M.4, Table A.5, Table A.9]`, Pearson Δ margins over the population mean-shift
prior of **+0.116** in K562 (`0.453 − 0.337`), **+0.088** in HepG2 (`0.569 − 0.481`), and **+0.048**
in RPE1 (`0.605 − 0.557`). Because my audit evaluates a single condition-level bulk or pseudobulk
profile per perturbation and summarizes paired margins by **median** rather than mean, I do not
treat those numbers as directly identical estimands.

Four recent preprints frame how such numbers should be read.

Lee (2026) reports that, for a generative perturbation model, changing numerical precision leaves
rank correlation above 0.94 in every input cell while the named gene set changes, with Jaccard
agreement near 0.30 on motor-neuron inputs and 0.52 on K562 inputs; the author concludes that rank
correlation conceals the numerical instability of the lists users actually act on
(`doi:10.64898/2026.12.05.771555`, v2, posted 2026-12-10).

Pham The Lam et al. (2026) — Pham The Lam, Nguyen Dinh Ky, Dang Dinh Phuc Duy, Nguyen Dang Linh
Chi, and Pham Cam Phuong (Hanoi Medical University and Bach Mai Hospital; **not** Michele Ronco,
whose unsourced public commentary on decoder clipping carries no preprint or DOI) — report a
preregistered out-of-distribution audit of CellGemma across five human cohorts (225,517 cells, 63
units). They find that the Stage-2 decoders improve on Stage-1 tokens (+0.0392 Spearman r,
FDR = 0.0010) yet that CellGemma trails a population mean-shift prior by −0.1435 and an
Ensembl-mapped Geneformer by −0.1540 (both FDR < 0.0001), with low internal self-consistency
(Jaccard = 0.1121) and gene-permutation collapse; uncertainty-gated calibration helps, while static
gene-list attenuation does not generalize to held-out vital-organ genes
(`doi:10.64898/2026.12.06.771668`, v2, posted 2026-12-14).

Dong et al. (2026) ask whether apparent chemical-perturbation signal reflects a fixed
pan-perturbation output set rather than input-specific prediction: on the chemical arm of CellGemma
they report that a median of 58% of predicted downregulated genes (76% under a second decoder) fall
inside a fixed set of 1,000 genes regardless of input, against a random baseline of 5.1%
(`doi:10.64898/2026.12.07.771870`, v1, posted 2026-12-09).

Chai & Karniadakis (2026) examine prompt coverage, specificity, and inference cost of CellGemma:
they find that 84 of 135 clinical-panel genes are absent from the top-1,000 prompt context, that
knockdown self-listing tracks baseline expression rather than prompt presence, and that decoding
costs 44.95 ms per step on an H100 (106.6 s for K562, 410.5 s for healthy liver macrophages;
`doi:10.64898/2026.12.11.773294`, v1, posted 2026-12-14).

Together, these reports bracket the question I address. Pham The Lam et al. measure CellGemma far
outside its training distribution and find it losing to the prior. The published benchmark measures
it inside its own split using `k = 3` micro-pseudobulk means and reports positive margins in all
three CRISPRi lines. My audit sits in the second regime — the authors' own held-out split and
truth datasets — and asks a narrower question: does the model beat the prior at all under
condition-level medians, by how much, which part of its output carries the signal, and do proposed
failure mechanisms (decoder zero-floor clipping or an input-invariant gene echo) explain the
observed pattern. I did not attempt to reproduce the published benchmark, and I do not.

My contribution is threefold and deliberately modest:

1. An independent, preregistered margin against the mean-shift prior on the official held-out
   split across four biological domains (K562, HepG2, hTERT-RPE1, and Tahoe-100M A549), including
   precision-separated Benjamini-Hochberg multiplicity correction on the CRISPRi primary endpoint,
   full `bf16` batches for HepG2 and RPE1, and `n = 80` `NF4` expansions (`union80`, with non-random
   sampling caveats and failure modes reported alongside the wins).
2. An independent measurement of named-list instability on a second axis — the identity of the
   control cell in the prompt — in two numerical precisions and four biological domains. This
   **confirms** the phenomenon Lee (2026) reports; it does not resolve it.
3. A control-cell consensus filter whose benefit, gene-coverage cost, matched-budget diversity
   control (including paired difference-in-differences), SMILES representation dependence, and
   mechanistic audits (`RISK §31` decoder zero-floor and `RISK §32` invariant-echo tests) are all
   reported plainly — including the finding that a broad-list echo is not ruled out.

---

## 2. Methods

### 2.1 Model and inference contract

`google/cellgemma-e4b` with the per-dataset `ExpressionDecoder` (`biolab/cellgemma.py`).
Sampling is stochastic at T = 0.7 `[paper M.1.2, M.4.1]`; the technical report specifies no top-p,
top-k, seed, or repetition penalty, and I add none. Generation is never greedy. Each replicate is
a fresh stochastic sample; a row of the dataset is admissible as clean only if its sampling comes
from real stochastic inference with at least `MIN_SAMPLES_CLEAN` replicates
(`biolab/dataset.py`), never from synthetic noise or Monte Carlo over a deterministic formula.
Requesting scientific mode without a GPU, weights, or `torch` raises `InferenceUnavailable` rather
than falling back to a surrogate.

The prompt carries a `Source:` line listing the top `SOURCE_TOP_K = 1000` expressed genes of one
control cell, taken verbatim from the `prompt_sentence` field published with the control-cell
sample (`source_sentence = "oficial_si_existe"` — use the official published sentence whenever
available), and a `Mean Global prediction:` line computed from the per-cell-line prior.
Reconstructing the `Source:` line from the expression vector reproduced the published line for 0
of 100 cells, because the cut at 1,000 genes falls inside a block of equal-expression values whose
order is not a function of `(expression, index)` in the published file; 16 of 1,000 genes differed.
I therefore consume the published sentence as contract data rather than inferring it (`RISK §12`).
The effect of this correction on the K562 margin was measured and is non-significant at matched
replicate count (median paired difference +0.0000, Wilcoxon signed-rank p = 0.7001; `RISK §15.3`).

### 2.2 Precisions, and the rule that keeps them apart

Two numerical precisions were run: `bfloat16` (`bf16`) on a cloud L4, and `NF4` (double
quantization, `bfloat16` compute; `biolab/inference.py`) on a local RTX 5070 with 12 GB. **Results
from different precisions are never written to the same run directory, never merged into the same
JSON report, never pooled in the same BH-FDR family, and never averaged.** Every batch quoted below
is identified by its precision, and the only precision-to-precision comparisons in this manuscript
are the explicitly paired calibrations of §3.5, §3.11, and §3.12/§3.13 cross-batch reporting (where
`bf16` and `NF4` remain in separate tables and separate FDR families; `RISK §5.1, §30, §33, §35,
§36`). This is an invariant of the project, not a presentational choice.

### 2.3 Target selection and held-out split

Targets come from Arc's `PIE_splits`, `replogle_wdataset/unseen_pert` (CRISPRi) and
`tahoe_wdataset/unseen_pert` (small molecules), which correspond to the published "unseen
perturbation in a seen cell line" cell `[paper Table M.2, cell 3]`. In `replogle_wdataset`, the
subdirectory names the cell line **held out** from the fold, so the targets for line *X* are the
union of the test lists of the other lines' folds.

- **K562**: fold union 838 genes, 768 with measurable effect in the truth source, from which
  **61** were drawn at random with seed 20261213, fixed in writing before generation (`RISK §8`).
  Four HGNC aliases were audited and resolved (`CD3EAP → POLR1G`, `FGFR1OP → CEP43`,
  `VARS → VARS1`, `WDR61 → SKIC8`).
- **HepG2 (`inter35`)**: fold union 822 genes, three-fold intersection 36; **35** targets evaluated
  (`LARS` excluded as an old HGNC alias absent from `kg_sentences.json`, `RISK §23.1`).
- **hTERT-RPE1 (`inter39`)**: fold union 967 genes, three-fold intersection **39** targets
  evaluated (`RISK §23.2`).
- **Tahoe-100M A549**: **95** unseen small-molecule drugs at **5.0 μM** in lung adenocarcinoma
  `A549` (`tahoe.CVCL_0023`), taken from `pie_splits_tahoe_a549_unseen_pert.json` (`RISK §22 &
  §24`). In the source Tahoe-100M assay (Zhang et al. 2025, `doi:10.1101/2025.02.20.639398v3`),
  50 cancer cell lines are pooled together as **3D suspension spheroids ("cell villages") on the
  Mosaic platform**, treated for **24 h** with compounds or **in-plate `DMSO` vehicle controls**,
  dissociated, profiled by Parse GigaLab combinatorial scRNA-seq, and demultiplexed by SNP identity.
- **Expansion batches `union80` (`NF4`-only, non-random `A–C` alphabetical prefixes; `RISK §33.2`):**
  to test whether small intersection sizes (`n = 35/39`) drove HepG2/RPE1 behavior, I evaluated the
  first 80 alphabetically ordered genes of each fold union in **`NF4` only**: **HepG2 `union80`**
  (`AATF → CDC123`, `n = 80`, overlapping `inter35` on **4** targets: `ACTR8`, `ASF1B`, `CCDC115`,
  `CCDC174`; `76` new) and **RPE1 `union80`** (`AASDHPPT → CCDC115`, `n = 80`, complete `80/80`
  archive, overlapping `inter39` on **1** target: `CCDC115`; `79` new). Because these are
  **deterministic alphabetical `A–C` prefixes, NOT random draws**, they must not be extrapolated as
  unbiased estimates of the full 822-gene or 967-gene unions.

Crucially, K562 used a *random draw from an effect-filtered pool*, HepG2/RPE1 `inter` used the
*deterministic three-fold intersection*, HepG2/RPE1 `union80` used *deterministic alphabetical `A–C`
prefixes (`NF4` only)*, and Tahoe-100M A549 evaluated all 95 unseen small molecules in the split.
The multi-domain result is therefore a replication of the *test* across tissues and modalities, not
of a single uniform *sampling procedure*.

### 2.4 Control cells, replicates, stopping rates, and the 3 × 2 design

Six replicates per target are distributed over three control cells, two replicates per cell, with
the assignment `cells[seed mod n_cells]` so that a seed resumed after a disconnection falls in the
same cell. Three cells with two replicates each yield 3 within-cell and 12 between-cell pairs per
target; six cells with one replicate each would yield no within-cell pair and the two variance
terms could not be separated (`RISK §11.1`). The K562 reference batch (`holdout_k562_oficial`,
`bf16`) predates this design and uses a **single fixed control cell with six replicates**; the
3 × 2 design was run as a separate batch (`holdout_k562_cellidx`, `4 + 2 + 2 = 8` replicates/target
after the `RISK §13.5` repair, with the primary reading balanced to the first two usable replicates
per cell, `3 × 2 = 6`) in both precisions, and the two are not merged.

Complete `3 × 2` (`6/6` usable replicates per target) batches cover **HepG2 `inter35 bf16`**
(`n = 35`), **RPE1 `inter39 bf16`** (`n = 39`), **HepG2 `union80 NF4`** (`n = 80`), and **RPE1
`union80 NF4`** (`n = 80`, superseding an earlier partial `67/80` archive, `RISK §33.2 & §35.5`).
To separate control-cell diversity from sample-size variance reduction at matched compute (`M = 6`),
I ran a preregistered single-cell control in Tahoe A549 (`holdout_tahoe_a549_cell0_m6_nf4`,
`cell_idx = 0`, 6 replicates per drug). Both `3 × 2` and `1 × 6` Tahoe `NF4` directories hold
`94 × 6 + 1 × 5` usable replicates, leaving **`n = 94` strictly balanced drugs** after excluding
`DAIDZIN` (in `Daidzin_5.0uM.json`, `1 × 6` produced `5` usable and `7` zero-gene unusable
replicates in `12` attempts; `3 × 2` produced `5` usable `[2, 2, 1]` and `18` unusable replicates
in `23` attempts; `RISK §25, §34, §38.2`). Matched `1 × 6` single-cell controls remain absent for
HepG2 and RPE1 (Limitation 21).

**Measured stopping-reason rates (`RISK §38.3`).** `scripts/generate_holdout_batch.py` records the
stopping reason for every CRISPRi generation: normal end-of-sequence (`eos`), early density stop
(`density`, code enum `cortada-densidad`), or hitting the 1,000-gene cap (`gene_cap`, code enum
`tope-genes`):

| CRISPRi batch | Precision | Targets | Replicates measured | `eos` | `density` | `gene_cap` (1,000) |
|---|---|---:|---|---:|---:|---:|
| `holdout_k562_oficial` (`1 × 6`) | `bf16` | 61 | 366 usable (366 tot.) | 146 (39.89%) | 131 (35.79%) | 89 (24.32%) |
| `holdout_k562_cellidx` (`3 × 2`) | `bf16` | 61 | 366 bal. (488 tot.*) | 146 (39.89%) | 124 (33.88%) | 96 (26.23%) |
| `holdout_hepg2_cellidx_bf16` (`inter35`) | `bf16` | 35 | 210 usable (210 tot.) | 28 (13.33%) | 174 (82.86%) | 8 (3.81%) |
| `holdout_rpe1_cellidx_bf16` (`inter39`) | `bf16` | 39 | 234 usable (234 tot.) | 47 (20.09%) | 167 (71.37%) | 20 (8.55%) |
| `holdout_hepg2_cellidx_nf4` (`inter35`) | `NF4` | 35 | 210 bal. (213 tot.†) | 19 (9.05%) | 189 (90.00%) | 2 (0.95%) |
| `holdout_rpe1_cellidx_nf4` (`inter39`) | `NF4` | 39 | 234 usable (234 tot.) | 31 (13.25%) | 198 (84.62%) | 5 (2.14%) |
| `holdout_hepg2_union80_nf4` (`A–C`) | `NF4` | 80 | 480 bal. (485 tot.‡) | 44 (9.17%) | 430 (89.58%) | 6 (1.25%) |
| `holdout_rpe1_union80_nf4` (`A–C`) | `NF4` | 80 | 480 usable (480 tot.) | 65 (13.54%) | 414 (86.25%) | 1 (0.21%) |

*\*Across all 488 total replicates (`4+2+2`) in `k562_cellidx_bf16`: `eos = 195` (39.96%), `density = 165` (33.81%), `gene_cap = 128` (26.23%). †`hepg2_inter35_nf4` total (213, incl. 3 unusable): `eos = 20`, `density = 190`, `gene_cap = 3`. ‡`hepg2_union80_nf4` total (485, incl. 5 unusable): `eos = 44`, `density = 433`, `gene_cap = 8`. `holdout_k562_cellidx_nf4` raw JSONs reside only on the owner's workstation (`BLOQUEADO_ARCHIVO_AUSENTE`). **Tahoe schema disclosure:** `scripts/generate_tahoe_batch.py` did **not** serialize `stop_reason`; measured usable/attempt fractions are `tahoe_kek_bf16` 570/570, `tahoe_kek_nf4` 569/597, `tahoe_1x6_nf4` 569/579, `tahoe_can_bf16` 570/570, and `tahoe_can_nf4` 570/571.*

A first run of the K562 3 × 2 design silently produced a `4 + 2 + 0` split, because the stopping
condition counted usable replicates globally rather than per cell; cell 2 was empty in all 61
targets, deterministically. The bug, the diagnosis, and the per-cell quota that fixes it are
documented in `RISK §13.5`. All 3 × 2 results below come from the repaired batches, restricted to
the **first two usable replicates of each cell in seed order**, fixed before any margin was
inspected. Cross-precision audits (`n = 5` sentinels extended to full `n = 35` HepG2 and `n = 39`
RPE1 `bf16` vs `NF4`; `n = 9` Tahoe sentinels extended to `95/95` paired `bf16`, `RISK §26–§27,
§33.1, §37`) plus a preregistered SMILES invariance control (`n = 10` Tahoe drugs across `original`,
RDKit `canonical`, and RDKit `randomized` SMILES in both precisions, `RISK §28`, extended to
`n = 95` RDKit `canonical`, `RISK §29–§30`) verified deterministic seed resumption, precision
sensitivity, and representation dependence.

### 2.5 Truth, scoring, statistics, and terminology glossary

Ground truth for CRISPRi is pseudobulk per target, normalized to a 12,142-count library and natural
`log1p`, with the control taken as the mean of the non-targeting pseudobulks `[paper M.2.2,
M.3.3.2]`: `K562_gwps_raw_bulk_01.h5ad` (Replogle 2022), `nadig24_hepg2_preprocessed.h5ad` (8,802
shared genes), and `replogle22_rpe1_preprocessed.h5ad` (8,072 shared genes). Ground truth for
Tahoe-100M A549 is pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`, 3,179,153
rows from shards `00000–00020`, `missing_truth = 0`, `NaN = 0`). The CRISPRi truth sources are
**not built with the same operator**, and this bounds what can be compared.
`K562_gwps_raw_bulk_01.h5ad` holds one row per perturbation whose values are mean counts per cell,
so a condition's profile is the *log of a mean*. The HepG2 and RPE1 files are single-cell AnnData
already normalized and in `log1p`, whose native aggregation is a *mean of logs*; the two operators
differ by Jensen's inequality (on cells of 0, 4, and 2 in `log1p`, the mean gives 2.00 and the log
of the mean 3.04). The single-cell files can be brought close to the K562 construction without raw
counts, since `expm1` inverts `log1p` exactly (`biolab/truth_bulk.py`, `pseudobulk="log_of_mean"`);
the reverse is impossible, because the K562 file is already averaged and its cells cannot be
recovered. I write **approximately harmonized** and not *harmonized*, deliberately: the equality
needs two assumptions, that `X` is `log1p` of depth-normalized counts with no further rescaling or
variable-gene selection, and that the depth matches K562's 12,142. These files publish no depth,
so `log_of_mean` reproduces the K562 construction **up to an unknown scale factor**, which `log1p`
being non-linear does not cancel in the delta (`biolab.truth_bulk.profundidad_implicita` tests both
assumptions directly on the file). Accordingly, I do not claim cross-tissue harmonization and
restrict cross-domain comparisons to sign and within-tissue model-versus-prior contrasts.

Named lists are truncated at 400 genes with the `cero_por_lista` rank convention (zero-based gene
position within each replicate list, deduplicated keeping first occurrence via
`cellgemma.dedupe_keep_first`), both constants fixed before generation (`RISK §7.2`). A truncation
sweep subsequently falsified the hypothesis that this cap drives the result: the median margin is
monotone increasing with list length and the uncapped setting is equal or better (`RISK §10.1`).
The cap is retained for comparability with the preregistered test, and confers no advantage.

Statistics are non-parametric throughout: medians and interquartile ranges (`IQR`, `[Q25, Q75]`);
two-sided exact binomial sign test as the preregistered primary for CRISPRi Pearson Δ margins
(precision-separated Benjamini-Hochberg in §3.1: `K562 bf16` `m = 1`, `HepG2/RPE1 NF4` `m = 2`);
Wilcoxon signed-rank
(`biolab.recovery.wilcoxon_signed_rank`, reporting exact vs asymptotic normal method explicitly)
and Mann-Whitney U as secondary; Benjamini-Hochberg FDR (`biolab/analytics.py:bh_fdr`, written
q<sub>BH</sub>) over the real family of tests inside each precision and section; Spearman rank
correlation for monotone association, with permutation p-values (10,000 shuffles, seed 0) where the
null is not analytic. **No formal Two One-Sided Tests (`TOST`) equivalence test is run anywhere in
this manuscript;** non-significant differences are reported as "no statistically significant
difference detected" alongside `IQR` and bootstrap CI where available, never as "equivalence".
Missing values are `None`/`NaN` and never an invented `0.0` or `1.0`.

**Software environment.** The Linux CPU audit environment runs Python 3.12.16 with `numpy 2.5.5`,
`scipy 1.18.1`, `pandas 3.1.2`, `pyarrow 26.0.1`, `anndata 0.13.5`, and `h5py 3.16.0` (matching
`uv.lock`). `torch 2.15.0+cpu` was installed separately in the Linux audit `.venv` — it is **not**
declared in `pyproject.toml` or `uv.lock` (the GPU/PyTorch stack lives in `requirements-gpu.txt`; a
clean `uv sync --locked` environment skips the 3 `torch`-gated tests). `RDKit` is declared in the
PEP 735 `chem` dependency-group (`pyproject.toml`: `[dependency-groups] chem = ["rdkit>=2024.3"]`,
pinned at **`2026.9.3`** in `uv.lock`, Zenodo record `24569577`; install with `uv sync --group
chem`, not `pip install .[chem]`) and is **not installed** in the Linux CPU audit `.venv`
(Limitation 22). Figures are rendered with Matplotlib (`Agg`) via
`scripts/generate_preprint_figures.py`.

**Glossary of internal JSON metrics and verdict enums (kept verbatim in code/JSON references):**

| Code token / metric | Plain-English definition |
|---|---|
| `ratio` | Out-of-sample retained-gain ratio `gain_excl / gain_original`, averaged across hash-split halves `0→1` and `1→0` (`scripts/invariant_echo_audit.py:434`); values `≤ 1/3` fail Criterion 2. |
| `q_activas` (`q_bh_activas`) | BH-FDR q-value over the `m = 3` **active** out-of-sample Wilcoxon tests (`gain_sin_inv`, `flip_c3`, `flip_top`), taking `max(p_{0→1}, p_{1→0})` per test and excluding suspended Criterion 1 (`RISK §32.5`). |
| `CONSENSO_INDEPENDIENTE` | Consensus gain persists after excluding the invariant gene set (`ratio > 1/3`, active criteria passed). |
| `CONSENSO_ES_ECO` | Consensus gain collapses after excluding the invariant gene set (`ratio ≤ 1/3`; broad-list echo supported). |
| `CONSENSO_PARCIALMENTE_ECO` | Mixed out-of-sample echo result (gain partially attenuated; `C2` indeterminate or `C4` failed). |
| `INDETERMINADO_LISTA_CORTA` | Non-evaluable echo test because fewer than 15 non-invariant consensus genes remain for too many targets. |
| `INDETERMINADO` / `SIN_DATOS` | Inconclusive verdict or failed admission gate (raw half-split gain indistinguishable from zero, `p_gain ≥ 0.05`). |
| `NO_EVALUABLE` | Criterion cannot be scored due to insufficient residual gene count. |
| `SUELO_DESCARTADO` / `SUELO_CONTRIBUYE` | Decoder zero-expression floor falsified (`C1 = NO ∧ C4 = NO`) vs contributing (`C3 = SI` under §31.3 prose). |
| `FALSA` | Preregistered Tahoe `RISK §22` discard-fraction hypothesis falsified (`+9.41 pp > +5.22 pp`). |
| `DIVERSIDAD_CELULAR_CONFIRMADA` | Preregistered Tahoe `M = 6` control confirmed (`3 × 2` beats `1 × 6` by `> +1.0 pp`, `p < 0.05`). |
| `oficial_si_existe` / `cero_por_lista` | Prompt contract (use official `prompt_sentence` if present) / zero-based per-list rank convention. |
| `cortada-densidad` / `tope-genes` | Generation stopped early by low gene-token density / stopped at the 1,000-gene cap. |

---

## 3. Results

### 3.1 Primary CRISPRi endpoint (precision-separated FDR) and comparison with CellGemma `Table A.5` / `Table A.9`

Batch `holdout_k562_oficial`, `bf16`, single control cell, six replicates, 61/61 targets and
366/366 usable replicates. The preregistered primary endpoint — two-sided exact binomial sign test
on the paired Pearson Δ margin against the cell-line mean-shift, threshold 39 wins, α = 0.05 —
gives **41/61 wins, p = 0.0099** (unadjusted single-test `bf16` family, `m = 1`), median paired
margin **+0.0144** (`+0.01443` unrounded; `[−0.0021, +0.0311]`, IQR `0.0332`), exact Wilcoxon
signed-rank **p = 1.169 × 10⁻⁵** (`W = 360.0`; `RISK §9.2, §38.1`). The secondary endpoint, DEG R²
at `k = 20` on absolute profiles, gives 36/61 wins and Wilcoxon signed-rank p = 0.0303, with a
median margin of +0.0061 against a published difference of +0.024 `[paper Table M.2, cell 3]`
(`RISK §15.2`).

**Comparison across all three CRISPRi lines against CellGemma `Table A.5` / `Table A.9`
(precision-separated FDR families per `RISK §5.1`: `K562 bf16` `m = 1`, `HepG2 + RPE1 NF4` `m = 2`;
`RISK §38.1`):** CellGemma reports *means (± s.e.m.)* over `k = 3` balanced PCA micro-pseudobulks
`[paper M.2.2, Table M.4]`, whereas I evaluate a single condition-level bulk or pseudobulk profile
per target and report *medians*. Because `out/confirmacion_{hepg2,rpe1}_bf16.json` are absent from
this audit environment (`BLOQUEADO_ARCHIVO_AUSENTE`), a homogeneous `m = 3` `bf16` family cannot be
computed here and `bf16` and `NF4` are kept strictly in separate FDR families:

| CRISPRi line | FDR family (precision) | `n` | Median margin `[Q25, Q75]` (IQR) | Wins | Exact sign test `p` | q<sub>BH</sub> (family) | Wilcoxon `p` (method) | Published `Table A.5`/`A.9` (`CG − MS`, mean `k = 3`) | Ratio / relation |
|---|---|---:|---|---:|---:|---:|---|---|---|
| K562 | `bf16` (`m = 1`) | 61 | **+0.0144** `[−0.0021, +0.0311]` (0.0332) | 41/61 | **0.0099** | — (`m = 1`, raw `0.0099`) | 1.169 × 10⁻⁵ (exact) | `0.453 − 0.337 = +0.116` | **8.06×** (`8.04×` on `+0.01443`) |
| HepG2 `inter35` | `NF4` (`m = 2`) | 35 | **+0.0109** (IQR: *unavailable*†) | 24/35 | 0.0410 | 0.0819 (NS) | 0.0015 (`RISK §23.1`) | `0.569 − 0.481 = +0.088` | **8.07×** |
| hTERT-RPE1 `inter39` | `NF4` (`m = 2`) | 39 | **−0.0158** (IQR: *unavailable*†) | 16/39 | 0.3368 | 0.3368 (NS) | *unavailable*† | `0.605 − 0.557 = +0.048` | **Sign inversion** |

*†Per-target Pearson Δ JSONs for HepG2 and RPE1 (`out/confirmacion_{hepg2,rpe1}_{nf4,bf16}.json`) are not stored in this Linux audit environment (`BLOQUEADO_ARCHIVO_AUSENTE`, `RISK §38.4`), blocking HepG2/RPE1 IQRs, RPE1 Wilcoxon `p`, and a homogeneous `m = 3` `bf16` family.*

As a cross-precision multiplicity sensitivity check (not the primary family), applying a factor of 3
to the K562 `bf16` sign test yields `p_adj = 0.0296` (BH, Holm, and Bonferroni alike), leaving K562
below 0.05; across the three lines under BH (`m = 3`), HepG2 remains above 0.05
(q<sub>BH</sub> = 0.0614; Holm = 0.0819) and RPE1 remains non-significant (0.3368).

The defensible headline is: *"my configuration of CellGemma passes the exact sign test in K562
(`bf16` `m = 1`, `p = 0.0099`), misses multiplicity in HepG2 (`NF4` `m = 2`, q<sub>BH</sub> `=
0.0819`), and fails with an inverted sign in RPE1 (`−0.0158` vs `+0.048`, q<sub>BH</sub> `=
0.3368`), with K562 (`8.06×`) and HepG2 (`8.07×`) margins roughly eightfold smaller than
CellGemma's `k = 3` pseudobulk means"* — never *"I reproduced the report"*. Twenty K562 targets
lose, including all three mitoribosomal targets in the batch; DepMap essentiality does not explain
the losses (Spearman ρ = −0.1672, p = 0.2018, n = 60, `RISK §35.4` — an absence of power, not an
absence of effect).

The K562 margin shows no statistically significant dependence on control cell 0 (per-cell medians
+0.0066, +0.0039, +0.0062 in `bf16`; all pairwise Wilcoxon q<sub>BH</sub> ≥ 0.133; `RISK §15.1`),
nor on the corrected `Source:` sentence (§2.1), nor on `NF4` versus `bf16` (§3.5).

### 3.2 The control cell changes which genes are named — confirming, not resolving, list instability

Batch `holdout_k562_cellidx`, run independently in `bf16` (L4) and `NF4` (RTX 5070), 61 targets.
After the `RISK §13.5` repair, the batch stores `4 + 2 + 2 = 8` replicates per target; the primary
reading restricts deterministically to the first two usable replicates per cell (`3 × 2 = 6`: 183
within-cell and 732 between-cell pairs). Two-sided Mann-Whitney U tests with BH FDR over the four
replicate-agreement metrics, preregistered in `RISK §11.3`:

| Metric | `bf16` within | `bf16` between | Δ | `NF4` within | `NF4` between | Δ |
|---|---:|---:|---:|---:|---:|---:|
| `sign_agreement` | 1.0000 | 0.9975 | +0.0025 | 1.0000 | 1.0000 | +0.0000 |
| `jaccard_topk` | 0.3356 | 0.2595 | **+0.0761** | 0.3378 | 0.2548 | **+0.0831** |
| `rank_spearman` | 0.8592 | 0.8129 | **+0.0463** | 0.8643 | 0.8005 | **+0.0639** |
| `lfc_spearman` | 0.9500 | 0.9416 | **+0.0083** | 0.9539 | 0.9485 | **+0.0054** |

The three bold rows pass FDR at q<sub>BH</sub> < 0.0001 in both precisions and in both the primary
and the sensitivity reading. `sign_agreement` separates nothing in either precision because it is
saturated at 1.0 and has no range left; I report it and draw nothing from it.

Two readings follow, and I am explicit about which is which.

**Confirmation.** The effect is large where genes are named (Jaccard 0.26 → 0.34, a 30% relative
change) and small on the decoded vector (`lfc_spearman` +0.008 and +0.005 on a base of 0.95).
That dissociation — stable rank-type metrics over an unstable named list — is the phenomenon Lee
(2026) reports under a change of numerical precision, measured here under a change of control
cell, in two precisions, on independent batches. I regard this as **independent confirmation on a
second axis**, and the agreement of the two precisions in direction and magnitude is the cleanest
replication this project has produced. It is not a resolution of the problem and must not be
presented as one.

**Consequence for everything measured earlier.** Replicates sharing a control cell measure
sampling noise at T = 0.7 and nothing of cell-state variation, so every reproducibility figure
from a fixed-cell batch — including §3.1 — is an optimistic bound on the real variability. This
closes a limitation by measurement rather than by assumption.

What this design cannot separate: the `Source:` sentence and the `x_ctrl` / `x_base` used for
decoding change together with the cell, and distinguishing them would require generating with one
cell's prompt and decoding with another's control, which is outside contract.

### 3.3 Consensus across three control cells: a filter with a measured price

Preregistered in `RISK §18` before computation, on `holdout_k562_cellidx` (`bf16`, balanced `3 × 2`
reading). Genes named under all three control cells (`consensus_3cells`, abbreviated `3c`) versus
genes named under exactly one (`single_cell_only`, abbreviated `1c`). Exclusion note: all **61**
targets have non-empty `consensus_3cells`, whereas **`CDC6`** has `n_consensus_3cells = 100`
(`acc = 0.7200`, `ms = 0.7071`) and **`n_single_cell_only = 0`** (`single_cell_only_model_acc =
None`), yielding **`n = 60`** paired for `3c vs 1c` and **`n = 61`** paired for `3c vs mean-shift`
(36 wins, 16 losses, 9 equal values):

| Comparison (`K562 bf16`) | `n` | Genes/target med `[Q25, Q75]` | Medians `[Q25, Q75]` (IQR) | Med paired Δ `[Q25, Q75]` | W/L/T | Wilcoxon `p` | q<sub>BH</sub> (`m = 2` / cross-dom. `m = 4`) |
|---|---:|---|---|---|---:|---:|---:|
| `3c` vs `1c` | 60 | 125 `[100, 199]` vs 302 `[217, 381]` | **69.47%** `[54.40, 80.00]` (25.60) vs 62.26% `[56.50, 67.73]` (11.23) | **+5.22 pp** `[−0.30, +11.42]` | **44/16/0** | **2.42 × 10⁻⁵** | **4.84 × 10⁻⁵** / **4.84 × 10⁻⁵** |
| `3c`: model vs `mean-shift` | 61 | 125 `[100, 199]` | **69.47%** `[54.40, 80.00]` vs 67.78% `[55.91, 75.58]` (19.67) | **+1.11 pp** `[−0.40, +3.97]` | **36/16/9** | **0.0044** | **0.0044** / **0.0087** |

Because the median of paired differences differs from the difference of group medians, `+5.22 pp`
is distinct from `69.47 − 62.26 = +7.21 pp`. The filter works, and its cost is explicit: 125 genes
retained where single-cell naming offers 302, i.e. the gain in directional accuracy is bought with
roughly 59% of the named genes. The second row is the one that matters for attribution and is the
smaller of the two: inside the filtered set the model beats the prior on the exact same genes
(median paired difference +1.11 pp, 95% bootstrap CI `[+0.00, +2.33]`, Wilcoxon signed-rank
p = 0.0044). A filter that raised accuracy while leaving no advantage over the prior would be a
property of the gene set, not of the model.

### 3.4 Where the model-specific signal lives

Three preregistered analyses on `holdout_k562_oficial` (`bf16`, `n = 61`) locate the signal.

**Named genes (`RISK §17`).** Over all named genes (median 570/target, `[456, 675]`, IQR 219) the
total directional accuracy is 64.73% (`[57.58, 73.73]`) against the prior's 64.36% (`[56.42,
73.71]`; 36/61, Wilcoxon signed-rank q<sub>BH</sub> = 0.2211, NS), but the accuracy of the
*residual* δ − prior exceeds chance at 52.64% (`[48.60, 56.00]`; 39/61, q<sub>BH</sub> = 0.0019).
In the 50 most consistently named genes, total directional accuracy rises from 68.0% (`[54.0,
78.0]`) to **72.0%** (`[58.0, 92.0]`; median paired +4.0 pp, `[−2.0, +12.0]`, Wilcoxon
q<sub>BH</sub> = 0.0003).

**Sign inversions against the prior (`RISK §20`; denominators audited in `RISK §35.3`).** Among
genes where the model contradicts the mean-shift, the fraction where the model is right is
**73.21%** median (`[39.38, 100.00]`; **323/441 = 73.24%** pooled) in `top50_named` (36/56 targets
with flips, 5 zero-flip targets, Wilcoxon q<sub>BH</sub> = 0.0033, median **6.0** flips/target
`[4.0, 10.0]`, recovering 23.08% of the genes the prior gets wrong) and **57.14%** median
(`[46.67, 84.62]`; **634/1,051 = 60.32%** pooled) in `consensus_3cells` (36/57 targets with flips,
4 zero-flip targets, Wilcoxon q<sub>BH</sub> = 0.0106, median **14.0** flips/target `[6.0, 27.0]`).
Without filtering (`all_named`), the signal dilutes to 54.17% median (`[43.18, 62.16]`;
1,433/2,747 = 52.17% pooled, 36/61, Wilcoxon q<sub>BH</sub> = 0.0874, NS, median 37.0 flips/target
`[30.0, 58.0]`). As documented in Limitation 8 and `RISK §35.3`, the analogous `Top-50` 100.00%
medians in HepG2 and RPE1 rest on far smaller denominators (median **0.0–1.0** flips/target).

**Biological module response (`RISK §16, §19`).** On the residual δ − prior, the mitochondrially
encoded module (`MT-*`) is captured with Spearman ρ = +0.4774 (permutation q<sub>BH</sub> = 0.0004)
and lower absolute error than the prior in 40/61 targets (Wilcoxon q<sub>BH</sub> = 0.0140). The
signal survives excluding directly mitochondrial and ribosomal targets (ρ = +0.3960, p = 0.0060,
n = 48) and partialling out DepMap K562 gene effect (**ρ_partial = +0.4179, p = 0.0039**, n = 48).
The Hallmark ROS module shows no measurable residual signal (ρ = +0.0807, q<sub>BH</sub> = 0.5369)
and must not be used as a predictive variable in K562 without new evidence.

**Operating regime (`RISK §21`).** Stratifying by perturbation strength at the median
`delta_l2 = 4.631`: in the lower half (n = 31) the global margin (+0.0036, 20/31, Wilcoxon
p = 0.0058) and the mitochondrial residual (ρ = +0.3633, permutation p = 0.0447) survive, but
directional accuracy in `top50_named` (62.0% vs 62.0%, Wilcoxon p = 0.1027) and flip precision
(54.4%, Wilcoxon p = 0.4005) do not. In the upper half (n = 30) all four hold, with `top50_named`
accuracy at **92.0%** against the prior's 72.0% (Wilcoxon p = 0.0006) and flip precision at
**78.5%** (Wilcoxon p = 0.0003). The high-precision regime is therefore the strong-perturbation
regime, and saying otherwise would overstate the result by a factor that the stratification makes
explicit.

### 3.5 Paired `NF4`-versus-`bf16` calibration (Kekulized vs canonical SMILES disambiguated)

Comparing `margin_by_cell_bf16.json` and `margin_by_cell_nf4.json` over 61 K562 targets × 3 cells
(`RISK §15.4`): per cell, median margin differences (`bf16 − NF4`) are +0.0036, +0.0005, and
−0.0005 (all Wilcoxon q<sub>BH</sub> ≥ 0.6155); averaged over the three cells, the paired
difference is **+0.0010** (`[−0.0029, +0.0072]`, IQR `0.0100`, 33/61, Wilcoxon p = 0.1378), with
strong concordance in target ranking (Spearman ρ = 0.8473). K562 sign agreement between the two
precisions is 99.54%.

Full paired `bf16`-versus-`NF4` calibrations (`scripts/precision_jaccard_paired.py --pair-by cell`,
`TOPE = 400`, `RISK §26–§27, §29, §33.1, §37`) cover HepG2 (`n = 35`), RPE1 (`n = 39`), and Tahoe
A549 (`n = 95`, **separating original Kekulized SMILES from RDKit `2026.9.3` canonical aromatic
SMILES**). Note that `lfc_spearman` and `sign_agr_named` come from earlier sentinel audits (`n = 5`
in HepG2/RPE1, `n = 9` in Tahoe):

| Domain (paired `NF4 − bf16`) | `n` | Sentinel `lfc_spearman` / `sign_agr` | `jaccard_topk` (`bf16` / `NF4` / `inter`)† | Jaccard q<sub>BH</sub> (vs `bf16` / vs `NF4`) | `3c NF4 − bf16` med `[Q25, Q75]` (`W/L/T`) | 95% boot. CI | Exact Wilcoxon `p` (q<sub>BH</sub>, `m = 2`) |
|---|---:|---|---|---|---|---|---:|
| HepG2 `inter35` (CRISPRi) | 35 | 0.9862 / 99.88% (`n = 5`) | 0.4109 / 0.4165 / 0.3758 | 0.1141 / 0.1533 (NS) | +0.40 pp `[−2.20, +3.22]` (18/17/0) | `[−1.98, +2.08]` | 0.6680 (0.6680, NS) |
| RPE1 `inter39` (CRISPRi) | 39 | 0.9868 / 100.00% (`n = 5`) | 0.4676 / 0.4599 / 0.4283 | **0.0160** / 0.0508 (NS) | +0.97 pp `[−1.03, +1.87]` (25/14/0) | `[−0.66, +1.49]` | 0.1583 (0.3166, NS) |
| Tahoe **Kekulized** (`5.0 μM`)† | 95 | 0.9740 / 99.16% (`n = 9`) | 0.5630 / 0.5496 / 0.4842 | **6.75 × 10⁻⁷ / 3.80 × 10⁻⁵** | **+2.22 pp** `[−0.46, +6.56]` (66/29/0) | `[+1.02, +3.07]` | **1.895 × 10⁻⁶** (3.790 × 10⁻⁶)‡ |
| Tahoe **canonical** (`5.0 μM`)† | 95 | — | 0.6555 / 0.6283 / 0.6080 | **2.43 × 10⁻⁸** / 0.0567 (NS) | **+1.78 pp** `[−0.64, +4.26]` (64/31/0) | `[+1.06, +2.83]` | **1.417 × 10⁻⁶** (2.833 × 10⁻⁶) |

*†`RISK §37` `--dataset tahoe` fixed-header reruns (`precision_jaccard_tahoe_n95_fixed.json` and `precision_jaccard_canonical_n95_fixed.json`). The earlier archived JSONs omitted `--dataset` (retaining default header `dataset='k562'`) and gave `0.5625 / 0.5569 / 0.4898` (`q<sub>BH</sub> = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵`) for Kekulized and `0.6627 / 0.6392 / 0.6139` (`q<sub>BH</sub> = 3.75 × 10⁻⁸ / 0.0659`) for canonical; their SHA-256 digests remain preserved in `RISK §35.5`.*
*‡Wilcoxon method reconciliation (Tahoe Kekulized, `n = 95`, `W = 1037.0`): `scipy.stats.wilcoxon` default asymptotic normal yields **p = 3.953 × 10⁻⁶** (`RISK §27`), whereas `biolab.recovery.wilcoxon_signed_rank` / `scipy` `method="exact"` yields **p = 1.895 × 10⁻⁶**. Raw `1c` contrasts show no statistically significant difference across all four cohorts (Tahoe Kekulized +0.91 pp, IQR `[−2.05, +3.91]`, Wilcoxon p = 0.0651; Tahoe canonical +0.62 pp, IQR `[−2.48, +4.84]`, p = 0.0745; HepG2 −1.35 pp, IQR `[−3.92, +2.42]`, p = 0.2449; RPE1 −0.94 pp, IQR `[−3.32, +2.32]`, p = 0.3535).*

**No TOST equivalence test is performed here.** In Tahoe A549 (`n = 95`), raw top-400 list overlap
drops significantly between precisions (reproducing Lee 2026 at scale), yet under 3-cell consensus
the paired directional difference is positive in `NF4`: **+2.22 pp** (95% bootstrap CI
`[+1.02, +3.07] pp`, `66/95` wins [`66/29/0`]; retained consensus genes `235.0` in `NF4` vs `274.0`
in `bf16`) on **Kekulized** SMILES and **+1.78 pp** (95% bootstrap CI `[+1.06, +2.83] pp`, `64/95`
wins [`64/31/0`]; retained consensus genes `270.0` in `NF4` vs `303.0` in `bf16`) on **RDKit
canonical** SMILES — neither establishes formal precision equivalence nor proves general superiority
of 4-bit quantization (Figure 3, §3.11, Limitation 7). In HepG2 and RPE1, no statistically
significant paired `3c` accuracy difference is detected (+0.40 pp and +0.97 pp).

![Figure 3. Paired NF4 vs bf16 calibration audit across Tahoe A549 (n = 95 and n = 9 sentinel slopegraph), RPE1 (n = 39), and HepG2 (n = 35): (A) Top-400 Jaccard self-agreement, (B) Tahoe n = 95 paired consensus accuracy difference (+2.22 pp, exact p = 1.89e-6 / asymptotic p = 3.95e-6; Kekulized SMILES, no TOST equivalence test), and (C) Tahoe n = 9 sentinel slopegraph.](figures/fig3_nf4_vs_bf16_tahoe_n9.png)

### 3.6 HepG2 (hepatoblastoma, ATCC HB-8065): `inter35` (`NF4` & `bf16`) and `union80` (`NF4` only)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset hepg2`, `RISK §23.1,
§33.1–§33.3`), `3 × 2` balanced, `TOPE = 400`, `cero_por_lista`, against
`nadig24_hepg2_preprocessed.h5ad` (8,802 shared genes; `mean_of_log` pseudobulk, declared
limitation vs K562).

**Primary `inter35` cohort (`n = 35` of 36 intersection targets; `LARS` excluded as an old HGNC alias):**

- **Global Pearson Δ (`NF4`, `RISK §23.1, §33.3, §38.1`):** model 0.4238 vs mean-shift 0.4157,
  median margin **+0.0109**, **24/35 wins**, **Wilcoxon p = 0.0015**, exact two-sided binomial
  **sign test p = 0.0410** (**q<sub>BH</sub> = 0.0819 across `NF4` `m = 2` CRISPRi lines, NS**;
  excluding `MT-*` and ribosomal genes: +0.0057, 22/35, Wilcoxon p = 0.0115). Each control cell
  alone loses on global Pearson Δ (`c0 −0.0096`, `c1 −0.0018`, `c2 −0.0103`).
- **`inter35 NF4` (`n = 35`, `n_c3 = 156.0 [107.5, 203.5]` vs `n_c1 = 221.0 [159.5, 322.0]`):** `3c`
  83.12% `[61.26, 91.45]` (IQR 30.19) vs `1c` 68.58% `[54.23, 90.01]` (IQR 35.78), median paired
  difference **+5.85 pp** (`[−4.52, +11.46]`, 95% CI `[−0.51, +8.97]`, 22/12/1, Wilcoxon p = 0.0503,
  within-cohort q<sub>BH</sub> = 0.1006 / cross-domain `m = 4` q<sub>BH</sub> = 0.0503); `3c` vs
  paired `mean-shift` 75.78% `[62.05, 93.68]` (IQR 31.63), **+0.00 pp** (`[−0.76, +1.85]`, 95% CI
  `[−0.57, +0.48]`, 17/13/5, Wilcoxon p = 0.3286, NS).
- **`inter35 bf16` (`n = 35`, `n_c3 = 168.0 [145.0, 225.5]` vs `n_c1 = 200.0 [144.0, 350.0]`):**
  `3c` 79.41% `[57.09, 92.78]` (IQR 35.69) vs `1c` 71.43% `[54.58, 89.16]` (IQR 34.58), median
  paired difference **+0.72 pp** (`[−4.27, +11.36]`, 95% CI `[−2.56, +5.47]`, 20/15/0, Wilcoxon
  p = 0.2071, NS); `3c` vs paired `mean-shift` 76.24% `[55.19, 92.75]` (IQR 37.56), **+0.58 pp**
  (`[−0.52, +2.22]`, 95% CI `[+0.00, +1.96]`, 20/11/4, **Wilcoxon p = 0.0143**, q<sub>BH</sub> =
  0.0286 within `m = 2`).

**Expanded `union80` cohort (`NF4`-only, `AATF → CDC123`, `n = 80`, non-random `A–C` prefix; `RISK §33.2`):**

- `3c` 80.30% `[56.20, 90.65]` (IQR 34.45) vs `1c` 64.51% `[55.81, 82.22]` (IQR 26.41;
  `n_c3 = 170.0 [108.8, 206.0]` vs `n_c1 = 201.5 [157.5, 282.8]`), median paired difference
  **+6.42 pp** (`[−1.56, +11.84]`, 95% CI `[+3.66, +7.92]`, **55/25/0**, Wilcoxon **p = 4.20 ×
  10⁻⁷**, q<sub>BH</sub> = 8.40 × 10⁻⁷).
- `3c` vs paired `mean-shift` 77.83% `[55.33, 89.26]` (IQR 33.92), median paired difference
  **+0.23 pp** (`[−0.46, +1.16]`, 95% CI `[+0.00, +0.76]`, 40/25/15, Wilcoxon p = 0.0459,
  q<sub>BH</sub> = 0.0459).
- **Overlap-excluded sensitivity (`n = 76`; removing 4 `inter35` overlaps: `ACTR8`, `ASF1B`,
  `CCDC115`, `CCDC174`):** `3c − 1c` stays **+6.42 pp** (52/24/0, Wilcoxon p = 9.64 × 10⁻⁷),
  whereas **`3c − mean-shift` shows no statistically significant difference (+0.23 pp, 38/24/14,
  Wilcoxon p = 0.0815, NS)**.

**Declared limitation (`M = 6` vs cell diversity):** HepG2 still lacks a matched `1 × 6` single-cell
control, so the claim remains strictly that *"the 3-cell ensemble wins where each 2-replicate cell
loses"*.

### 3.7 hTERT-RPE1 (non-transformed): global endpoint fails; no significant gain over prior on `union80` (`exploratory / post-hoc subgroup`)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset rpe1`, `RISK §23.2,
§33.1–§33.3`), `3 × 2` balanced, `TOPE = 400`, `cero_por_lista`, against
`replogle22_rpe1_preprocessed.h5ad` (8,072 shared genes; `mean_of_log` declared). **Because RPE1
fails the preregistered primary whole-profile endpoint, all filtered consensus results below are
exploratory, post-hoc subgroup analyses (Limitation 3).**

- **Primary endpoint — global Pearson Δ, unfiltered (`NF4`, `n = 39`):** **the model loses — 16/39
  wins, exact two-sided binomial sign test p = 0.3368 (q<sub>BH</sub> = 0.3368 in `NF4` `m = 2`, NS),
  median margin −0.0158** (sign-inverted vs CellGemma `Table A.5`/`A.9` `+0.048`).
- **`inter39 NF4` (`n = 39`, `n_c3 = 213.0 [173.5, 234.5]` vs `n_c1 = 157.0 [94.5, 207.5]`,
  exploratory):** `3c` **94.24%** `[80.02, 98.33]` (IQR 18.31) vs `1c` 84.32% `[73.44, 94.11]`
  (IQR 20.67), median paired difference **+4.34 pp** (`[−1.03, +12.39]`, 95% CI `[+0.55, +8.09]`,
  27/12/0, Wilcoxon p = 0.0035, within-cohort q<sub>BH</sub> = 0.0071 / cross-domain `m = 4`
  q<sub>BH</sub> = 0.0047); `3c` vs paired `mean-shift` 91.87% `[78.64, 97.20]` (IQR 18.56),
  **+0.24 pp** (`[−0.40, +2.86]`, 95% CI `[+0.00, +1.27]`, 25/13/1, Wilcoxon p = 0.0105,
  cross-domain q<sub>BH</sub> = 0.0140).
- **`inter39 bf16` (`n = 39`, `n_c3 = 213.0 [178.5, 231.0]` vs `n_c1 = 141.0 [84.0, 186.0]`,
  exploratory):** `3c` **93.07%** `[78.61, 97.29]` (IQR 18.68) vs `1c` 87.36% `[75.93, 95.78]`
  (IQR 19.85), median paired difference **+1.91 pp** (`[−2.34, +9.54]`, 95% CI `[−0.62, +5.63]`,
  25/14/0, Wilcoxon p = 0.0386, q<sub>BH</sub> = 0.0386); `3c` vs paired `mean-shift` 86.27%
  `[73.59, 96.91]` (IQR 23.32), **+0.41 pp** (`[−0.17, +3.81]`, 95% CI `[+0.00, +1.63]`, 22/10/7,
  **Wilcoxon p = 0.0015**, q<sub>BH</sub> = 0.0030).
- **Expanded `union80 NF4` (`AASDHPPT → CCDC115`, complete `80/80`, `6/6` reps/target, `NF4`-only
  non-random `A–C` prefix; `1` overlap `CCDC115`, `79` new; `RISK §33.2`):**
    - `3c` vs `1c` (`n_c3 = 211.0 [189.8, 234.5]` vs `n_c1 = 177.5 [137.5, 231.0]`): **87.55%**
      `[58.01, 95.98]` (IQR 37.98) vs **71.53%** `[54.80, 86.64]` (IQR 31.85), median paired
      difference **+8.58 pp** (`[+1.39, +13.11]`, 95% CI `[+6.76, +10.41]`, **63/17/0**, Wilcoxon
      **p = 8.11 × 10⁻¹¹**, q<sub>BH</sub> = 1.62 × 10⁻¹⁰).
    - **`3c` vs paired `mean-shift`: 87.55% vs 85.20% `[57.87, 95.03]` (IQR 37.15), median paired
      difference +0.00 pp (`[−0.62, +0.63]`, IQR 1.25 pp, 95% CI `[−0.22, +0.00]`, 31/38/11,
      two-sided asymptotic normal Wilcoxon signed-rank `W = 1109.0`, `n = 69` non-zero pairs after
      dropping 11 exact zero differences, p = 0.5559 — no statistically significant difference
      detected; not a TOST equivalence test).**
    - **Overlap-excluded sensitivity (`n = 79`, excluding `CCDC115`):** `3c − 1c` is **+8.39 pp**
      (62/17/0, Wilcoxon p = 1.52 × 10⁻¹⁰); `3c − mean-shift` stays **+0.00 pp** (31/37/11,
      asymptotic normal Wilcoxon p = 0.4937, NS).

*(Supersession note: the earlier partial `67/80` RPE1 `union80` archive is excluded from every table;
all figures above come from the complete `80/80` archive referenced by SHA-256 in Section 6 and
`RISK §35.5`.)*

**Honest boundary:** HepG2 and RPE1 `union80` (`NF4` only) establish that the consensus filter
reliably beats single-cell generation (+6.42 pp and +8.58 pp) even on 76–79 new targets, **but
beating `1c` is not beating the prior.** On the expanded `n = 80` non-random `A–C` set, RPE1 loses
its exploratory `inter39` advantage over mean-shift (+0.00 pp, 31 wins, 38 losses, 11 equal values,
p = 0.5559), while HepG2 shows no significant difference excluding its 4 overlapping targets
(+0.23 pp, p = 0.0815; Figure 4).

**Precision-separated HepG2 and RPE1 comparison table (`m = 2` BH-FDR within each cohort; IQRs in body text above):**

| Cohort (precision separated) | `n` | `3c` / `1c` / `ms` med | `n_c3 / n_c1` med | `3c − 1c` `[95% CI]` (`W/L/T`) | `p` / q<sub>BH</sub> | `3c − ms` `[95% CI]` (`W/L/T`) | `p` / q<sub>BH</sub> |
|---|---:|---|---:|---|---|---|---|
| HepG2 `inter35` (`bf16`) | 35 | 79.41 / 71.43 / 76.24% | 168 / 200.0 | +0.72 pp `[−2.56, +5.47]` (20/15/0) | 0.2071 / 0.2071 | **+0.58 pp** `[+0.00, +1.96]` (20/11/4) | **0.0143 / 0.0286** |
| RPE1 `inter39` (`bf16`)* | 39 | 93.07 / 87.36 / 86.27% | 213 / 141.0 | **+1.91 pp** `[−0.62, +5.63]` (25/14/0) | **0.0386 / 0.0386** | **+0.41 pp** `[+0.00, +1.63]` (22/10/7) | **0.0015 / 0.0030** |
| HepG2 `inter35` (`NF4`) | 35 | 83.12 / 68.58 / 75.78% | 156 / 221.0 | +5.85 pp `[−0.51, +8.97]` (22/12/1) | 0.0503 / 0.1006 | +0.00 pp `[−0.57, +0.48]` (17/13/5) | 0.3286 / 0.3286 |
| HepG2 `union80` (`NF4`, A–C)† | 80 | 80.30 / 64.51 / 77.83% | 170 / 201.5 | **+6.42 pp** `[+3.66, +7.92]` (55/25/0) | **4.20e-7 / 8.40e-7** | +0.23 pp `[+0.00, +0.76]` (40/25/15) | 0.0459 / 0.0459 |
| RPE1 `inter39` (`NF4`)* | 39 | 94.24 / 84.32 / 91.87% | 213 / 157.0 | **+4.34 pp** `[+0.55, +8.09]` (27/12/0) | **0.0035 / 0.0071** | **+0.24 pp** `[+0.00, +1.27]` (25/13/1) | **0.0105 / 0.0105** |
| RPE1 `union80` (`NF4`, A–C)† | 80 | 87.55 / 71.53 / 85.20% | 211 / 177.5 | **+8.58 pp** `[+6.76, +10.41]` (63/17/0) | **8.11e-11 / 1.62e-10** | +0.00 pp `[−0.22, +0.00]` (31/38/11) | 0.5559 / 0.5559 (NS) |

*\*Exploratory / post-hoc subgroup (RPE1 fails primary Pearson Δ endpoint). †`NF4`-only non-random alphabetical `A–C` prefix; excluding overlaps (`4` HepG2, `1` RPE1 `CCDC115`), HepG2 `3c − ms` becomes `p = 0.0815` (NS) and RPE1 `3c − ms` remains `+0.00 pp` (`p = 0.4937`, NS; exact binomial sign test on `31/69` non-zero RPE1 `union80` pairs gives `p = 0.4704`).*

![Figure 4. HepG2 and RPE1 expansion boundary test comparing inter (n = 35/39) and union80 alphabetical A-C prefixes (n = 80 each, NF4 separate from bf16 inter reference): (A) absolute median accuracies (1c, mean-shift, 3c), (B) paired 3c - 1c gains, and (C) paired 3c - mean-shift margin showing no significant difference on RPE1 union80 (+0.00 pp, 31/38/11, Wilcoxon p = 0.556).](figures/fig4_union80_prior_boundary.png)

### 3.8 Essentiality control (DepMap 24Q4)

Audited from `main` (`scripts/depmap_strata_baseline.py`, importing `scripts/depmap_essentiality.py`,
`RISK §23 & §35.4`): DepMap Public 24Q4 `CRISPRGeneEffect_24Q4.csv`, HepG2 `ACH-000739` (`CVCL_0027`)
and **`ACH-002464`** (full coverage: 35/35 and 39/39, no missing genes, nothing imputed).
**Critical cell-line caveat:** Cellosaurus (`CVCL_C8DS`) identifies **`ACH-002464` as `RPE1-SS6`**, a
reversine-treated aneuploid derivative (extra chromosome 7) — **not** parental `hTERT-RPE1`
(`CVCL_4388`), which is absent from DepMap.

**Stratification of 3-cell consensus directional accuracy (`NF4`, `inter`) vs paired `mean-shift`:**

| Line (DepMap ID) | Essential (gene effect ≤ −0.5) med `[Q25, Q75]` | Non-essential (> −0.5) med `[Q25, Q75]` |
|---|---|---|
| HepG2 (`ACH-000739`) | 87.85% `[72.57, 97.01]` vs 90.08% `[71.96, 96.44]` (`n = 22`, 11/8/3, Wilcoxon p = 0.5732, NS) | 62.17% `[44.09, 68.83]` vs 62.03% `[42.27, 69.03]` (`n = 13`, 6/5/2, p = 0.3281, NS) |
| `RPE1-SS6` (`ACH-002464`, proxy for `hTERT-RPE1`) | **94.79%** `[91.84, 98.70]` vs **92.62%** `[85.19, 97.70]` (`n = 27`, 18/9/0, **Wilcoxon p = 0.0076**) | 74.17% `[63.44, 87.30]` vs 68.95% `[59.12, 87.99]` (`n = 12`, 7/4/1, p = 0.5937, NS) |

In both lines, directional accuracy is higher in essential genes than in non-essential genes, and
in `RPE1-SS6` strata the `inter39` consensus filter beats paired `mean-shift` specifically in
essential genes (median paired Δ +1.14 pp, `[−0.40, +3.72]`, Wilcoxon p = 0.0076). In HepG2
non-essential genes (`n = 13`), no significant difference is detected between 62.17% and paired
`mean-shift` 62.03% (median paired Δ +0.00 pp, `[−0.88, +1.89]`, p = 0.3281). Global
`Spearman(gene_effect, margin)` correlations across the three lines are consistent in sign and all
underpowered (`K562 ACH-000551`: `ρ = −0.1672`, `p = 0.2018`, `n = 60`, `RISK §35.4`; pre-audit
`HepG2`: `−0.185`, `p = 0.286`, `n = 35`; pre-audit `RPE1`: `−0.150`, `p = 0.363`, `n = 39`,
`AUDIT §A14`), while HepG2 `partial_spearman(delta_l2, margin | DepMap) = −0.1006` (`p = 0.617`,
NS; distinct from K562's `+0.4179` mitochondrial residual correlation in §3.4). `delta_l2` by
DepMap stratum remains unpopulated (`n = 0`) because `--effect-targets` was omitted
(`MEDICIONES_PENDIENTES.md` §3).

### 3.9 Tahoe A549 (pharmacological perturbations, `n = 95` unseen drugs, 24 h 3D spheroids)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset tahoe`, `RISK §22 & §24`):
`NF4`, `3 × 2` design, `TOPE = 400`, **95/95 unseen drugs** at **5.0 μM** in lung adenocarcinoma
`A549` (`tahoe.CVCL_0023`, 24 h exposure in 3D suspension spheroid "cell villages" on the Mosaic
platform referenced to in-plate `DMSO` vehicle controls; Zhang et al. 2025) from Arc `PIE_splits`
(`pie_splits_tahoe_a549_unseen_pert.json`), evaluated against `Tahoe-100M` pseudobulk differential
expression (`tahoe_a549_5uM_truth.parquet`, 3,179,153 rows from shards `00000–00020`,
`missing_truth = 0`, `NaN = 0`).

**Prefix-length distribution (mandatory per preregistration `RISK §22.5`):** across `n = 569` usable
replicates (`94 × 6 + 1 × 5`), median **400.0** genes, IQR **244.0** (`Q25 = 300`, `Q75 = 544`),
min 100, max 1,000 (`309/569 ≥ 400`).

**Preregistered primary endpoint (`RISK §22.3–§22.4`, written before seeing any of the 95 drugs):**

- `consensus_3cells` vs `single_cell_only` (`TOPE = 400`, balanced 2 rep/cell; retained coverage
  `n_c3 = 235.0 [164.0, 284.5]`, IQR 120.5 vs `n_c1 = 265.0 [166.0, 374.0]`, IQR 208.0): **74.70%**
  `[59.43, 86.51]` (IQR 27.08) vs **63.16%** `[55.82, 72.82]` (IQR 17.01), median paired difference
  **+9.41 pp** (`[+0.91, +15.11]`, IQR 14.20 pp; 95% bootstrap CI `[+5.88, +12.42]`), **73/22/0**,
  asymptotic normal Wilcoxon **p = 2.01 × 10⁻⁷**, **q<sub>BH</sub> = 8.05 × 10⁻⁷**.
- **Preregistered verdict (`RISK §22.4`): `FALSA` (`+9.41 pp > +5.22 pp`).** Evaluation of the
  discard-fraction hypothesis is deferred to §3.10 after controlling for total replicate budget
  (`M = 6`).
- `consensus_3cells` vs paired `mean-shift`: **74.70%** vs **67.69%** `[57.98, 80.94]` (IQR 22.96),
  median paired difference **+1.69 pp** (`[−1.73, +7.36]`, IQR 9.09 pp; 95% CI `[+0.64, +3.18]`),
  **60/32/3**, Wilcoxon **p = 0.0014**, **q<sub>BH</sub> = 0.0055**.
- Sensitivity by consensus size: `n_cons ≥ 200` (`n = 61`): `+8.43 pp`, `41/61`, Wilcoxon
  `p = 0.0062`; `n_cons < 200` (`n = 34`): `+13.89 pp`, `32/34`, Wilcoxon `p = 1.2 × 10⁻⁸`.
- Note on scope: A549 is a lung adenocarcinoma line, so Tahoe extends the modality (small
  molecules, SMILES input) and tissue, while RPE1 (§3.7) remains the non-transformed boundary.

**Cross-domain summary of the four official cohorts (`n = 229` evaluable `3c vs 1c` / `230` total;
`m = 4` BH-FDR across domains solely for multiplicity adjustment — no samples, profiles, or tests
pool `bf16` and `NF4`, `RISK §24.3`):**

| Domain | Precision | `n` (`3c-1c` / `3c-ms`) | `n_c3 / n_c1` med | `3c − 1c` med paired `[95% CI]` (`W/n`) | Wilcoxon `p` / q<sub>BH</sub> (`m = 4`) | `3c − ms` med paired `[95% CI]` (`W/n`) | Wilcoxon `p` / q<sub>BH</sub> (`m = 4`) |
|---|---|---|---:|---|---|---|---|
| K562 (leukemia, CRISPRi) | `bf16` | 60 / 61 | 125 / 302 | +5.22 pp `[+2.14, +8.87]` (44/60) | 2.42e-5 / 4.84e-5 | +1.11 pp `[+0.00, +2.33]` (36/61) | 0.0044 / 0.0087 |
| HepG2 `inter35` (hepatoblastoma) | `NF4` | 35 / 35 | 156 / 221 | +5.85 pp `[−0.51, +8.97]` (22/35) | 0.0503 / 0.0503 | +0.00 pp `[−0.57, +0.48]` (17/35) | 0.3286 / 0.3286 |
| RPE1 `inter39` (non-transformed)* | `NF4` | 39 / 39 | 213 / 157 | +4.34 pp `[+0.55, +8.09]` (27/39) | 0.0035 / 0.0047 | +0.24 pp `[+0.00, +1.27]` (25/39) | 0.0105 / 0.0140 |
| Tahoe A549 (drugs, 5.0 μM, 24 h) | `NF4` | 95 / 95 | 235 / 265 | **+9.41 pp** `[+5.88, +12.42]` (73/95) | 2.01e-7 / 8.05e-7 | **+1.69 pp** `[+0.64, +3.18]` (60/95) | 0.0014 / 0.0055 |

*\*Exploratory post-hoc subgroup (RPE1 fails global Pearson Δ primary endpoint). Full `bf16` HepG2/RPE1 and `NF4` `union80` cohorts appear in the precision-separated table in §3.7 and Figure 1.*

![Figure 1. Named-gene 3-cell consensus filter across four biological domains (K562, Tahoe A549, HepG2, hTERT-RPE1), strictly faceted into bf16 (top row) and NF4 (bottom row, including non-random union80 A-C prefixes), displaying paired median gains with IQR, 95% bootstrap CI, wins/n, and Wilcoxon p-values.](figures/fig1_four_domains_consensus.png)

### 3.10 Preregistered control (`RISK §25`, closed in `§34`): cellular diversity (`3 × 2`) vs matched sample size (`1 × 6`) and paired DiD

To separate **control-cell diversity** from **sample-size variance reduction** (`M = 6` replicates),
I preregistered a matched single-cell control (`holdout_tahoe_a549_cell0_m6_nf4`: `cell_idx = 0`,
`M = 6` replicates across all 95 Tahoe drugs, partitioned into three 2-replicate blocks by seed
order; `RISK §25`). Evaluated deterministically with `scripts/eval_m6_vs_diversity.py` (strictly
balanced **`n = 94`** drugs; **`DAIDZIN` excluded** because `Daidzin_5.0uM.json` yielded only `5/6`
usable replicates and `7` zero-gene unusable draws in `1 × 6`, and `5/6` `[2, 2, 1]` usable across
`23` draws in `3 × 2`; median prefix length 400.0 in both arms: `3 × 2` IQR `[300.0, 544.0]`,
`1 × 6` IQR `[303.8, 523.5]`). Below is the full comparison including the per-drug
**difference-in-differences (DiD)** estimator `(3 × 2 − ms) − (1 × 6 − ms)` (`RISK §34`):

| Contrast (`Tahoe A549`, `NF4`, `n = 94`) | Med `a` `[Q25, Q75]` | Med `b` `[Q25, Q75]` | Med paired diff | Paired IQR | 95% boot. CI | `W/L/0` | Wilcoxon `p` (method) |
|---|---|---|---|---|---|---:|---:|
| `3 × 2 − 1 × 6` (raw accuracy) | 74.79% `[59.40, 86.63]` | 74.92% `[59.01, 83.56]` | **+1.26 pp** | `[−2.25, +4.47]` | `[+0.39, +2.41]` | 57/37/0 | **0.0223** (exact) |
| `3 × 2 − mean-shift` (margin) | 74.79% `[59.40, 86.63]` | 68.57% `[58.39, 81.00]` | **+1.68 pp** | `[−1.77, +6.78]` | `[+0.58, +2.92]` | 59/32/3 | **0.0021** (normal) |
| `1 × 6 − mean-shift` (margin) | 74.92% `[59.01, 83.56]` | 67.94% `[58.51, 79.82]` | +0.52 pp | `[−3.77, +6.69]` | `[−1.06, +1.87]` | 50/43/1 | 0.2152 (normal, NS) |
| **DiD `(3 × 2 − ms) − (1 × 6 − ms)`** | +1.68 pp | +0.52 pp | **+1.75 pp** | `[−0.84, +3.60]` | **`[+1.11, +2.33]`** | **62/32/0** | **1.934 × 10⁻⁴** (exact) |
| Prior shift `ms(3 × 2) − ms(1 × 6)` | 68.57% | 67.94% | −0.11 pp | `[−1.53, +1.57]` | `[−0.63, +0.46]` | 45/49/0 | 0.6990 (exact, NS) |
| Retained genes `n_genes` (`3 × 2` vs `1 × 6`) | **239.5** `[165.5, 285.2]` | **292.5** `[235.8, 323.2]` | **−43.5** | `[−84.5, −16.25]` | `[−56.5, −36.0]` | 11/81/2 | **1.124 × 10⁻¹²** (normal) |

- **Preregistered verdict (`RISK §25.2`): `DIVERSIDAD_CELULAR_CONFIRMADA` (control-cell diversity
  confirmed; `+1.26 pp > +1.0 pp` and `p < 0.05`).** BH-FDR over the three original hypotheses
  (head-to-head and each arm vs prior) gives q<sub>BH</sub> = 0.0335, 0.0063, and 0.2152.
- **Closure via paired DiD (`RISK §34`):** Because each arm's prior is evaluated on its own gene
  set, subtracting `1 × 6 − ms` from `3 × 2 − ms` directly nets out set difficulty without relying
  on a "difference of significance". The paired DiD is **+1.75 pp** (95% CI `[+1.11, +2.33] pp`;
  note that `1.68 − 0.52 = 1.16 pp` differs from `+1.75 pp` because the median of paired
  differences is not the difference of arm medians, as in §3.3; **62/32/0**, exact Wilcoxon
  **p = 1.934 × 10⁻⁴**), while no statistically significant prior shift is detected between arms
  (`−0.11 pp`, 95% CI `[−0.63, +0.46]`, exact Wilcoxon `p = 0.6990`).
- **Discard-fraction hypothesis evaluated after matched `M = 6` (`RISK §22.4` vs `§25/§34`):**
  `RISK §22.4` predicted a smaller `3c − 1c` gain in Tahoe than in K562 (`+5.22 pp`) because Tahoe
  discards a smaller share of `1c` genes (`235.0 / 265.0` vs `125.0 / 302.0`), returning `FALSA`
  (`+9.41 pp > +5.22 pp`). Evaluated properly after matching replicate budget (`M = 6`), `3 × 2`
  still discards `18%` more genes than `1 × 6` (`239.5` vs `292.5`, paired `−43.5`,
  `p = 1.124 × 10⁻¹²`), yet achieves `+1.75 pp` paired DiD over `mean-shift` with negligible
  prior-difficulty shift (`−0.11 pp`, `p = 0.6990`), ruling out an easy-gene-subset artifact while
  §3.13 bounds cross-drug broad-list echo.
- **Remaining caveats stated plainly:** (1) `3 × 2` retains **18% fewer genes** than `1 × 6`
  (median **239.5 vs 292.5**, paired difference `−43.5`, asymptotic normal Wilcoxon `p = 1.12 ×
  10⁻¹²`), so selectivity remains part of the operating point; (2) the marginal medians are almost
  identical (`74.79%` vs `74.92%`, `−0.13 pp`), and the raw head-to-head win fraction (`57/94 =
  60.6%`, two-sided exact binomial `p = 0.0495`, 95% Clopper-Pearson CI `[0.5002, 0.7056]`) barely
  clears 50%; and (3) this control exists **only** in Tahoe A549 (`NF4`) — HepG2 and RPE1 still
  lack `1 × 6` controls (Limitation 21, Figure 2).

![Figure 2. Preregistered RISK §25 / §34 matched-budget (M = 6) control in Tahoe A549 (NF4, n = 94): (A) 3x2 vs 1x6 paired accuracy scatter (+1.26 pp, p = 0.0223), (B) margin over paired mean-shift, and (C) paired difference-in-differences (3x2 - ms) - (1x6 - ms) (+1.75 pp, 95% CI +1.11 to +2.33 pp, 62/32/0, exact p = 1.93e-4) alongside retained genes (239.5 vs 292.5) and prior shift (-0.11 pp, p = 0.699).](figures/fig2_risk25_diversity_vs_m6.png)

### 3.11 Full 95/95 `bf16` vs `NF4` calibration and SMILES representation non-invariance (`RISK §27–§30, §37`)

Expanding the Tahoe A549 `bf16` run to **all 95/95 unseen drugs** (`570/570` usable replicates, `0`
partial, L4 without CPU offload; provenance in Section 6 and `RISK §27`) confirms three findings at full scale:

1. **3-cell consensus holds vs `1c` in full `bf16` (`n = 94` paired `3c vs 1c`, `n = 95` vs `mean-shift`), without beating the Kekulized prior:**
   `consensus_3cells` vs `single_cell_only` (`n_c3 = 274.0 [218.5, 318.5]`, IQR 100.0 vs
   `n_c1 = 283.0 [190.5, 415.5]`, IQR 225.0) rises from 62.57% `[54.81, 69.82]` (IQR 15.01) to
   72.36% `[56.42, 83.23]` (IQR 26.81; median paired difference **+6.03 pp**, `[−0.90, +14.64]`,
   IQR 15.55 pp, **64/30/0 wins**, Wilcoxon **p = 2.00 × 10⁻⁶**, verdict `FALSA`).
   `LEVOBUPIVACAINE (HYDROCHLORIDE)` has `314` consensus genes (`acc = 52.72%`, `ms = 50.97%`) and
   `0` `single_cell_only` genes, explaining `n = 94` (`72.36%`) vs `n = 95` (`72.30% [56.19,
   83.20]`, IQR 27.01). On raw Kekulized Tahoe SMILES, `bf16` retains more consensus genes (`274.0`
   vs `235.0` in `NF4`) and shows **no statistically significant difference** against paired
   `mean-shift` (67.17% `[57.83, 80.12]`, IQR 22.28; median paired Δ **+0.00 pp**, `[−3.41, +5.39]`,
   IQR 8.80 pp, `47/47/1`, Wilcoxon `p = 0.5450`, NS).

2. **Large-scale reproduction of Lee (2026) on Kekulized SMILES (`n = 95`, `precision_jaccard_paired.py --dataset tahoe --pair-by cell`, `RISK §37`):**
   `intra_bf16 = 0.5630` `[0.4060, 0.6701]` (`n = 285`), `intra_nf4 = 0.5496` `[0.3795, 0.6469]`
   (`n = 284`), **`inter = 0.4842`** `[0.3055, 0.6128]` (`n = 1,138`; Mann-Whitney
   q<sub>BH</sub> = **6.75 × 10⁻⁷** vs `bf16`, q<sub>BH</sub> = **3.80 × 10⁻⁵** vs `NF4` in its own
   Jaccard family). Against wet-lab truth on **Kekulized** SMILES, raw `1c` shows no significant
   difference (+0.91 pp, `[−2.05, +3.91]`, Wilcoxon `p = 0.0651`, NS), whereas under 3-cell
   consensus `NF4` exceeds `bf16` by **+2.22 pp** (`74.70%` vs `72.30%`, IQR `[−0.46, +6.56] pp`,
   95% bootstrap CI `[+1.02, +3.07] pp`, **66/29/0**, exact Wilcoxon `p = 1.895 × 10⁻⁶` /
   asymptotic `p = 3.953 × 10⁻⁶`; no TOST equivalence test performed; §3.5, Limitation 7).

3. **SMILES representation non-invariance and canonical `mean-shift` benchmarks (`scripts/smiles_invariance_control.py`; `RISK §28–§30, §35.4, §38.2`):**
   `Tahoe-100M` stores **Kekulized** SMILES (uppercase `C=C`), whereas RDKit canonicalizes them to
   **aromatic** SMILES (lowercase `c`, `n`; motivated by Hugging Face community discussion #35,
   Section 6). `pyproject.toml` declares RDKit in the PEP 735 `chem` dependency-group (`uv sync
   --group chem`, `rdkit>=2024.3`), `uv.lock` pins **`2026.9.3`** (Zenodo record `24569577`), and
   RDKit is not installed in the Linux CPU audit `.venv` (Limitation 22). All q<sub>BH</sub> values
   below follow `RISK §30`'s precision-separated families (`s28_bf16 m = 5`, `s28_nf4 m = 5`,
   `s29_bf16 m = 4`, `s29_nf4 m = 4`, `s29_cross m = 2`).

    - **Initial `n = 10` pilot (`original` vs `canonical` vs `randomized`, `RISK §28`, `m = 5` per precision):**
      Replacing Kekulized SMILES with RDKit `canonical` SMILES boosts `3c` accuracy by `+16.00 pp`
      `[+11.64, +21.64]` in `bf16` (61.66% `[57.06, 68.63]` → 82.43% `[78.88, 89.20]`, `n_c3 =
      271.5 [221.2, 315.8]`, `ms = 62.34% [51.89, 77.46]`, `10/10`, exact Wilcoxon `p = 0.0020`,
      q<sub>BH</sub> = 0.0098 unrounded / 0.0100 script; vs `mean-shift`: `p = 0.0098`,
      q<sub>BH</sub> = 0.0244; `randomized`: 79.69% `[65.27, 82.76]`, `p = 0.0273`, **borderline
      q<sub>BH</sub> = 0.0456 unrounded / 0.0455 script**) and `+13.63 pp` `[+5.18, +17.03]` in
      `NF4` (68.58% `[58.89, 73.06]` → 82.01% `[78.57, 86.95]`, `n_c3 = 272.0 [248.5, 311.5]`,
      `ms = 63.32% [50.42, 78.07]`, `10/10`, exact Wilcoxon `p = 0.0020`, q<sub>BH</sub> = 0.0098;
      vs `mean-shift`: `p = 0.0137`, q<sub>BH</sub> = 0.0228; `randomized`: 80.94% `[69.17,
      88.24]`, `p = 0.0098`, q<sub>BH</sub> = 0.0228). All four `1c` pilot contrasts remain NS
      (q<sub>BH</sub> = 0.0806–0.6250). **Addendum (`RISK §35.4`):** the pilot hypothesis that
      canonicalization acts exclusively in synergy with 3-cell consensus is **falsified at `n = 95`**,
      where raw `1c` also improves strongly in both precisions.

    - **Full-scale `n = 95` canonical sweep (`570/570` `bf16` and `570/571` `NF4` usable replicates, `0` partial, `RISK §29–§30, §37, §38.2`):**
        - **`bf16` canonical (`n = 95`, `m = 4`):** `3c` reaches **84.96%** `[74.42, 90.58]` (IQR
          16.16, `n_c3 = 303.0 [270.0, 344.5]`) vs `1c` 68.94% `[60.17, 82.05]` (IQR 21.89,
          `n_c1 = 118.0 [72.5, 216.0]`; median paired **+11.08 pp**, `[−0.41, +20.34]`, `69/26/0`,
          Wilcoxon `p = 6.16 × 10⁻⁹`, **q<sub>BH</sub> = 2.46 × 10⁻⁸**), beating paired canonical
          **`mean-shift` 73.42% `[60.05, 86.24]`** (IQR 26.19; `1c` `mean-shift` 73.55% `[62.06,
          81.36]`) by **+5.47 pp** (`[+0.17, +17.46]`, IQR 17.29 pp, `71/23/1`, Wilcoxon `p = 1.02 ×
          10⁻⁷`, **q<sub>BH</sub> = 2.04 × 10⁻⁷**). Paired vs Kekulized `original`: `3c` gains
          **+5.38 pp** (`[+0.19, +25.15]`, 72.30% → 84.96%, `72/22/1`, `p = 4.39 × 10⁻⁷`,
          **q<sub>BH</sub> = 5.85 × 10⁻⁷**); `1c` (`n = 94`) gains **+5.49 pp** (`[−1.04, +15.75]`,
          `63/29/2`, `p = 1.09 × 10⁻⁶`, **q<sub>BH</sub> = 1.09 × 10⁻⁶**).
        - **`NF4` canonical (`n = 95`, `m = 4`):** `3c` reaches **86.14%** `[77.85, 93.44]` (IQR
          15.59, `n_c3 = 270.0 [221.0, 319.0]`) vs `1c` 70.97% `[63.01, 81.90]` (IQR 18.89,
          `n_c1 = 146.0 [85.5, 225.5]`; median paired **+11.86 pp**, `[+1.91, +18.94]`, `75/20/0`,
          Wilcoxon `p = 1.27 × 10⁻¹¹`, **q<sub>BH</sub> = 2.54 × 10⁻¹¹**), beating paired canonical
          **`mean-shift` 72.22% `[59.43, 86.01]`** (IQR 26.58; `1c` `mean-shift` 71.43% `[60.59,
          80.83]`) by **+6.82 pp** (`[+1.85, +21.73]`, IQR 19.88 pp, `77/18/0`, Wilcoxon `p = 3.69 ×
          10⁻¹²`, **q<sub>BH</sub> = 1.48 × 10⁻¹¹**). Paired vs Kekulized `original`: `3c` gains
          **+7.30 pp** (`[−3.81, +21.20]`, 74.70% → 86.14%, `64/31/0`, `p = 3.48 × 10⁻⁶`,
          **q<sub>BH</sub> = 3.48 × 10⁻⁶**); `1c` gains **+6.71 pp** (`[−1.21, +14.59]`, `69/26/0`,
          `p = 7.00 × 10⁻⁸`, **q<sub>BH</sub> = 9.33 × 10⁻⁸**).
        - **Self-consistency & canonical cross-precision (`m = 2` accuracy family; `--dataset tahoe` Jaccard, `RISK §37`):**
          `intra_bf16 = 0.6555` `[0.5556, 0.7505]`, `intra_nf4 = 0.6283` `[0.5038, 0.7167]`,
          `inter = 0.6080` `[0.4733, 0.6951]` (Mann-Whitney q<sub>BH</sub> = **2.43 × 10⁻⁸** vs
          `bf16`, `0.0567` NS vs `NF4` — own Jaccard family); paired `NF4 − bf16` in **canonical**
          `3c` is **+1.78 pp** (`[−0.64, +4.26]`, IQR 4.90 pp, 95% CI `[+1.06, +2.83]`, `64/31/0`,
          exact Wilcoxon `p = 1.42 × 10⁻⁶`, **q<sub>BH</sub> = 2.83 × 10⁻⁶**; distinct from the
          **+2.22 pp** `66/29/0` Kekulized contrast above; canonical `1c` shows no significant
          difference at `+0.62 pp`, `[−2.48, +4.84]`, `51/41/3`, Wilcoxon `p = 0.0745`,
          q<sub>BH</sub> = 0.0745, NS), paired with lower consensus coverage (`270.0` vs `303.0`
          genes).

### 3.12 Decoder zero-expression floor audit (`RISK §31, §35.1, §36.1`): `SUELO_DESCARTADO`

Because `ExpressionDecoder` clips the baseline at zero (`np.maximum(0.0, ctrl_expr +
mean_delta_global)` in `biolab/cellgemma.py`; `delta = (baseline + residual) − ctrl_expr`), negative
shifts are capped while positive shifts are uncapped. I preregistered a five-criterion falsifiable
CPU audit (`scripts/decoder_floor_audit.py`, `RISK §31`) to test whether this mechanism explains
RPE1's primary-endpoint failure. *(The motivating public comment by Michele Ronco carries no
preprint or DOI and is distinct from Pham The Lam et al. `2026.12.06.771668v2`; only the
code-verified mechanism is tested.)*

**Level A (input property, independent of precision; `RISK §31.5`):** median `frac_clip` is
`0.0969` in K562 (`frac_neg_prior_clipped = 0.4166`, `18,238` genes), `0.1960` in HepG2 (`0.6552`,
`18,238`), `0.2502` in RPE1 (`0.7211`, `18,238`), and `0.2630` in Tahoe (`0.5912`, `19,720`). Thus
**C1 = `NO`** (`rpe1/tahoe = 0.9512 < 1.1`; restricted to `18,238`-gene panels, `rpe1/hepg2 =
1.2767`, `INDETERMINADO`) and **C2 = `SI`** (`0.7211 ≥ 0.65` — clipping is real and widespread, not
unique to RPE1).

**Level B (10 distinct cohort × precision evaluations across strictly precision-separated BH-FDR families; `RISK §31.6, §35.1, §36.1, §38.2`):**

| Precision family (`m`) | Dataset | `n` (`n_asym`) | `frac_clip_consenso` med `[Q25, Q75]` | Asym med (`err_down − err_up`) | IQR | Wilcoxon `p` (method) | q<sub>BH</sub> | `ρ(clip, margin)` | Two-sided `p_ρ` |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| **`bf16` (`m = 4`)** | `k562_bf16` | 61 | `0.0066` `[0.0000, 0.0118]` | +0.5572 | `[+0.1028, +0.7480]` | 3.94e-13 (exact) | **7.88e-13** | **+0.5981** | 3.58e-7 |
| **`bf16` (`m = 4`)** | `tahoe_bf16` (`§36.1`) | 95 (93) | `0.0267` `[0.0152, 0.0485]` | **+0.1937** | `[+0.0382, +0.3706]` | **1.85e-15** (exact) | **7.39e-15** | **+0.3280** | **0.0012** |
| **`bf16` (`m = 4`)** | `hepg2_inter35_bf16` | 35 (33) | `0.0386` `[0.0171, 0.0624]` | +0.0791 | `[+0.0108, +0.1676]` | 0.0052 (exact) | **0.0069** | **+0.3432** | 0.0435 |
| **`bf16` (`m = 4`)** | `rpe1_inter39_bf16` | 39 (34) | `0.1047` `[0.0368, 0.1379]` | +0.0263 | `[−0.0181, +0.1242]` | 0.0374 (exact) | **0.0374** | **+0.3253** | 0.0433 |
| **`NF4` `inter` (`m = 4`)** | `k562_nf4` (`§31.6`)† | 61 | *unavailable*† | +0.2324 | *unavailable*† | 3.71e-9 | **7.42e-9** | **+0.4954** | 4.93e-5 |
| **`NF4` `inter` (`m = 4`)** | `tahoe_nf4` | 95 | `0.0229` `[0.0127, 0.0407]` | +0.0950 | `[+0.0112, +0.2597]` | 1.32e-9 (normal) | **5.26e-9** | **+0.1454** | 0.1599 |
| **`NF4` `inter` (`m = 4`)** | `hepg2_inter35_nf4` | 35 (34) | `0.0407` `[0.0261, 0.0614]` | +0.0168 | `[−0.0388, +0.1250]` | 0.3429 (exact) | 0.4571 | **+0.4648** | 0.0049 |
| **`NF4` `inter` (`m = 4`)** | `rpe1_inter39_nf4` | 39 (37) | `0.1220` `[0.0870, 0.1494]` | +0.0014 | `[−0.0427, +0.0293]` | 0.9051 (exact) | 0.9051 | **+0.0289** | 0.8611 |
| **`NF4` `union80` (`m = 4`)**‡ | `hepg2_union80_nf4` | 80 | `0.0415` `[0.0284, 0.0543]` | +0.0006 | `[−0.1297, +0.0712]` | 0.5032 (normal) | 0.6709 | **+0.3505** | 0.0014 |
| **`NF4` `union80` (`m = 4`)**‡ | `rpe1_union80_nf4` | 80 (79) | `0.1172` `[0.0892, 0.1330]` | +0.0000 | `[−0.0657, +0.0436]` | 0.9010 (normal) | 0.9010 | **+0.1312** | 0.2459 |

*†`level_b_k562_nf4.json` and `holdout_k562_cellidx_nf4` reside only on the owner's workstation (`BLOQUEADO_ARCHIVO_AUSENTE`, Section 6; summary statistics recorded in `RISK §31.6`). ‡The `NF4 union80` `m = 4` family pairs `k562_nf4`, `tahoe_nf4`, `hepg2_union80_nf4`, and `rpe1_union80_nf4` (exact same q<sub>BH</sub> for `k562_nf4` and `tahoe_nf4`).*

**Verdict in both `inter` and `union80` `NF4` families: `SUELO_DESCARTADO` (zero-floor hypothesis
rejected; `C1 = NO`, `C2 = SI`, `C3 = NO` in RPE1, `C4 = NO` in RPE1, `C5 = SI` nominally because
all signs are positive though two of four `NF4` domains are near zero).** *Preregistration-vs-code
note (`bf16 m = 4` vs `§31.3`/`§31.6`):* `RISK §31.6` originally reported one `bf16` domain (`k562`,
unadjusted); completing `HepG2`, `RPE1`, and `Tahoe` `bf16` runs yields the `m = 4` `bf16` family
above (`RISK §35.1, §36.1`). In `bf16`, `rpe1_inter39_bf16` gives `+0.0263` (`q<sub>BH</sub> =
0.0374`), so `C3 = SI`; under `RISK §31.3` prose (`C3 = SI` with `C1` or `C4 = NO`) that reads
`SUELO_CONTRIBUYE` (zero-floor partially contributes), whereas
`scripts/decoder_floor_audit.py:274–282` evaluates `C1 = NO ∧ C4 = NO` *before* `C3` and returns
`SUELO_DESCARTADO` in both precisions. In `NF4` (`inter39` and `union80`), `C3 = NO` so code and
prose agree on `SUELO_DESCARTADO`. Directional asymmetry is largest where the model performs *best*
(K562, Tahoe) and absent in RPE1 `NF4` (`+0.0014` / `+0.0000`), and **all ten `ρ(clip, margin)`
estimates across `bf16` (`m = 4`) and `NF4` (`inter` and `union80`) are positive (`+0.0289` to
`+0.5981`)** — the opposite sign to a floor-causes-failure mechanism (Figure 5A–B).

### 3.13 Invariant-echo audit (`RISK §32, §32.7, §35.2, §36.2`): `umbral ≥ 90%` vs `top-1000`

To test whether the consensus filter merely enriches a fixed, input-invariant gene set (Dong et al.
2026), I ran the preregistered out-of-sample split-hash audit (`scripts/invariant_echo_audit.py`,
`RISK §32`; salt `"biolab-eco-invariante-v1"` partitions targets into halves `0` and `1`, estimates
the invariant set `INV` on one half, and scores retained consensus gain on the opposite held-out
half) in two modes: extreme-frequency **`umbral ≥ 90%`** (`F_INV = 0.90`) and **`top-1000`**
(`TOP_INV = 1000`). Criterion 1 (`exceso_frac_inv`) was suspended as a gate prior to running due to
a combinatorial ceiling (`RISK §32.5`). **Corrected second-run harness (`RISK §32.7`; commit lineage
in Section 6):** after the initial run labeled small `n = 35/39` halves `CONSENSO_ES_ECO` even when
`|INV| = 0` or gain *rose* upon exclusion, three fixes were applied without moving any `SI`/`NO`
threshold: (i) only **`ratio ≤ 1/3`** (where `ratio = gain_excl / gain_original` averages the
out-of-sample median paired consensus gain `acc_3c − acc_1c` across `0→1` and `1→0`) triggers
`NO` without requiring `q < 0.05`, whereas `q` only gates the `SI` branch (`ratio ≥ 2/3` and
`q < 0.05`; otherwise `INDETERMINADO`, `scripts/invariant_echo_audit.py:439–446`); (ii) an admission
gate returns `SIN_DATOS` (insufficient baseline signal) when either half's raw original gain has
`p_gain ≥ 0.05`; and (iii) `C2` and `C4` read **`q_activas`** (`q_bh_activas`, column **`q3 (act.)`**
below: BH-FDR over the `m = 3` active Wilcoxon criteria `gain_sin_inv`, `flip_c3`, and `flip_top`,
excluding suspended `C1`; `q4` is the reference 4-test adjustment).

**Preregistered cohorts (`RISK §32.3`: `k562`, `hepg2 inter35`, `rpe1 inter39`, `tahoe`) lead;**
`union80` (`NF4`-only `A–C` non-random prefixes) appears below strictly as a **post-hoc expansion /
sensitivity check** (no `"adequately powered"` cutoff was preregistered). **Under `umbral ≥ 90%`,
zero rows return `CONSENSO_ES_ECO`; under `top-1000`, `tahoe_bf16` (`RISK §36.2`) returns
`CONSENSO_ES_ECO` (`ratio = 0.118`), `tahoe_nf4` returns `CONSENSO_PARCIALMENTE_ECO` (`ratio =
0.648`), and all three CRISPRi domains return `INDETERMINADO_LISTA_CORTA` (`NO_EVALUABLE`).**

| Cohort role | Report (precision separate) | `n` | Mode | Verdict (gloss in §2.5) | `c2` (`ratio`) | `g_excl / g_orig` | `q4` / **`q3` (`q_activas`)** | `c5` med (`<15%`) | `dir0` / `dir1` ovlp (ch.) |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| **Prereg.** | `k562_bf16` | 61 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.913) | +0.0475 / +0.0520 | 0.0478 / **0.0359** | 121.8 (0.0%) | 0.80% / 1.37% (0.01%) |
| **Prereg.** | `tahoe_bf16` (`§36.2`) | 95 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.977) | +0.0531 / +0.0543 | 0.0083 / **0.0063** | 273.5 (0.0%) | 0.35% / 0.32% (0.00%) |
| **Prereg.** | `tahoe_nf4` | 95 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.985) | +0.0947 / +0.0962 | 0.0028 / **0.0021** | 235.0 (0.0%) | 0.40% / 1.11% (0.00%) |
| **Prereg.** | `hepg2_inter35_nf4` | 35 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0502 / +0.0478 | 0.4749 / 0.4749 | 142.0 (0.0%) | 13.58% / 1.46% (0.31%) |
| **Prereg.** | `rpe1_inter39_nf4` | 39 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0542 / +0.0545 | 0.5946 / 0.6620 | 203.5 (0.0%) | 4.55% / 0.00% (0.32%) |
| **Prereg.** | `hepg2_inter35_bf16` | 35 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0422 / +0.0472 | 0.5432 / 0.5822 | 159.8 (0.0%) | 5.37% / 2.32% (0.23%) |
| **Prereg.** | `rpe1_inter39_bf16` | 39 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0247 / +0.0265 | 0.8677 / 0.8755 | 205.5 (0.0%) | 2.76% / 0.00% (0.18%) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4` | 80 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.975) | +0.0603 / +0.0619 | 0.0189 / **0.0141** | 141.5 (0.0%) | 22.03% / 5.74% (0.51%) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4` | 80 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.945) | +0.0794 / +0.0840 | 2.42e-4 / **1.81e-4** | 160.5 (0.0%) | 17.78% / 31.22% (0.50%) |
| **Prereg.** | `tahoe_bf16` (`§36.2`) | 95 | `top-1000` | **`CONSENSO_ES_ECO`** | **`NO` (0.118)** | +0.0064 / +0.0543 | 0.6401 / 0.4815 | 79.5 (0.9%) | 70.41% / 67.82% (3.57%) |
| **Prereg.** | `tahoe_nf4` | 95 | `top-1000` | **`CONSENSO_PARCIALMENTE_ECO`** | `INDETERMINADO` (0.648) | +0.0623 / +0.0962 | 0.3201 / 0.2401 | 63.0 (7.3%) | 70.54% / 71.00% (3.57%) |
| **Prereg.** | `k562_bf16` | 61 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0464 / +0.0520 | 0.4694 / 0.5281 | 16.8 (49.3%) | 91.80% / 78.81% (12.13%) |
| **Prereg.** | `hepg2_inter35_nf4` | 35 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0133 / +0.0478 | 0.4788 / 0.5387 | 17.2 (40.8%) | 90.38% / 79.84% (10.39%) |
| **Prereg.** | `rpe1_inter39_nf4` | 39 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0039 / +0.0545 | 0.3736 / 0.3736 | 33.0 (48.3%) | 64.98% / 95.65% (11.43%) |
| **Prereg.** | `hepg2_inter35_bf16` | 35 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0509 / +0.0472 | 0.8983 / 0.8873 | 20.8 (39.2%) | 82.55% / 76.79% (10.39%) |
| **Prereg.** | `rpe1_inter39_bf16` | 39 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0198 / +0.0265 | 0.7337 / 0.7337 | 35.8 (43.2%) | 66.82% / 94.51% (11.43%) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4` | 80 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | −0.0033 / +0.0619 | 0.9678 / 0.9678 | **6.0 (67.4%)** | **94.92% / 95.61%** (10.39%) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4` | 80 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0918 / +0.0840 | 0.3439 / 0.2579 | **3.0 (76.3%)** | **98.87% / 98.75%** (11.43%) |

*\*`SIN_DATOS` admission gate (`p_gain` raw, worst half): `hepg2_inter35_nf4` `p_gain = 0.5958` (`ratio` pre-gate `1.050`); `rpe1_inter39_nf4` `p_gain = 0.4180` (`0.994`); `hepg2_inter35_bf16` `p_gain = 0.3300` (`0.894`); `rpe1_inter39_bf16` `p_gain = 0.6507` (`0.930`). `tahoe_bf16` `top-1000` splits `0→1: +0.0614 → +0.0194`, `1→0: +0.0472 → −0.0066` (`RISK §36.2`).*

**Criterion 3 cross-domain replication (`invariant_echo_audit.py veredicto`, strictly precision-separated per `RISK §5.1`):**
- **Preregistered `bf16` (`umbral`, `m = 4`: `k562`, `tahoe`, `hepg2_inter35`, `rpe1_inter39`):** **`C3 = SIN_DATOS`** (`n_dominios = 2` evaluable: `k562` and `tahoe` `SI`; `hepg2`/`rpe1` `SIN_DATOS`, below the 3-domain threshold).
- **Preregistered `NF4` (`umbral`, `m = 3`: `hepg2_inter35`, `rpe1_inter39`, `tahoe`):** **`C3 = SIN_DATOS`** (`n_dominios = 1` evaluable: `tahoe` `SI`; `hepg2`/`rpe1` `SIN_DATOS`). *(Mixing `k562_bf16` with `NF4` is explicitly refused by `veredicto`, exit code 2.)*
- **Sensitivity `NF4` (`umbral`, `m = 3`: `hepg2_union80`, `rpe1_union80`, `tahoe`):** **`C3 = SI` (`3/3`, `0` `NO`)** — post-hoc expansion only, non-random `A–C` prefixes in HepG2/RPE1.
- **`top-1000` (`bf16` and `NF4`):** **`C3 = SIN_DATOS`** (`tahoe_bf16` is `NO`; all CRISPRi domains are `NO_EVALUABLE`).

**Required dual reading (`RISK §38.5` post-hoc hierarchy caveat):** `RISK §32.2` preregistered
`umbral ≥ 90%` and `top-1000` on equal footing without designating one as primary; any hierarchy
between the two modes was assigned *post-hoc* after observing the outputs. On the **preregistered**
cohorts under **`umbral ≥ 90%`**, K562 (`bf16`), Tahoe (`bf16`), and Tahoe (`NF4`) return
**`CONSENSO_INDEPENDIENTE`** (`ratio = 0.913, 0.977, 0.985`), HepG2 `inter35` and RPE1 `inter39`
return **`INDETERMINADO` (`SIN_DATOS`)**, and `C3` is **`SIN_DATOS`** in each precision. The
`union80 NF4` sensitivity cohorts also return **`CONSENSO_INDEPENDIENTE`** (`ratio = 0.975, 0.945`).
Under the broader **`top-1000`** mode — which overlaps heavily with the prior (`|mean_shift|`
overlap: `546` K562, `656` HepG2, `696` RPE1, `441` Tahoe genes; `RISK §35.2`) — **`tahoe_bf16`
returns `CONSENSO_ES_ECO` (`ratio = 0.118 ≤ 1/3`, q<sub>activas</sub> `= 0.4815`, `RISK §36.2`),
`tahoe_nf4` returns `CONSENSO_PARCIALMENTE_ECO` (`ratio = 0.648`, q<sub>activas</sub> `= 0.2401`,
`c2 = INDETERMINADO`, `c4 = NO`)**, and K562, HepG2, and RPE1 all collapse into
**`INDETERMINADO_LISTA_CORTA`** (e.g., `67.4%` of HepG2 `union80` and `76.3%` of RPE1 `union80`
targets fall below 15 remaining genes). **A broad-list pan-perturbation echo is therefore NOT ruled
out** (Figure 5C–D, Limitation 20).

![Figure 5. Two-row mechanistic diagnostic audit (bf16 and NF4 kept strictly separate): (A) RISK §31 decoder zero-floor asymmetry (SUELO_DESCARTADO; K562 NF4 median from §31.6) and (B) Spearman rho(frac_clip, margin) positive across evaluated cohorts; (C) RISK §32.7 umbral >= 90% retained consensus gain with active 3-test q_activas (preregistered inter35/inter39 INDETERMINADO/SIN_DATOS; K562/Tahoe/union80 CONSENSO_INDEPENDIENTE; zero CONSENSO_ES_ECO) and (D) top-1000 remaining non-invariant genes vs the 15-gene floor (INDETERMINADO_LISTA_CORTA in K562/HepG2/RPE1; CONSENSO_ES_ECO in Tahoe bf16, CONSENSO_PARCIALMENTE_ECO in Tahoe NF4).](figures/fig5_decoder_floor_and_echo_audit.png)

---

## 4. Discussion

Read together with the preprints that motivated it (Lee 2026 v2, Pham The Lam et al. 2026 v2, Dong
et al. 2026 v1, and Chai & Karniadakis 2026 v1), this audit supports a narrow and bounded
conclusion: CellGemma carries measurable perturbation-specific directional signal inside its own
held-out split, its whole-profile `Pearson Δ` margin in condition-level bulk/pseudobulk evaluation
is roughly eightfold smaller than the published `k = 3` micro-pseudobulk mean in K562 and HepG2 and
negative in RPE1, and while 3-cell consensus reliably improves directional accuracy relative to
single-cell generation, it **does not rule out a broad-list (`top-1000`) pan-perturbation echo**.

The concentration of directional signal is structural, not incidental. The model names on the order
of 400–750 genes out of 18,238 (terminated by density clipping in `33.88%–35.79%` of K562 `bf16`
replicates and `71.37%–90.00%` of HepG2/RPE1 replicates; §2.4) and the decoder assigns the training
mean shift to the rest `[paper M.1.3]`, so two whole decoded vectors resemble each other even when
their named lists differ substantially. That architecture explains why the `mean-shift` prior is
such a strong competitor on whole-profile metrics and why whole-profile metrics obscure what the
autoregressive stage adds. My results localize the model's contribution to three overlapping
subsets: the 50 most consistently named genes, the genes named under all three control cells, and
the genes where the model contradicts the prior. In K562 `top50_named`, the model predicts the true
sign **73.21%** of the time on flips overall (`n = 56`, `[39.38%, 100.00%]`, IQR `60.62 pp`,
`RISK §20`) and **78.5%** in the upper-half `delta_l2` stratum (`RISK §21`). Yet as Limitation 8
and §3.4 show, `100.00%` `Top-50` flip medians in HepG2 and RPE1 rest on only `0.0–1.0` flips per
target (`58/80` zero-flip targets in RPE1 `union80 NF4`) and must never be quoted without their
denominators.

The relation to both the CellGemma report `[paper M.2.2, Table A.5, Table A.9]` and Pham The Lam et
al. (2026 v2) is a contrast of aggregation regimes and splits rather than a single continuum. On
out-of-distribution cohorts, Pham The Lam et al. report CellGemma trailing the `Population
Mean-Shift` prior by `−0.1435` Spearman. In-split, CellGemma `Table A.5` / `Table A.9` evaluates
balanced 50-PC `k`-means micro-pseudobulks of **`k = 3` cells** (scaled to `12,142` counts +
`log1p`) and reports **means** leading `Mean` (`Stage 1`) by **`+0.116`** in K562 (`0.453 − 0.337`),
**`+0.088`** in HepG2 (`0.569 − 0.481`), and **`+0.048`** in RPE1 (`0.605 − 0.557`). Under my
single-row condition-level bulk/pseudobulk protocol (`n = 1` row per target, **medians** across
targets; §3.1), I measure **`+0.0144`** in K562 (`8.06×` smaller; `bf16` `m = 1`, `41/61`,
`p = 0.0099`), **`+0.0109`** in HepG2 (`8.07×` smaller; `NF4` `m = 2`, `24/35`, binomial
`p = 0.0410`, q<sub>BH</sub> `= 0.0819`, NS; Wilcoxon `p = 0.0015`), and **`−0.0158`** in RPE1
(**sign inversion**; `NF4` `m = 2`, `16/39`, `p = 0.3368`, q<sub>BH</sub> `= 0.3368`, NS).

**These numbers are not a series and must not be read as one.** K562's truth is a pseudobulk
log-of-mean, HepG2's and RPE1's are single-cell mean-of-logs with unpublished normalization depths,
and Tahoe-100M A549's is differential expression pseudobulk from `24 h`, `5.0 μM` exposures in 3D
spheroid Mosaic cell villages against plate-matched `0.1% DMSO` vehicle controls (§2.5). Only the
*sign* and the *within-domain* comparison of model against prior are meaningful across domains. Pham
The Lam et al.'s finding that static gene-list attenuation fails to generalize to held-out targets
remains a direct warning against post-hoc per-gene rescaling, which I have not implemented.

The relation to Lee (2026 v2) and Chai & Karniadakis (2026 v1) is confirmation of prompt and
representation sensitivity with partial consensus mitigation. I reproduce the gene-list instability
Lee reports across control cells and across `bf16` vs `NF4` quantization at scale in Tahoe A549
(`n = 95`, `--dataset tahoe`: cross-precision `inter = 0.4842` `[0.3055, 0.6128]`, IQR `0.3072` vs
intra-precision `0.5630` `[0.4060, 0.6701]`, IQR `0.2642` in `bf16` and `0.5496` `[0.3795, 0.6469]`,
IQR `0.2674` in `NF4`; Mann-Whitney q<sub>BH</sub> `= 6.75 × 10⁻⁷` and `3.80 × 10⁻⁵`, `RISK §37`).
Scored on `consensus_3cells` directional accuracy (`n = 95`), `NF4` exceeds `bf16` by a paired
median of **`+2.22 pp`** under Kekulized `PIE_splits` SMILES (`74.70%` vs `72.30%`,
`[−0.46, +6.56] pp`, IQR `7.02 pp`, bootstrap 95% CI `[+1.02, +3.07] pp`, `66/95` positive, `235.0`
vs `274.0` genes, exact Wilcoxon `p = 1.895 × 10⁻⁶`) and **`+1.78 pp`** under RDKit canonical
SMILES (`86.14%` vs `84.96%`, `[−0.64, +4.26] pp`, IQR `4.90 pp`, bootstrap 95% CI
`[+1.06, +2.83] pp`, `64/95` positive, `270.0` vs `303.0` genes, exact Wilcoxon `p = 1.417 × 10⁻⁶`;
§3.5, §3.11). Because no formal two-one-sided equivalence test (`TOST`) was run and gene-set Jaccard
diverges across precisions, these paired CIs quantify directional accuracy differences without
claiming cross-precision equivalence. More broadly, RDKit aromatic canonicalization improves both
paired contrasts cleanly (§3.11, `RISK §38.2`): **canonical vs. Kekulized** raises `3c` accuracy by
**`+5.38 pp`** in `bf16` (`72/22/1`, `p = 4.39 × 10⁻⁷`, q<sub>BH</sub> `= 5.85 × 10⁻⁷`; `84.96%`,
IQR `16.16 pp`, `303.0` genes) and **`+7.30 pp`** in `NF4` (`64/31/0`, `p = 3.48 × 10⁻⁶`,
q<sub>BH</sub> `= 3.48 × 10⁻⁶`; `86.14%`, IQR `15.59 pp`, `270.0` genes), while **canonical vs.
paired `mean-shift`** yields **`+5.47 pp`** in `bf16` (`71/23/1`, `p = 1.02 × 10⁻⁷`, q<sub>BH</sub>
`= 2.04 × 10⁻⁷`; `mean-shift` `73.42%`, IQR `26.19 pp`) and **`+6.82 pp`** in `NF4` (`77/18/0`,
`p = 3.69 × 10⁻¹²`, q<sub>BH</sub> `= 1.48 × 10⁻¹¹`; `mean-shift` `72.22%`, IQR `26.58 pp`),
aligning with Chai & Karniadakis's emphasis on prompt formatting specificity.

Two v1.4–v1.5 controls sharpen the boundaries of the consensus claim. First, in Tahoe A549 (`n = 94`
after excluding `DAIDZIN`, where `Daidzin_5.0uM.json` yielded `5/6` usable replicates in both `1×6`
and `3×2`; §3.10, `RISK §25.3, §34, §38.2`), the paired **DiD `+1.75 pp`** (`[−0.84, +3.60] pp`,
IQR `4.44 pp`, bootstrap 95% CI `[+1.11, +2.33] pp`, `62` positive / `32` negative / `0` zero
differences, exact Wilcoxon `p = 1.934 × 10⁻⁴`; prior shift `−0.11 pp`, `p = 0.6990`) isolates cell
diversity from compute budget (`DIVERSIDAD_CELULAR_CONFIRMADA`), though `3×2` retains `18%` fewer
genes (`239.5` vs `292.5`) and HepG2/RPE1 still lack `1×6` runs. Second, the non-random alphabetical
`A–C` `union80 NF4` expansions (§3.6–§3.7, `RISK §33.2`) confirm that `3c` improves over `1c` across
`76` non-overlapping HepG2 and `79` non-overlapping RPE1 targets, **but expose the prior boundary**:
**RPE1 `union80` shows zero median gain over `mean-shift` (`0.00 pp`, `[−0.62, +0.63] pp`, IQR
`1.25 pp`, asymptotic normal Wilcoxon `p = 0.5559`)**, and HepG2 `union80` becomes non-significant
against `mean-shift` once its 4 `inter35`-overlapping targets are removed (`+0.23 pp`,
`[−0.46, +1.15] pp`, IQR `1.61 pp`, `p = 0.0815`). Thus `3c` reliably denoises *relative to
single-cell generation*, yet outperforming the blind `mean-shift` prior is domain- and
subset-dependent.

Finally, the two CPU mechanistic audits resolve two competing critiques asymmetrically. The decoder
zero-floor hypothesis (§3.12, `RISK §31, §36.1`) is falsified across every evaluated cohort and
precision (**`SUELO_DESCARTADO`**, all ten Spearman `ρ(clip, margin) > 0`, including `tahoe_bf16`
`ρ = +0.3280`, `p = 0.0012`). By contrast, the invariant-echo audit (§3.13, `RISK §32.7, §36.2`)
returns **`CONSENSO_INDEPENDIENTE`** under `umbral ≥ 90%` in preregistered K562 (`bf16`), Tahoe
(`bf16`), and Tahoe (`NF4`) (`ratio = 0.913, 0.977, 0.985`), **`INDETERMINADO` (`SIN_DATOS`)** in
preregistered HepG2 `inter35` and RPE1 `inter39` (leaving preregistered cross-domain `C3 =
SIN_DATOS`), and **`CONSENSO_INDEPENDIENTE`** in post-hoc `union80 NF4`, **but fails to exclude a
broad `top-1000` pan-perturbation echo**: **`tahoe_bf16` returns `CONSENSO_ES_ECO`** (`ratio =
0.118`, q<sub>activas</sub> `= 0.4815`), **`tahoe_nf4` returns `CONSENSO_PARCIALMENTE_ECO`**
(`ratio = 0.648`, q<sub>activas</sub> `= 0.2401`), and K562, HepG2, and RPE1 all collapse into
**`INDETERMINADO_LISTA_CORTA`** (`67.4%–76.3%` of `union80` targets retaining `< 15` genes outside
`top-1000`).

Two methodological controls bound what remains useful. First, even where median margins over
`mean-shift` are modest (`+1.11 pp` K562, `+0.24 pp` RPE1 `inter39` / `0.00 pp` `union80`,
`+1.69 pp` Tahoe Kekulized `NF4`, `+5.47/+6.82 pp` Tahoe canonical `bf16`/`NF4`), `mean-shift` is
structurally incapable of predicting a sign flip (`0%` accuracy whenever a perturbation opposes the
cell-line average), whereas CellGemma reaches `73.21%` on K562 `top50_named` flips (`78.5%` in the
upper-half `delta_l2` stratum). Second, I score `mean-shift` on the **exact same
`consensus_3cells` gene set** for every target, preventing an easy-gene subset artifact in cohorts
that beat the prior while reporting every null outcome plainly.

For practical use: canonicalize drug SMILES with RDKit before inference; inspect named genes rather
than whole decoded vectors; require agreement across multiple control cells (`3×2`); check retained
gene counts, flip denominators, and overlap against frequent pan-perturbation genes (`top-1000`);
expect the clearest signal in strong perturbations; and never extrapolate `3c > 1c` self-consistency
into superiority over a domain prior without a paired baseline test.

---

## 5. Limitations

This section is deliberately exhaustive. Each item is a limitation I have measured or can name
precisely, not a ritual hedge.

1. **Nothing here is validated experimentally.** Every result is *in silico*: model output scored
   against previously published pseudobulk or differential-expression profiles. No prediction in
   this manuscript has been tested at the bench, in any cell line, by me. Statements about
   mitochondrial module response, directional accuracy, or sign recovery describe agreement with an
   archived dataset, not wet-lab confirmation of new biology.

2. **The consensus filter trades recall for precision, and the trade is steep.** In K562 (`n = 60`,
   `bf16`), `3×2` consensus retains a median of **125** genes (`[100, 199]`, IQR `99.0`) out of
   `7,389` shared genes (`1.7%`), versus `302` (`[217, 381]`, IQR `164.0`) named in a single cell.
   In RPE1 `inter39` (`NF4`), the `94.24%` directional accuracy (`[80.02%, 98.33%]`, IQR `18.31 pp`)
   covers a median of **213.0** genes (`[173.5, 234.5]`, IQR `61.0`) out of `8,072` shared genes
   (**`2.6%`** of the measured transcriptome; **211.0** genes, `[189.8, 234.5]`, IQR `44.75`, `2.6%`,
   in `union80`). Filtered consensus accuracy is never comparable to transcriptome-wide accuracy.

3. **RPE1 fails the preregistered primary endpoint, and HepG2 is non-significant on the binomial
   sign test in the `NF4` `m = 2` family.** Keeping `bf16` and `NF4` in separate FDR families
   (`RISK §5.1`), K562 (`bf16` `m = 1`, `41/61`, exact binomial `p = 0.0099`) passes, whereas in
   `NF4` (`m = 2`) HepG2 (`24/35`, exact binomial `p = 0.0410`, **q<sub>BH</sub> `= 0.0819`, NS** at
   `0.05`; Wilcoxon signed-rank `p = 0.0015`, median `+0.0109`) and RPE1 (`16/39`, exact binomial
   `p = 0.3368`, q<sub>BH</sub> `= 0.3368`, NS, median `−0.0158`) do not clear multiplicity
   (homogeneous `bf16` `m = 3` is `BLOQUEADO_ARCHIVO_AUSENTE`). All filtered HepG2 and RPE1
   consensus analyses (including RPE1 `union80`, where `3c − mean-shift = 0.00 pp`, `p = 0.5559`)
   are exploratory subgroup analyses.

4. **HepG2 is hepatoblastoma (ATCC HB-8065), not primary hepatocyte, and RPE1 is
   hTERT-immortalized.** "Multi-tissue" in this manuscript denotes four immortalized human cell
   lines (K562, HepG2, hTERT-RPE1, and A549), three of them transformed. No claim about healthy
   human physiology, hepatic drug metabolism, or tissue-level pharmacokinetics follows from these
   cell-line cohorts.

5. **Sample sizes are modest subsets with explicit target exclusions, not the full published
   benchmarks.** Preregistered cohorts comprise `n = 61` (`60` paired in `3×2` `3c vs 1c`), `35`,
   and `39` CRISPRi targets plus `n = 95` (`94` paired in `M = 6` and Tahoe `bf16` `3c vs 1c`) Tahoe
   A549 unseen drugs, supplemented by `n = 80` alphabetical `A–C` sensitivity cohorts in HepG2 and
   RPE1. Five specific exclusions apply: (a) **`LARS`** was excluded from the 36-target HepG2 3-fold
   intersection (`36 → 35`) due to an old HGNC alias absent from `kg_sentences.json` (`RISK §23.1`);
   (b) **`CDC6`** was excluded from K562 `bf16` `3c vs 1c` (`61 → 60`) because it yielded
   `n_consensus_3cells = 100` and **`n_single_cell_only = 0`** (`RISK §38.2`), and **`ATP5ME`
   (`ATP5MK`)** lacks a DepMap 24Q4 column (`61 → 60` in the essentiality check; Section 6, not
   named in `RISK §35.4`); (c) **`DAIDZIN`** (`Daidzin_5.0uM.json`) was excluded from the Tahoe
   `NF4` `3×2` vs `1×6` control (`95 → 94`) because it yielded only `5/6` usable replicates in both
   `1×6` (`7` zero-gene unusable in `12` attempts) and `3×2` (`[2, 2, 1]`, `18` unusable in `23`
   attempts; `RISK §25.3, §34, §38.2`); and (d) **`LEVOBUPIVACAINE (HYDROCHLORIDE)`** was excluded
   from Tahoe `bf16` Kekulized `3c vs 1c` (`95 → 94`) because it yielded `n_consensus_3cells = 314`
   and **`n_single_cell_only = 0`** (`RISK §38.2`).

6. **Ground-truth profiles lack adjusted per-gene `p`-values and use distinct normalizations and
   exposure geometries across domains.** Where published benchmarks select DE genes by FDR, I
   substitute the top 200 genes by `|Δ|` (`top200_real`) and declare the substitution (§2.5).
   Furthermore, K562 truth is a log-of-mean bulk profile, HepG2 and RPE1 truths are single-cell
   means of pre-logged counts with unpublished depth scaling, and Tahoe-100M A549 truth
   (`tahoe_a549_5uM_truth.parquet`) is pseudobulk differential expression from **`24 h`, `5.0 μM`**
   compound exposures in **3D spheroid Mosaic cell villages** against plate-matched **`0.1% DMSO`**
   vehicle controls (§2.5). Absolute `Pearson Δ` values are therefore non-comparable across domains.

7. **Cross-precision comparisons carry no formal equivalence test (`TOST`) and exhibit significant
   gene-list drift (`RISK §27, §33.1, §37`).** Sentinel `lfc_spearman` / `sign_agr_named` audits use
   `n = 5` (HepG2/RPE1) and `n = 9` (Tahoe), while full paired `bf16` vs `NF4` consensus runs cover
   HepG2 (`n = 35`), RPE1 (`n = 39`), and Tahoe A549 (`n = 95`). None performs `TOST`, and K562
   lacks local `NF4` replicate JSONs (`BLOQUEADO_ARCHIVO_AUSENTE`; §6). In Tahoe A549 (`n = 95`,
   `--dataset tahoe`), cross-precision consensus Jaccard is significantly lower than intra-precision
   stability under both Kekulized SMILES (`0.4842` `[0.3055, 0.6128]`, IQR `0.3072` vs `0.5630`
   `[0.4060, 0.6701]`, IQR `0.2642` / `0.5496` `[0.3795, 0.6469]`, IQR `0.2674`, q<sub>BH</sub>
   `= 6.75 × 10⁻⁷` / `3.80 × 10⁻⁵`) and RDKit canonical SMILES (`0.6080` `[0.4733, 0.6951]`, IQR
   `0.2218` vs `0.6555` `[0.5556, 0.7505]`, IQR `0.1950` / `0.6283` `[0.5038, 0.7167]`, IQR
   `0.2130`, q<sub>BH</sub> `= 2.43 × 10⁻⁸` / `0.0567`). On `consensus_3cells` directional accuracy
   (`n = 95`), paired `NF4 − bf16` medians are `+2.22 pp` under Kekulized SMILES (`74.70%` vs
   `72.30%`, `[−0.46, +6.56] pp`, IQR `7.02 pp`, bootstrap 95% CI `[+1.02, +3.07] pp`, `66/95`
   positive, `235.0` vs `274.0` genes, exact Wilcoxon `p = 1.895 × 10⁻⁶`) and `+1.78 pp` under
   canonical SMILES (`86.14%` vs `84.96%`, `[−0.64, +4.26] pp`, IQR `4.90 pp`, bootstrap 95% CI
   `[+1.06, +2.83] pp`, `64/95` positive, `270.0` vs `303.0` genes, exact Wilcoxon `p = 1.417 ×
   10⁻⁶`). These CIs apply solely to consensus directional accuracy in Tahoe A549 and do not
   establish precision equivalence or general `NF4` superiority.

8. **`sign_agreement` is saturated near `1.0` and Top-50 flip medians in HepG2/RPE1 have tiny
   per-target denominators (`RISK §35.3`).** `sign_agreement` is excluded from all inference. On
   balanced `3×2` batches (`scripts/sign_flip_eval.py`, migrated to `read_truth()` in `RISK §36.3`),
   `RPE1 inter39` (`bf16`/`NF4`) `Top-50` `100.00%` medians rest on a median of **`1.0`** flip per
   target (`19/39` zero-flip targets; pooled `170/174 = 97.70%` and `155/158 = 98.10%`); `RPE1
   union80 NF4` `Top-50` `100.00%` rests on median **`0.0`** flips per target (`58/80` zero-flip
   targets; pooled `147/155 = 94.84%`), while `consensus_3cells` drops to `89.13%` (Wilcoxon
   `p = 0.0791`, NS); and `HepG2 union80 NF4` `Top-50` `100.00%` rests on median **`1.0`** flip per
   target (`39/80` zero-flip targets; pooled `126/160 = 78.75%`).

9. **Fixed-cell batches understate replicate variance, and density clipping dominates generation
   stopping in HepG2 and RPE1.** The K562 single-cell batch (§3.1) reuses cell 0 across replicates,
   capturing only `T = 0.7` sampling noise; varying the control cell drops top-K Jaccard from `0.34`
   to `0.26` (§3.2). Across evaluated CRISPRi batches (§2.4), density clipping (`cortada-densidad`)
   stops `33.88%–35.79%` of K562 `bf16` replicates (`eos`: `39.89%`; `tope-genes`: `24.32%–26.23%`)
   and `71.37%–90.00%` of HepG2/RPE1 replicates (`eos`: `9.05%–20.09%`; `tope-genes`: `0.21%–8.55%`),
   whereas Tahoe drug batches record `n_usable` without per-replicate `stop_reason` strings in their
   batch schema.

10. **Self-consistency across replicates is not biological accuracy.** §3.2 quantifies agreement
    across control cells; directional accuracy claims rely solely on paired evaluations against held-
    out empirical profiles (§3.1, §3.3–§3.7, §3.9–§3.13).

11. **Condition-level `Pearson Δ` margins differ in both aggregation unit and estimator from
    CellGemma `Table A.5` / `Table A.9`.** CellGemma evaluates balanced 50-PC `k`-means
    micro-pseudobulks of **`k = 3` cells** (scaled to `12,142` counts + `log1p`) and reports
    **means (± s.e.m.)** across held-out perturbations (`[paper M.2.2, Table M.4, Table A.5, Table
    A.9]`), yielding `Stage 2 − Mean` margins of **`+0.116`** in K562 (`0.453 − 0.337`),
    **`+0.088`** in HepG2 (`0.569 − 0.481`), and **`+0.048`** in RPE1 (`0.605 − 0.557`). My primary
    protocol scores **`n = 1` condition-level bulk/pseudobulk vector per target** over all shared
    genes (`7,389` in K562, `8,802` in HepG2, `8,072` in RPE1) and reports **medians**, yielding
    **`+0.0144`** in K562 (`8.06×` smaller), **`+0.0109`** in HepG2 (**`8.07×`** smaller), and
    **`−0.0158`** in RPE1 (**sign inversion**). Additional contributors (DE gene-set selection,
    replicate count, and unpublished normalization depths) remain open; I neither claim to replicate
    `Table A.5` under its `k = 3` micro-pseudobulk estimator nor claim to have refuted it.

12. **Ordering of equal-expression genes in the official `Source:` sentence is not reproducible**
    from the released control-cell arrays (`0/100` cells under either secondary-sort rule; §2.1). I
    consume the official sentence verbatim (`source_sentence: "oficial_si_existe"`). Although the
    measured effect on K562 `Pearson Δ` is null at matched replicate count, this gap between my
    reconstruction and the authors' preprocessing remains unresolved.

13. **A silent batch-generation bug produced a `4 + 2 + 0` cell split in an early K562 `3×2` run**
    (`RISK §13.5`), deterministic across all 61 targets, before being caught by provenance audit and
    regenerated cleanly. I report it because silent quota skew is an operational hazard in multi-cell
    sampling pipelines.

14. **The 400-gene cap in §3.1 is retained only for K562 legacy comparability and confers no
    advantage.** The truncation sweep (`RISK §10.1`) shows median `Pearson Δ` margin rising
    monotonically with prefix length up to uncapped output.

15. **Decoder one-hot task index ordering is inferred from checkpoint metadata rather than formal
    documentation**, and the `0.405` K562 split-half ceiling is cited from the CellGemma report
    rather than re-estimated from raw single-cell splits.

16. **DepMap essentiality controls are underpowered, `ACH-002464` is an aneuploid derivative, and
    `delta_l2` by DepMap stratum remains uncomputed.** With `n = 35–60` targets,
    `Spearman(gene_effect, margin)` is negative and non-significant in all three lines (`K562
    ACH-000551`: `ρ = −0.1672`, `p = 0.2018`, `n = 60`, `RISK §35.4`; `HepG2 ACH-000739`: `−0.185`,
    `p = 0.286`, `n = 35`; `RPE1 ACH-002464`: `−0.150`, `p = 0.363`, `n = 39`), and HepG2
    `partial_spearman(delta_l2, margin | DepMap)` is `−0.1006` (`p = 0.617`, NS; `RISK §23.1`). That
    reflects low statistical power rather than proof of independence. In HepG2 non-essential targets
    (`n = 13`), consensus accuracy (`62.17%`) shows a non-significant `+0.00 pp` paired median
    difference (`[−0.88, +1.89] pp`, `p = 0.3281`, NS) against its paired `mean-shift` baseline
    (`62.03%`), and in RPE1, **`ACH-002464` corresponds to `RPE1-SS6` (`CVCL_C8DS`)**, a
    reversine-treated aneuploid derivative (trisomy 7) rather than parental `hTERT-RPE1`
    (`CVCL_4388`). Stratified `delta_l2` by DepMap class remains pending
    (`MEDICIONES_PENDIENTES.md` §3).

17. **Single operator, two GPUs, no independent laboratory replication.** All batches were generated
    and analyzed by one investigator across one cloud NVIDIA L4 (`bf16`) and one local RTX 5070
    (`NF4`). Cross-hardware `bf16` vs `NF4` runs test numerical stability, not independent code
    re-implementation.

18. **Non-random alphabetical `A–C` prefix sampling and exclusively `NF4` precision in `union80`
    (`HepG2` & `RPE1`).** Both `union80` cohorts (`AATF → CDC123` in HepG2, `AASDHPPT → CCDC115` in
    RPE1; `RISK §33.2`) are deterministic alphabetical prefixes of `PIE_splits` fold unions run
    **only in `NF4`** (no paired `bf16` `union80` batches exist). They overlap preregistered
    `inter35` on **4** HepG2 targets (`ACTR8, ASF1B, CCDC115, CCDC174`, leaving `76` disjoint
    targets) and `inter39` on **1** RPE1 target (`CCDC115`, leaving `79` disjoint targets), and
    cannot be treated as unbiased random samples of the 822-gene or 967-gene fold unions.

19. **`RPE1 union80` shows zero median gain over `mean-shift` (`Δ = 0.00 pp`, `p = 0.5559`), and
    disjoint `HepG2 union80` (`n = 76`) is non-significant against `mean-shift` (`p = 0.0815`).**
    While `3c` improves strongly over `1c` on RPE1 `union80` (`+8.58 pp`, `[+1.39, +13.11] pp`, IQR
    `11.72 pp`, asymptotic normal Wilcoxon `p = 8.11 × 10⁻¹¹`), its paired difference against
    `mean-shift` is `0.00 pp` (`87.55%` vs `85.20%`, `[−0.62, +0.63] pp`, IQR `1.25 pp`; `31`
    positive, `38` negative, `11` zero differences; asymptotic normal Wilcoxon signed-rank
    `p = 0.5559`; disjoint `n = 79` without `CCDC115`: `0.00 pp`, `[−0.62, +0.67] pp`, IQR
    `1.29 pp`, `p = 0.4937`). Disjoint HepG2 `union80` (`n = 76` without `ACTR8, ASF1B, CCDC115,
    CCDC174`) likewise yields `+0.23 pp` (`[−0.46, +1.15] pp`, IQR `1.61 pp`, `p = 0.0815`, NS) over
    `mean-shift`.

20. **Preregistered cross-domain `C3` is `SIN_DATOS`, and broad-list (`top-1000`) pan-perturbation
    echo is confirmed in Tahoe `bf16`, partial in Tahoe `NF4`, and indeterminate in CRISPRi (`RISK
    §32.7, §35.2, §36.2`).** Under `umbral ≥ 90%`, preregistered K562 (`bf16`), Tahoe (`bf16`), and
    Tahoe (`NF4`) return `CONSENSO_INDEPENDIENTE` (`ratio = 0.913, 0.977, 0.985`), whereas
    preregistered HepG2 `inter35` and RPE1 `inter39` return `INDETERMINADO` (`SIN_DATOS`), leaving
    preregistered `C3 = SIN_DATOS` in each precision (`union80 NF4` reaches `C3 = SI` only as a
    post-hoc `A–C` sensitivity check). Under `top-1000`, **`tahoe_bf16` returns `CONSENSO_ES_ECO`**
    (`ratio = 0.118 ≤ 1/3`, q<sub>activas</sub> `= 0.4815`), **`tahoe_nf4` returns
    `CONSENSO_PARCIALMENTE_ECO`** (`ratio = 0.648`, q<sub>activas</sub> `= 0.2401`, `c2 =
    INDETERMINADO`, `c4 = NO`), and K562, HepG2, and RPE1 all return
    **`INDETERMINADO_LISTA_CORTA`** (`67.4%` of HepG2 `union80` and `76.3%` of RPE1 `union80`
    targets retaining `< 15` genes). **Broad-list pan-perturbation echo is not ruled out.**

21. **Matched-compute `1×6` single-cell controls are absent in HepG2 and RPE1.** The `M = 6`
    diversity-versus-compute test (§3.10) has been executed only in Tahoe A549 (`NF4`, `n = 94`);
    HepG2 and RPE1 `1×6` GPU runs remain pending (`MEDICIONES_PENDIENTES.md` §6).

22. **Software-environment constraints, unpinned Hugging Face Hub downloads, and local-only raw
    files.** `RDKit 2026.9.3` lives in the PEP 735 `chem` group (`uv sync --group chem`) and
    `torch` lives in `requirements-gpu.txt` outside `uv.lock`. In `biolab/cellgemma.py`,
    `hf_hub_download(model_id, filename)` is currently called without an explicit `revision=`
    parameter; SHA-256 digests of the cached Hub files, commit/PR lineage, Zenodo DOI records, and
    the three file categories absent from the CPU audit checkout (`BLOQUEADO_ARCHIVO_AUSENTE`) are
    documented in §6.

---

## 6. Data and code availability

All code, preregistrations, truth-table SHA-256 manifests, and CPU audit reports live in the public
repository `cellular_study_v1` (`https://github.com/luisfelixglz-gitgud/cellular_study_v1`), with
every preregistration and dated audit log recorded sequentially in
`RISK_ASSESSMENT_AND_MITIGATION.md` (**`§1–§38`**: `§1–§35` preregistrations and v1.0–v1.4 cohort
audits; `§36.1–§36.3` `tahoe_bf16` floor/echo closure and 10-script `read_truth()` migration; `§37`
`--dataset tahoe` Jaccard header reconciliation; `§38` v1.5 statistical and provenance
reconciliation annex). `DATASET_VERSION = 3.2.0` (`biolab/dataset.py`); target lists reside in
`shared_data/gene_sets/`.

- **Zenodo DOI hierarchy and forum erratum:**
  - **Concept DOI (resolves to latest version):** `https://doi.org/10.5281/zenodo.25264110`
  - **Versioned v1.0 record DOI (2026-12-16):** `https://doi.org/10.5281/zenodo.25264111`
  - **Versioned v1.1 record DOI (2026-12-16):** `https://doi.org/10.5281/zenodo.25292964`
  - **Public erratum note:** `docs/forum_erratum_v1.5.md` prepares the public erratum for Google AI
    Developers Forum thread `#214512`, clarifying (i) the `25264110` / `25264111` / `25292964` DOI
    lineage, (ii) the independent attribution of `doi:10.64898/2026.12.06.771668` to **Pham The Lam
    et al.** (distinct from Michele Ronco's unarchived forum commentary), and (iii) the bounded v1.5
    consensus and broad-list echo conclusions.
- **Git commit, branch, and pull-request lineage:**
  - `PR #78`: K562 DepMap 24Q4 essentiality check (`n = 60`, `ATP5ME → ATP5MK` missing).
  - `PR #107`: matched-compute `1×6` vs `3×2` (`M = 6`) evaluation harness.
  - `PR #136`–`PR #139`: `scripts/audit_workflow.py` (`docs/AUDIT_WORKFLOW.md`) and standalone
    13-language `Virtual Cell Studio` (`docs/studio/index.html`, `docs/studio/README.md`).
  - `PR #141` (commit `4d79fc2`): `scripts/invariant_echo_audit.py` active 3-test BH correction
    (`q_activas`), `top-1000` `< 15`-gene `INDETERMINADO_LISTA_CORTA` gate, and `EXIT 2`
    cross-precision refusal.
  - `PR #140` (commit `c2d5c32`): v1.4 manuscript integration and 5-figure pipeline.
  - `PR #142` (commit `f3fed65`): `tahoe_bf16` Level B zero-floor and invariant-echo completion
    (`RISK §36.1–§36.2`) plus migration of all ten evaluation scripts from `read_bulk_truth()` to
    `read_truth()` (`RISK §36.3`).
  - `PR #143` (commit `0b304b1`): explicit `--dataset tahoe` Jaccard provenance audit (`RISK §37`).
  - Superseded unmerged draft `PR #144` (branch `fix/v1.4-prose-sync`, commit `0dbbf7e3beac` —
    noting that dotted-zero monospace rendering in v1.4 PDF OCR caused external tools to read the
    leading `0` as a Greek theta glyph or drop it to `dbbf7e3beac`), superseded by v1.5 branch
    `agy/v1-5-audit-pr1`.
- **Reproducible PDF, figure, and CPU audit pipelines:**
  - `scripts/build_preprint_pdf.py` compiles `docs/preprint/PREPRINT_DRAFT.md` to A4 PDF using
    outline TrueType fonts (`Liberation Serif` / `Liberation Sans` / `Liberation Mono` with
    `DejaVu` math-glyph fallback) and stamps commit SHA, Python-Markdown version, and Chromium
    version; `tests/test_build_preprint_pdf.py` enforces glyph extraction and Abstract parenthesis
    balance.
  - `scripts/generate_preprint_figures.py` regenerates Figures 1–5 (300 DPI PNG, Matplotlib `Agg`)
    from JSON audit outputs; `scripts/audit_workflow.py` executes end-to-end CPU audits with strict
    precision separation.
  - Hugging Face Hub discussion `#35` (`https://huggingface.co/google/cellgemma-e4b/discussions/35`)
    documents the SMILES canonicalization sensitivity report (§3.11); ORCID `0009-0009-3354-2248` is
    linked in the manuscript header.
- **SHA-256 provenance manifest and Hugging Face snapshot:** `RISK_ASSESSMENT_AND_MITIGATION.md`
  `§24.4`, `§25.3`, `§26–§31.6`, `§35.5`, and `§38.4` record verified SHA-256 digests for all four
  truth files (`K562_gwps_raw_bulk_01.h5ad`, `nadig24_hepg2_preprocessed.h5ad`,
  `replogle22_rpe1_preprocessed.h5ad`, `tahoe_a549_5uM_truth.parquet`), sorted `tahoe_canonical_n95`
  directory digests, batch ZIP archives (distinguishing complete `80/80` RPE1 `union80` SHA-256
  `130262a1…9d2` from superseded partial `67/80` `e67c28de…f09`), and cached
  `google/cellgemma-e4b` snapshot `6212145e0131d3744171739ea5232afc6aaa7c76` (`controls_sample.json`
  and `decoders/*/mean_delta_global.json`; pinning `revision=` in `biolab/cellgemma.py` is tracked
  for a separate PR). Canonical SMILES reproduction requires `RDKit 2026.9.3` (`uv sync --group
  chem`).
- **Files residing on owner workstation outside the CPU audit checkout
  (`BLOQUEADO_ARCHIVO_AUSENTE` — zero figures estimated):**
  1. `out/holdout_k562_cellidx_nf4/*.json` — raw K562 `NF4` replicates (blocks K562 `NF4`
     stopping-rate breakdown and K562 paired `bf16` vs `NF4` `precision_jaccard_paired.py`).
  2. `out/decoder_floor_reports/level_b_k562_nf4.json` and
     `out/decoder_floor_reports/level_a_*.json` — per-target K562 `NF4` zero-floor asymmetry IQR and
     raw Level A JSON reports (summary medians recorded in `RISK §31.5–§31.6`).
  3. `out/confirmacion_hepg2_nf4.json`, `out/confirmacion_rpe1_nf4.json`,
     `out/confirmacion_hepg2_bf16.json`, and `out/confirmacion_rpe1_bf16.json` — per-target
     HepG2/RPE1 whole-profile `Pearson Δ` IQRs and RPE1 Wilcoxon `p` (summary medians `+0.0109` and
     `−0.0158` recorded in `RISK §23.1–§23.2`).

## 7. References

1. Lee OK. *Rank correlation conceals the numerical instability of gene lists reported by
   virtual-cell models.* bioRxiv `2026.12.05.771555v2`, posted 2026-12-10.
   `doi:10.64898/2026.12.05.771555`
2. Pham The Lam, Nguyen Dinh Ky, Dang Dinh Phuc Duy, Nguyen Dang Linh Chi, Pham Cam Phuong.
   *Mechanistic out-of-distribution audit of static-prior anchoring and post-hoc calibration in
   CellGemma.* bioRxiv `2026.12.06.771668v2`, posted 2026-12-14. `doi:10.64898/2026.12.06.771668`
3. Replogle JM, Saunders RA, Pogson AN, et al. Mapping information-rich genotype-phenotype
   landscapes with genome-scale Perturb-seq. *Cell* 2022 Jul 7;185(14):2559–2575.e28.
   `doi:10.1016/j.cell.2022.05.013` (`K562_gwps_raw_bulk_01.h5ad`,
   `replogle22_rpe1_preprocessed.h5ad`).
4. Nadig A, Replogle JM, Pogson AN, Murthy M, et al. *Transcriptome-wide analysis of differential
   expression in perturbation atlases.* *Nat Genet* 2025 May;57(5):1228–1237.
   `doi:10.1038/s41588-025-02169-3` (`nadig24_hepg2_preprocessed.h5ad`).
5. Liberzon A, et al. The Molecular Signatures Database Hallmark gene set collection.
   *Cell Syst* 2015;1(6):417–425. `doi:10.1016/j.cels.2015.12.004`
6. Broad Institute DepMap Public 24Q4 (`CRISPRGeneEffect_24Q4.csv`): K562 `ACH-000551`
   (`CVCL_0004`), HepG2 `ACH-000739` (`CVCL_0027`), and `ACH-002464` (`RPE1-SS6`, `CVCL_C8DS`,
   reversine-treated aneuploid derivative used as proxy because parental `hTERT-RPE1` `CVCL_4388`
   is absent from DepMap).
7. Wang E, Mahmoudieh P, Zhou W, Zhu D, Alber S, et al. (Google DeepMind & University of
   Pennsylvania). *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma.*
   Technical report released 2026-12-01 (cited as `[paper M.x]` / `[paper Table A.x]`); bioRxiv
   `2026.12.02.770332v1`, posted 2026-12-07. `doi:10.64898/2026.12.02.770332` (weights on Hugging
   Face Hub `google/cellgemma-e4b`).
8. Arc Institute. *PIE_splits* perturbation benchmark splits (`replogle_wdataset/unseen_pert` and
   `tahoe_wdataset/unseen_pert`).
9. Zhang J, et al. (Tahoe Therapeutics [formerly Vevo Therapeutics] & Arc Institute). *Tahoe-100M:
   A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Gene Function and Cellular
   Modeling.* bioRxiv `2025.02.20.639398v3`, posted 2025-05-10. `doi:10.1101/2025.02.20.639398`
   (A549 5.0 μM, 24 h 3D spheroid Mosaic cell villages vs plate-matched 0.1% DMSO control;
   pseudobulk DE truth `tahoe_a549_5uM_truth.parquet`).
10. Landrum G, et al. *RDKit: Open-source cheminformatics*, version **`2026.9.3`** (Zenodo record
    `https://zenodo.org/records/24569577`; PEP 735 `chem` dependency-group pinned in `uv.lock`,
    install via `uv sync --group chem`, used to generate the `canonical` and `randomized` SMILES of
    §3.11).
11. `google/cellgemma-e4b` Hugging Face community discussion #35, *SMILES canonicalization during
    CellGemma training and sensitivity to equivalent SMILES representations*,
    https://huggingface.co/google/cellgemma-e4b/discussions/35.
12. Dong Y, Li M, Yin M, et al. *Prior, not prediction: what a cell-perturbation foundation model
    returns for cadmium.* bioRxiv `2026.12.07.771870v1`, posted 2026-12-09.
    `doi:10.64898/2026.12.07.771870`
13. Chai Z, Karniadakis GE. *Asking the Cell-Response Language Model CellGemma: Prompt Coverage,
    Specificity and Inference Cost.* bioRxiv `2026.12.11.773294v1`, posted 2026-12-14.
    `doi:10.64898/2026.12.11.773294`
