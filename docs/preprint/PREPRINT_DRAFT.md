# Named-gene consensus across control cells recovers directional signal that virtual-cell benchmarks do not expose: an independent audit of CellGemma across four biological domains

**Preprint v1.4 (2026-12-23) — Zenodo concept DOI: `https://doi.org/10.5281/zenodo.25264111`. Every number
in this file is traceable to versioned code on `main` (PR #141, `4d79fc2`) / branch
`agy/v1-4-0-preprint-update` (PR #140) and to `RISK_ASSESSMENT_AND_MITIGATION.md` (hereafter RISK,
§1–§35), with SHA-256 provenance for raw generation directories, batch archives, truth tables, and
local Hugging Face snapshot inputs (§24.4, §25.3, §26–§35).**

Author: Luis Fernando Felix Gonzalez (ORCID: `0009-0009-3354-2248`).
Repository: `https://github.com/luisfelixglz-gitgud/cellular_study_v1`. `DATASET_VERSION = 3.2.0`
(`biolab/dataset.py`).

---

## Abstract

Generative virtual-cell models are evaluated with profile-level correlations, but they are used
through the gene lists they name. We report an independent, preregistered audit of CellGemma
(`google/cellgemma-e4b` plus the per-dataset `ExpressionDecoder`) on the authors' own held-out
split (Arc `PIE_splits`, `replogle_wdataset/unseen_pert` and `tahoe_wdataset/unseen_pert`, Table M.2
cell 3), across four biological domains (`n = 229` consensus-evaluable official perturbations; `230`
total generated): K562 (chronic myeloid leukemia, `n = 61` total / `n = 60` paired `3c vs 1c`),
HepG2 (hepatoblastoma, ATCC HB-8065, `n = 35`), hTERT-RPE1 (non-transformed retinal pigment
epithelium, `n = 39`), and Tahoe-100M A549 (lung adenocarcinoma, `n = 95` unseen small-molecule
drugs at 5.0 µM). Against a cell-line mean-shift prior, CellGemma wins on the preregistered primary
endpoint (Pearson Δ margin) in K562 (41/61 targets, exact sign test p = 0.0099, median margin
+0.0144) and in HepG2 (24/35, Wilcoxon p = 0.0015, exact sign test p = 0.0410, median margin
+0.0109), but **not** in RPE1 (16/39, exact sign test p = 0.3368, NS, median margin −0.0158). The
margin in K562 is approximately eightfold smaller than the margin published for the same split.

Two mechanisms separate signal from noise rather than enlarging it. First, the identity of the
control cell supplied in the prompt changes which genes the model names: pairs of replicates drawn
from one control cell agree more than pairs drawn from different cells (top-K Jaccard 0.336 vs
0.260 in bf16 and 0.338 vs 0.255 in NF4; both FDR q < 0.0001 on independent batches). Second,
restricting the output to genes named under all three control cells is a filter with a measured
cost: in K562 (`bf16`) it raises median directional accuracy from 62.26 % to 69.47 % (median paired
difference +5.22 pp, 44/60 targets, q_BH = 4.84 × 10⁻⁵) while retaining 125 vs 302 genes; in
Tahoe-100M A549 (`NF4`) it yields a median paired gain of +9.41 pp (73/95 drugs, q_BH = 8.05 × 10⁻⁷),
falsifying the preregistered hypothesis that the gain is merely a discard-fraction artifact. In a
matched-compute control (`M = 6`, `n = 94` Tahoe `NF4` drugs), 3-cell diversity (`3×2`) beats
single-cell repetition (`1×6`) by +1.26 pp head-to-head (57/94, exact Wilcoxon p = 0.0223), and
crucially yields a paired difference-in-differences `(3×2 − ms) − (1×6 − ms)` of **+1.75 pp**
(95 % CI `[+1.11, +2.33] pp`, 62/32/0, exact Wilcoxon p = 1.93 × 10⁻⁴) with negligible prior shift
(−0.11 pp, p = 0.6990), despite retaining 18 % fewer genes (239.5 vs 292.5).

Full `bf16` batches for HepG2 (`n = 35`) and RPE1 (`n = 39`) confirm modest consensus margins over
mean-shift (`+0.58 pp`, q_BH = 0.0286 and `+0.41 pp`, q_BH = 0.0030, respectively), while paired
`NF4`-versus-`bf16` audits across all 95 Tahoe drugs reproduce raw list drift (q = 6.12 × 10⁻⁷ /
2.43 × 10⁻⁵) with **no loss of directional accuracy detected under 3-cell consensus** (+2.22 pp,
95 % CI `[+1.02, +3.07] pp`, 66/95, exact Wilcoxon p = 1.89 × 10⁻⁶ / asymptotic p = 3.95 × 10⁻⁶;
neither formal equivalence nor proof of general superiority). Expanding HepG2 and RPE1 in `NF4` to
non-random alphabetical `A–C` prefixes (`union80`, `n = 80` each; `4` and `1` overlapping targets,
respectively) reproduces strong `3c − 1c` gains (HepG2: +6.42 pp, p = 4.20 × 10⁻⁷; **RPE1: 87.55 %
vs 71.53 %, +8.58 pp, 63/80, p = 8.11 × 10⁻¹¹**) but exposes the prior boundary: **RPE1 `union80`
ties the paired mean-shift prior (85.20 %, Δ = 0.00 pp, 31/38/11, p = 0.5559)**, and HepG2
`union80` loses significance vs mean-shift when its 4 overlaps are removed (+0.23 pp, p = 0.0815).
Replacing Tahoe Kekulized SMILES with RDKit aromatic canonical SMILES (`n = 95`, both precisions
kept separate) raises `3c` accuracy to 84.96 % in `bf16` (median paired +5.38 pp vs Kekulized,
q_BH = 5.85 × 10⁻⁷) and 86.14 % in `NF4` (+7.30 pp, q_BH = 3.48 × 10⁻⁶). Two preregistered
mechanistic audits bound these claims: the decoder zero-expression floor does **not** explain RPE1's
failure (**`SUELO_DESCARTADO`**, all ten Spearman ρ(clip, margin) positive across separate `bf16` (`m = 4`)
and `NF4` families), and under the corrected PR #141 harness (`RISK §32.7`), removing extreme invariant genes (≥ 90 %
frequency) yields **`CONSENSO_INDEPENDIENTE`** in preregistered K562 (`bf16`), Tahoe (`bf16` and `NF4`),
**`INDETERMINADO`** (`SIN_DATOS`) in preregistered HepG2 `inter35` and RPE1 `inter39` (so cross-domain
`C3` replication is `SIN_DATOS`), and **`CONSENSO_INDEPENDIENTE`** in sensitivity `union80 NF4` (`3/3`
with Tahoe `NF4`); the `top-1000` diagnostic returns **`CONSENSO_ES_ECO`** in Tahoe `bf16` (`ratio = 0.118`,
`RISK §36.2`), **`CONSENSO_PARCIALMENTE_ECO`** in Tahoe `NF4` (`ratio = 0.648`, `q_activas = 0.2401`),
and **`INDETERMINADO_LISTA_CORTA`** in K562, HepG2, and RPE1
(98.8 %–98.9 % overlap leaving median 3.0 genes in RPE1 `union80`), so a broad-list echo is not
ruled out. We release the preregistrations, the gene lists, the failure modes, the interactive
13-language Virtual Cell Studio, and the SHA-256 provenance manifest.

---

## 1. Introduction

Virtual-cell models predict transcriptional responses to perturbations that were not in their
training data. CellGemma is a two-stage system: a Gemma-family language model emits a ranked,
signed list of gene symbols, and a small per-dataset `ExpressionDecoder` maps sign, rank and list
length into a per-gene log-fold change, assigning the training-set mean shift to every gene the
model did not name `[paper M.1.3]`. The published benchmark for the cell "unseen perturbation in a
seen cell line" reports, in K562, a Pearson Δ of 0.453 for CellGemma against 0.337 for a
population mean-shift prior `[paper Table A.9]`.

Three recent preprints frame how such numbers should be read.

Lee (2026) reports that, for a generative perturbation model, changing numerical precision leaves
rank correlation above 0.94 in every input cell while the named gene set changes, with Jaccard
agreement near 0.30 on motor-neuron inputs and 0.52 on K562 inputs; the author concludes that rank
correlation conceals the numerical instability of the lists users actually act on
(`doi:10.64898/2026.12.05.771555`, v2, posted 2026-12-10).

Pham et al. (2026) report a preregistered out-of-distribution audit of CellGemma across five human
cohorts (225,517 cells, 63 units). They find that the Stage-2 decoders improve on Stage-1 tokens
(+0.0392 Spearman r, FDR = 0.0009) yet that CellGemma trails a population mean-shift prior by
−0.1435 and an Ensembl-mapped Geneformer by −0.1540 (both FDR < 0.0001), with low internal
self-consistency (Jaccard = 0.1121) and gene-permutation collapse; uncertainty-gated calibration
helps, while static gene-list attenuation does not generalize to held-out vital-organ genes
(`doi:10.64898/2026.12.06.771668`, v2, posted 2026-12-14).

Dong et al. (2026) further ask whether apparent chemical-perturbation signal reflects a fixed
pan-perturbation output set rather than input-specific prediction: on the chemical arm of CellGemma
they report that a median of 58 % of predicted downregulated genes (76 % under a second decoder) fall
inside a fixed set of 1,000 genes regardless of input, against a random baseline of 5.1 %
(`doi:10.64898/2026.12.07.771870`, v1, posted 2026-12-09). In parallel, Chai & Karniadakis (2026)
examine prompt coverage, specificity, and inference cost of CellGemma
(`doi:10.64898/2026.12.11.773294`, v1, posted 2026-12-14).

Together, these reports bracket the question we address. Pham et al. measure CellGemma far outside
its training distribution and find it losing to the prior. The published benchmark measures it inside
its own split and reports it winning by 0.116. Our audit sits in the second regime — the authors'
own held-out split, the authors' own truth source — and asks a narrower question than either: does
the model beat the prior at all there, by how much, which part of its output carries the signal,
and do proposed failure mechanisms (decoder zero-floor clipping or an input-invariant gene echo)
explain the observed pattern. We did not attempt to reproduce the published benchmark, and we do
not.

Our contribution is threefold and deliberately modest:

1. An independent, preregistered margin against the mean-shift prior on the official held-out
   split across four biological domains (K562, HepG2, hTERT-RPE1, and Tahoe-100M A549), expanded
   in v1.4 with full `bf16` batches for HepG2 and RPE1 and `n = 80` `NF4` expansions (`union80`,
   with non-random sampling caveats and failure modes reported alongside the wins).
2. An independent measurement of named-list instability on a second axis — the identity of the
   control cell in the prompt — in two numerical precisions and four biological domains. This
   **confirms** the phenomenon Lee (2026) reports; it does not resolve it.
3. A control-cell consensus filter whose benefit, cost, matched-budget diversity control (including
   paired difference-in-differences), representation dependence (SMILES), and mechanistic audits
   (`RISK §31` decoder zero-floor and `RISK §32` invariant-echo tests) are all reported plainly.

---

## 2. Methods

### 2.1 Model and inference contract

`google/cellgemma-e4b` with the per-dataset `ExpressionDecoder` (`biolab/cellgemma.py`).
Sampling is stochastic at T = 0.7 `[paper M.1.2, M.4.1]`; the technical report specifies no top-p,
top-k, seed or repetition penalty, and we add none. Generation is never greedy. Each replicate is
a fresh stochastic sample; a row of our dataset is admissible as clean only if its sampling comes
from real stochastic inference with at least `MIN_SAMPLES_CLEAN` replicates
(`biolab/dataset.py`), never from synthetic noise or Monte Carlo over a deterministic formula.
Requesting scientific mode without a GPU, weights or `torch` raises `InferenceUnavailable` rather
than falling back to a surrogate.

The prompt carries a `Source:` line listing the top `SOURCE_TOP_K = 1000` expressed genes of one
control cell, taken verbatim from the `prompt_sentence` field published with the control-cell
sample, and a `Mean Global prediction:` line computed from the per-cell-line prior. Reconstructing
the `Source:` line ourselves from the expression vector reproduced the published line for 0 of 100
cells, because the cut at 1,000 genes falls inside a block of ties whose order is not a function
of (expression, index) in the published file; 16 of 1,000 genes differed. We therefore consume the
published sentence as contract data rather than inferring it (RISK §12). The effect of this
correction on the K562 margin was measured and is null at matched replicate count
(median paired difference +0.0000, Wilcoxon p = 0.7001; RISK §15.3).

### 2.2 Precisions, and the rule that keeps them apart

Two numerical precisions were run: bfloat16 on a cloud L4, and NF4 (double quantization,
bfloat16 compute; `biolab/inference.py`) on a local RTX 5070 with 12 GB. **Results from different
precisions are never written to the same run directory, never merged into the same JSON report,
never pooled in the same BH-FDR family, and never averaged.** Every batch quoted below is
identified by its precision, and the only precision-to-precision comparisons in this manuscript are
the explicitly paired calibrations of §3.5, §3.11, and §3.12/§3.13 cross-batch reporting (where
`bf16` and `NF4` remain in separate tables and separate FDR families; RISK §5.1, §30, §33, §35).
This is an invariant of the project, not a presentational choice.

### 2.3 Target selection and held-out split

Targets come from Arc's `PIE_splits`, `replogle_wdataset/unseen_pert` (CRISPRi) and
`tahoe_wdataset/unseen_pert` (small molecules), which correspond to the published "unseen
perturbation in a seen cell line" cell `[paper Table M.2, cell 3]`. In `replogle_wdataset`, the
subdirectory names the cell line **held out** from the fold, so the targets for line *X* are the
union of the test lists of the other lines' folds.

- **K562**: fold union 838 genes, 768 with measurable effect in the truth source, from which
  **61** were drawn at random with seed 20261213, fixed in writing before generation (RISK §8).
  Four HGNC aliases were audited and resolved (CD3EAP→POLR1G, FGFR1OP→CEP43, VARS→VARS1,
  WDR61→SKIC8).
- **HepG2 (`inter35`)**: fold union 822 genes, three-fold intersection 36; **35** targets evaluated
  (`LARS` excluded as an old HGNC alias absent from `kg_sentences.json`, RISK §23.1).
- **hTERT-RPE1 (`inter39`)**: fold union 967 genes, three-fold intersection **39** targets
  evaluated (RISK §23.2).
- **Tahoe-100M A549**: **95** unseen small-molecule drugs at 5.0 µM in lung adenocarcinoma `A549`
  (`tahoe.CVCL_0023`), taken from `pie_splits_tahoe_a549_unseen_pert.json` (RISK §22 & §24).
- **v1.4 `union80` expansion batches (`NF4`, non-random `A–C` alphabetical prefixes; RISK §33.2):**
  to test whether the small intersection sizes (`n = 35/39`) drove HepG2/RPE1 behavior, we evaluated
  the first 80 alphabetically ordered genes of each fold union in `NF4`: **HepG2 `union80`**
  (`AATF → CDC123`, `n = 80`, overlapping `inter35` on **4** targets: `ACTR8`, `ASF1B`, `CCDC115`,
  `CCDC174`; `76` new) and **RPE1 `union80`** (`AASDHPPT → CCDC115`, `n = 80`, complete `80/80`
  archive, overlapping `inter39` on **1** target: `CCDC115`; `79` new). Because these are
  **deterministic alphabetical `A–C` prefixes, NOT random draws**, they must not be extrapolated as
  unbiased estimates of the full 822-gene or 967-gene unions.

Crucially, K562 used a *random draw from an effect-filtered pool*, HepG2/RPE1 `inter` used the
*deterministic three-fold intersection*, HepG2/RPE1 `union80` used *deterministic alphabetical `A–C`
prefixes*, and Tahoe-100M A549 evaluated all 95 unseen small molecules in the split. The multi-domain
result is therefore a replication of the *test* across tissues and modalities, not of a single
uniform *sampling procedure*.

### 2.4 Control cells, replicates and the 3 × 2 design

Six replicates per target, distributed over three control cells, two replicates per cell, with the
assignment `cells[seed mod n_cells]` so that a seed resumed after a disconnection falls in the
same cell. Three cells with two replicates each yield 3 within-cell and 12 between-cell pairs per
target; six cells with one replicate each would yield no within-cell pair and the two variance
terms could not be separated (RISK §11.1). The K562 reference batch (`holdout_k562_oficial`, bf16)
predates this design and uses a **single fixed control cell with six replicates**; the 3 × 2 design
was run as a separate batch (`holdout_k562_cellidx`, `4 + 2 + 2 = 8` replicates/target after the
RISK §13.5 repair, with the primary reading balanced to the first two usable replicates per cell,
`3 × 2 = 6`) in both precisions, and the two are not merged.

In v1.4, complete `3 × 2` (`6/6` usable replicates per target) batches were added for **HepG2
`inter35 bf16`** (`n = 35`), **RPE1 `inter39 bf16`** (`n = 39`), **HepG2 `union80 NF4`** (`n = 80`),
and **RPE1 `union80 NF4`** (`n = 80`, superseding an earlier partial `67/80` archive, RISK §33.2 &
§35.5). To separate control-cell diversity from sample-size variance reduction at matched compute
(`M = 6`), we ran a preregistered single-cell control in Tahoe A549
(`holdout_tahoe_a549_cell0_m6_nf4`, `cell_idx = 0`, 6 replicates per drug; both `3×2` and `1×6`
Tahoe `NF4` directories hold `94×6 + 1×5` usable replicates, leaving **`n = 94` strictly balanced
drugs** after excluding `DAIDZIN`; RISK §25, §34). Matched `1×6` single-cell controls remain
absent for HepG2 and RPE1 (Limitation 21).

A first run of the K562 3 × 2 design silently produced a 4 + 2 + 0 split, because the stopping
condition counted usable replicates globally rather than per cell; cell 2 was empty in all 61
targets, deterministically. The bug, the diagnosis and the per-cell quota that fixes it are
documented in RISK §13.5. All 3 × 2 results below come from the repaired batches, with the
analysis restricted to the **first two usable replicates of each cell in seed order**, a rule
fixed in writing before any margin was inspected. Cross-precision audits (`n = 5` sentinels
extended in v1.4 to full `n = 35` HepG2 and `n = 39` RPE1 `bf16` vs `NF4`; initial `n = 9` Tahoe
sentinels extended in v1.2 to **95/95** paired `bf16` sweep, RISK §26–§27, §33.1) plus a
preregistered SMILES invariance control (`n = 10` Tahoe drugs across `original`, RDKit `canonical`,
and RDKit `randomized` SMILES in both `bf16` and `NF4`, RISK §28, extended to the full `n = 95`
RDKit `canonical` sweep in both precisions, RISK §29–§30) verified deterministic seed resumption,
precision sensitivity, and representation dependence.

### 2.5 Truth, scoring and statistics

Ground truth for CRISPRi is pseudobulk per target, normalized to a 12,142-count library and natural
`log1p`, with the control taken as the mean of the non-targeting pseudobulks `[paper M.2.2, M.3.3.2]`:
`K562_gwps_raw_bulk_01.h5ad` (Replogle 2022), `nadig24_hepg2_preprocessed.h5ad` (8,802 shared
genes) and `replogle22_rpe1_preprocessed.h5ad` (8,072 shared genes). Ground truth for Tahoe-100M
A549 is pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`, 3,179,153 rows from
shards `00000–00020`, `missing_truth = 0`, `NaN = 0`). The CRISPRi truth sources are **not built
with the same operator**, and this bounds what can be compared. `K562_gwps_raw_bulk_01.h5ad` is a
pseudobulk with one row per perturbation whose values are mean counts per cell, so a condition's
profile is the *log of a mean*. The HepG2 and RPE1 files are single-cell AnnData already normalized
and in `log1p`, whose native aggregation is a *mean of logs*; the two operators differ by Jensen's
inequality (on cells of 0, 4 and 2 in `log1p`, the mean gives 2.00 and the log of the mean 3.04).
The single-cell files can be brought close to the K562 construction without raw counts, since `expm1`
inverts `log1p` exactly (`biolab/truth_bulk.py`, `pseudobulk="log_of_mean"`); the reverse is
impossible, because the K562 file is already averaged and its cells cannot be recovered. We write
**approximately harmonized** and not *harmonized*, deliberately: the equivalence needs two
assumptions, that `X` is `log1p` of depth-normalized counts with no further rescaling or
variable-gene selection, and that the depth matches K562's 12,142. These files publish no depth, so
`log_of_mean` reproduces the K562 construction **up to an unknown scale factor**, which `log1p`
being non-linear does not cancel in the delta (`biolab.truth_bulk.profundidad_implicita` tests
both assumptions directly on the file). Accordingly, we do not claim cross-tissue harmonization
and restrict cross-domain comparisons to sign and within-tissue model-versus-prior contrasts.

Named lists are truncated at 400 genes with the `cero_por_lista` rank convention, both constants
fixed before generation (RISK §7.2). A truncation sweep subsequently falsified the hypothesis that
this cap drives the result: the median margin is monotone increasing with list length and the
uncapped setting is equal or better (RISK §10.1). The cap is retained for comparability with the
preregistered test, and we state that it confers no advantage.

Statistics are non-parametric throughout: medians and IQR; two-sided exact binomial sign test as
the preregistered primary for K562 Pearson Δ; Wilcoxon signed-rank (`biolab.recovery.wilcoxon_signed_rank`
exact method vs `scipy.stats.wilcoxon` asymptotic normal — reconciled explicitly where both appear,
e.g. §3.5) and Mann-Whitney as secondary; Benjamini-Hochberg FDR (`biolab/analytics.py:bh_fdr`)
over the real family of tests inside each precision and section; Spearman for monotone association,
with permutation p-values (10,000 shuffles, seed 0) where the null is not analytic. Missing values
are `None`/`NaN` and never an invented 0.0 or 1.0. For software provenance, the Linux CPU audit
environment runs Python 3.12.16 with `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `pyarrow 26.0.1`,
`anndata 0.13.5`, and `h5py 3.16.0` (matching `uv.lock`). `torch 2.15.0+cpu` was installed separately
in the Linux audit `.venv` — it is **not** declared in `pyproject.toml` or `uv.lock` (the GPU/PyTorch
stack lives in `requirements-gpu.txt`; a clean `uv sync --locked` environment skips the 3 `torch`-gated
tests). `RDKit` is declared in the PEP 735 `chem` dependency-group (`pyproject.toml`:
`[dependency-groups] chem = ["rdkit>=2024.3"]`, pinned at **`2026.9.3`** in `uv.lock`, Zenodo record
`24569577`; install with `uv sync --group chem`, not `pip install .[chem]`) and is **not installed**
in the Linux CPU audit `.venv` (Limitation 22).
Figures are rendered with Matplotlib (`Agg`) via `scripts/generate_preprint_figures.py`.

---

## 3. Results

### 3.1 K562: the model beats the prior on the official split, by an eightfold smaller margin

Batch `holdout_k562_oficial`, bf16, single control cell, six replicates, 61/61 targets and 366/366
usable replicates. The preregistered primary endpoint — two-sided sign test on the paired Pearson
Δ margin against the cell-line mean-shift, threshold 39 wins, α = 0.05 — gives **41/61 wins,
p = 0.0099**, median paired margin **+0.0144**, Wilcoxon p < 1 × 10⁻⁴ (RISK §9.2). The secondary
endpoint, DEG R² at k = 20 on absolute profiles, gives 36/61 wins and Wilcoxon p = 0.0303, with a
median margin of +0.0061 against a published difference of +0.024 `[paper Table M.2, cell 3]`
(RISK §15.2).

The effect size, stated without ornament: the published margin for this cell is 0.116
`[paper Table A.9]`, approximately **eight times** our +0.0144. The defensible headline is "our
configuration of CellGemma beats the cell-line prior on the official held-out split, with a margin
far below the published one", and never "we reproduced the report". Twenty targets lose, including
all three mitoribosomal targets in the batch; DepMap essentiality does not explain the losses
(Spearman ρ = −0.1672, p = 0.2018, n = 60, PR #78 / RISK §35.4 — an absence of power, not an
absence of effect).

The margin does not depend on the arbitrary choice of control cell 0 (per-cell medians +0.0066,
+0.0039, +0.0062 in bf16; all pairwise Wilcoxon q ≥ 0.133; RISK §15.1), nor on the corrected
`Source:` sentence (§2.1), nor on NF4 versus bf16 (§3.5).

### 3.2 The control cell changes which genes are named — confirming, not resolving, list instability

Batch `holdout_k562_cellidx`, run independently in bf16 (L4) and NF4 (RTX 5070), 61 targets.
After the RISK §13.5 repair, the batch stores `4 + 2 + 2 = 8` replicates per target; the primary
reading restricts deterministically to the first two usable replicates per cell (`3 × 2 = 6`: 183
within-cell and 732 between-cell pairs). Mann-Whitney with BH FDR over the four replicate-agreement
metrics, preregistered in RISK §11.3:

| Metric | bf16 within | bf16 between | Δ | NF4 within | NF4 between | Δ |
|---|---:|---:|---:|---:|---:|---:|
| `sign_agreement` | 1.0000 | 0.9975 | +0.0025 | 1.0000 | 1.0000 | +0.0000 |
| `jaccard_topk` | 0.3356 | 0.2595 | **+0.0761** | 0.3378 | 0.2548 | **+0.0831** |
| `rank_spearman` | 0.8592 | 0.8129 | **+0.0463** | 0.8643 | 0.8005 | **+0.0639** |
| `lfc_spearman` | 0.9500 | 0.9416 | **+0.0083** | 0.9539 | 0.9485 | **+0.0054** |

The three bold rows pass FDR at q < 0.0001 in both precisions and in both the primary and the
sensitivity reading. `sign_agreement` separates nothing in either precision because it is
saturated at 1.0 and has no range left; we report it and draw nothing from it.

Two readings follow, and we are explicit about which is which.

**Confirmation.** The effect is large where genes are named (Jaccard 0.26 → 0.34, a 30 % relative
change) and small on the decoded vector (`lfc_spearman` +0.008 and +0.005 on a base of 0.95).
That dissociation — stable rank-type metrics over an unstable named list — is the phenomenon Lee
(2026) reports under a change of numerical precision, measured here under a change of control
cell, in two precisions, on independent batches. We regard this as **independent confirmation on a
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

Preregistered in RISK §18 before computation, on `holdout_k562_cellidx` (`bf16`, balanced `3 × 2`
reading). Genes named under all three control cells (`consensus_3cells`) versus genes named under
exactly one (`single_cell_only`). Note a precision correction to v1.3: all **61** targets have
non-empty `consensus_3cells`, whereas `CDC6` had `100` consensus genes and **`0` `single_cell_only`
genes** (`single_cell_only_model_acc = None`), yielding **`n = 60`** paired for `3c vs 1c` and
**`n = 61`** paired for `3c vs mean-shift` (`36` wins, `16` losses, `9` ties):

| Comparison (`bf16`) | `n` | Genes/target (med) | Group medians | Median paired Δ | W/L/T | Wilcoxon `p` | `q_BH` (`m = 2` / cross-dom. `m = 4`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `consensus_3cells` vs `single_cell_only` | 60 | 125 vs 302 | **69.47 %** vs 62.26 % | **+5.22 pp** | **44/16/0** | **2.42 × 10⁻⁵** | **4.84 × 10⁻⁵** / **4.84 × 10⁻⁵** |
| within `consensus_3cells`: model vs mean-shift | 61 | 125 | **69.47 %** vs 67.78 % | **+1.11 pp** | **36/16/9** | **0.0044** | **0.0044** / **0.0087** |

Because median of paired differences differs from the difference of group medians, `+5.22 pp` is
distinct from `69.47 − 62.26 = +7.21 pp`. The filter works, and its cost is explicit: 125 genes
retained where single-cell naming offers 302, i.e. the gain in directional accuracy is bought with
roughly 59 % of the named genes. The second row is the one that matters for attribution and is the
smaller of the two: inside the filtered set the model beats the prior on the exact same genes
(median paired difference +1.11 pp, 95 % CI `[+0.00, +2.33]`, p = 0.0044). A filter that raised
accuracy while leaving no advantage over the prior would be a property of the gene set, not of the
model.

### 3.4 Where the model-specific signal lives

Three preregistered analyses on `holdout_k562_oficial` (`bf16`, `n = 61`) locate the signal.

**Named genes (RISK §17).** Over all named genes (median 570/target) the total directional
accuracy is 64.73 % against the prior's 64.36 % (36/61, q = 0.221, not significant), but the
accuracy of the *residual* δ − prior exceeds chance at 52.64 % (39/61, q = 0.0019). In the 50 most
consistently named genes, total directional accuracy rises from 68.0 % to **72.0 %**
(+4.0 pp, q = 0.0003).

**Sign inversions against the prior (RISK §20; denominators audited in RISK §35.3).** Among genes
where the model contradicts the mean-shift, the fraction where the model is right is **73.21 %**
median (**323/441 = 73.24 %** pooled) in `top50_named` (36/56 targets with flips, 5 zero-flip
targets, q_BH = 0.0033, median **6.0** flips/target [IQR 4.0–10.0], recovering 23.08 % of the genes
the prior gets wrong) and **57.14 %** median (**634/1,051 = 60.32 %** pooled) in `consensus_3cells`
(36/57 targets with flips, 4 zero-flip targets, q_BH = 0.0106, median **14.0** flips/target
[6.0–27.0]). Without filtering (`all_named`), the signal dilutes to 54.17 % median (1,433/2,747 =
52.17 % pooled, 36/61, q_BH = 0.0874, NS, median 37.0 flips/target). As documented in Limitation 8
and RISK §35.3, the analogous `Top-50` `100.00 %` medians in HepG2 and RPE1 rest on far smaller
denominators (median **0.0–1.0** flips/target).

**Biological module response (RISK §16, §19).** On the residual δ − prior, the mitochondrially
encoded module (`MT-*`) is captured with Spearman ρ = +0.4774 (q = 0.0004) and lower absolute
error than the prior in 40/61 targets (q = 0.014). The signal survives excluding directly
mitochondrial and ribosomal targets (ρ = +0.3960, p = 0.0060, n = 48) and partialling out DepMap
K562 gene effect (**ρ_partial = +0.4179, p = 0.0039**, n = 48). The Hallmark ROS module shows no
measurable residual signal (ρ = +0.0807, q = 0.537) and must not be used as a predictive variable
in K562 without new evidence.

**Operating regime (RISK §21).** Stratifying by perturbation strength at the median
`delta_l2` = 4.631: in the lower half the global margin (+0.0036, 20/31, p = 0.0058) and the
mitochondrial residual (ρ = +0.3633, p = 0.0447) survive, but directional accuracy in
`top50_named` (62.0 % vs 62.0 %) and flip precision (54.4 %) do not. In the upper half all four
hold, with `top50_named` accuracy at **92.0 %** against the prior's 72.0 % (p = 0.0006) and flip
precision at **78.5 %** (p = 0.0003). The high-precision regime is therefore the strong-perturbation
regime, and saying otherwise would overstate the result by a factor that the stratification makes
explicit.

### 3.5 Paired NF4-versus-bf16 calibration

Comparing `margin_by_cell_bf16.json` and `margin_by_cell_nf4.json` over 61 K562 targets × 3 cells
(RISK §15.4): per cell, median margin differences +0.0036, +0.0005, −0.0005, all q ≥ 0.615;
averaged over the three cells, difference **+0.0010**, 33/61, p = 0.1378, with strong concordance
in the ranking of targets (Spearman ρ = 0.8473). K562 sign agreement between the two precisions is
99.54 %.

In v1.4, full paired `bf16`-versus-`NF4` calibrations (`scripts/precision_jaccard_paired.py --pair-by cell`,
`TOPE = 400`, RISK §26–§27, §29, §33.1) cover HepG2 (`n = 35`), RPE1 (`n = 39`), and Tahoe A549
(`n = 95`, both Kekulized and canonical SMILES). `lfc_spearman` and `sign_agr_named` come from the
earlier sentinel audits (`n = 5` in HepG2/RPE1, `n = 9` in Tahoe):

| Domain (paired `NF4 − bf16`) | `n` | Sentinel `lfc_spearman` / `sign_agr` | `jaccard_topk` (`intra_bf16` / `intra_nf4` / `inter`) | Jaccard `q_BH` (vs `bf16` / vs `NF4`) | `3c NF4 − bf16` [95 % CI] (`W/L/T`) | Exact `p` (`q_BH m = 2`) |
|---|---:|---|---|---|---:|---:|
| HepG2 `inter35` (CRISPRi) | 35 | 0.9862 / 99.88 % (`n = 5`) | 0.4109 / 0.4165 / 0.3758 | 0.1141 / 0.1533 (NS) | +0.40 pp `[−1.98, +2.08]` (18/17/0) | 0.6680 (0.6680, NS) |
| RPE1 `inter39` (CRISPRi) | 39 | 0.9868 / 100.00 % (`n = 5`) | 0.4676 / 0.4599 / 0.4283 | **0.0160** / 0.0508 (NS) | +0.97 pp `[−0.66, +1.49]` (25/14/0) | 0.1583 (0.3166, NS) |
| Tahoe A549 kekulized (`5 µM`)† | 95 | 0.9740 / 99.16 % (`n = 9`) | 0.5625 / 0.5569 / 0.4898 | **6.12 × 10⁻⁷ / 2.43 × 10⁻⁵** | **+2.22 pp** `[+1.02, +3.07]` (66/29/0) | **1.895 × 10⁻⁶** (3.790 × 10⁻⁶)‡ |
| Tahoe A549 canonical (`5 µM`)† | 95 | — | 0.6627 / 0.6392 / 0.6139 | **3.75 × 10⁻⁸** / 0.0659 (NS) | **+1.78 pp** `[+1.06, +2.83]` (64/31/0) | **1.417 × 10⁻⁶** (2.833 × 10⁻⁶) |

†*Metadata note:* both `precision_jaccard_tahoe_n95.json` and `precision_jaccard_canonical_n95.json`
retain the default header `dataset='k562'` because `--dataset` was omitted at invocation; their
SHA-256 digests certify the archived bytes verbatim including that misleading header string, and the
input directory paths recorded inside each JSON confirm Tahoe `n = 95` inputs (RISK §33.1, §35.5).
‡*Wilcoxon method reconciliation (`Tahoe kekulized`, `n = 95`, `W = 1037.0`):*
`scipy.stats.wilcoxon` default asymptotic normal yields **`p = 3.953 × 10⁻⁶`** (recorded in RISK §27),
whereas `biolab.recovery.wilcoxon_signed_rank` / `scipy` `method="exact"` yields **`p = 1.895 × 10⁻⁶`**.
Raw `1c` ties across all four cohorts (`Tahoe kekulized +0.91 pp, p = 0.0651`; `Tahoe canonical
+0.62 pp, p = 0.0745`; `HepG2 −1.35 pp, p = 0.2449`; `RPE1 −0.94 pp, p = 0.3535`; all NS).

The honest statement of this section is **"no loss of directional accuracy detected under 3-cell
consensus"** — never "list-level equivalence". In Tahoe A549 (`n = 95`), raw top-400 list overlap
drops significantly between precisions (reproducing Lee 2026 at scale), yet under 3-cell consensus
the paired directional difference is positive (+2.22 pp, 95 % CI `[+1.02, +3.07] pp`, 66/29/0,
exact p = 1.895 × 10⁻⁶ / asymptotic p = 3.953 × 10⁻⁶), which rules out degradation on directional
accuracy without being a test of equivalence or proof of general superiority (Figure 3, §3.11,
Limitation 7). In HepG2 and RPE1, raw list drift is smaller (significant only vs `bf16` in RPE1,
q = 0.0160) and paired `3c` accuracy differences are non-significant (`+0.40 pp` and `+0.97 pp`).

![Figure 3. Paired NF4 vs bf16 calibration audit across Tahoe A549 (n = 95 and n = 9 sentinel slopegraph), RPE1 (n = 39), and HepG2 (n = 35): (A) Top-400 Jaccard self-agreement, (B) Tahoe n = 95 paired consensus accuracy difference (+2.22 pp, exact p = 1.89e-6 / asymptotic p = 3.95e-6; no loss of directional accuracy detected), and (C) Tahoe n = 9 sentinel slopegraph.](figures/fig3_nf4_vs_bf16_tahoe_n9.png)

### 3.6 HepG2 (hepatoblastoma, ATCC HB-8065): `inter35` (`NF4` & `bf16`) and `union80` (`NF4`)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset hepg2`, RISK §23.1, §33.1–§33.3),
`3 × 2` balanced, `TOPE = 400`, `cero_por_lista`, against `nadig24_hepg2_preprocessed.h5ad` (8,802
shared genes; `mean_of_log` pseudobulk, declared limitation vs K562).

**Primary `inter35` cohort (`n = 35` of 36 intersection targets; `LARS` excluded as an old HGNC alias):**

- **Global Pearson Δ (`NF4`, RISK §23.1, §33.3):** model 0.4238 vs mean-shift 0.4157, median
  margin **+0.0109**, **24/35 wins**, **Wilcoxon p = 0.0015**, exact two-sided binomial **sign test
  p = 0.0410** (excluding `MT-*` and ribosomal genes: +0.0057, 22/35, Wilcoxon p = 0.0115). Each
  control cell alone loses on global Pearson Δ (`c0 −0.0096`, `c1 −0.0018`, `c2 −0.0103`).
- **`inter35 NF4` (`n = 35`, `n_c3 / n_c1 = 156 / 221.0`):** `3c` 83.12 % vs `1c` 68.58 %, median
  paired difference **+5.85 pp** (95 % CI `[−0.51, +8.97]`, 22/12/1, p = 0.0503, within-cohort
  `q_BH = 0.1006` / cross-domain `m = 4` `q_BH = 0.0503`); `3c` vs paired `mean-shift` 75.78 %,
  **+0.00 pp** (95 % CI `[−0.57, +0.48]`, 17/13/5, p = 0.3286, NS).
- **`inter35 bf16` (`n = 35`, full v1.4 batch, `n_c3 / n_c1 = 168 / 200`):** `3c` 79.41 % vs `1c`
  71.43 %, median paired difference **+0.72 pp** (95 % CI `[−2.56, +5.47]`, 20/15/0, p = 0.2071,
  NS); `3c` vs paired `mean-shift` 76.24 %, **+0.58 pp** (95 % CI `[+0.00, +1.96]`, 20/11/4,
  **p = 0.0143**, `q_BH = 0.0286` within `m = 2`).

**Expanded `union80` cohort (`NF4`, `AATF → CDC123`, `n = 80`, non-random `A–C` prefix; RISK §33.2):**

- `3c` 80.30 % vs `1c` 64.51 % (`n_c3 / n_c1 = 170 / 201.5`), median paired difference **+6.42 pp**
  (95 % CI `[+3.66, +7.92]`, **55/25/0**, **p = 4.20 × 10⁻⁷**, `q_BH = 8.40 × 10⁻⁷`).
- `3c` vs paired `mean-shift` 77.83 %, median paired difference **+0.23 pp** (95 % CI
  `[+0.00, +0.76]`, 40/25/15, p = 0.0459, `q_BH = 0.0459`).
- **Overlap-excluded sensitivity (`n = 76`; removing 4 overlaps `ACTR8, ASF1B, CCDC115, CCDC174`):**
  `3c − 1c` stays **+6.42 pp** (52/24/0, p = 9.64 × 10⁻⁷), whereas **`3c − mean-shift` drops to NS
  (+0.23 pp, 38/24/14, p = 0.0815)**.

**Declared limitation (`M = 6` vs cell diversity):** HepG2 still lacks a matched `1×6` single-cell
control, so the claim remains strictly that *"the 3-cell ensemble wins where each 2-replicate cell
loses"*.

### 3.7 hTERT-RPE1 (non-transformed): global endpoint fails; `union80` ties the prior (`exploratory / post-hoc subgroup`)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset rpe1`, RISK §23.2,
§33.1–§33.3), `3 × 2` balanced, `TOPE = 400`, `cero_por_lista`, against
`replogle22_rpe1_preprocessed.h5ad` (8,072 shared genes; `mean_of_log` declared). **Because RPE1
fails the preregistered primary whole-profile endpoint, all filtered consensus results below are
exploratory, post-hoc subgroup analyses (Limitation 3).**

- **Primary endpoint — global Pearson Δ, unfiltered (`NF4`, `n = 39`):** **the model loses — 16/39
  wins, exact two-sided sign test p = 0.3368 (NS), median margin −0.0158.**
- **`inter39 NF4` (`n = 39`, `n_c3 / n_c1 = 213 / 157.0`, exploratory):** `3c` **94.24 %** vs `1c`
  84.32 %, median paired difference **+4.34 pp** (95 % CI `[+0.55, +8.09]`, 27/12/0, p = 0.0035,
  within-cohort `q_BH = 0.0071` / cross-domain `m = 4` `q_BH = 0.0047`); `3c` vs paired
  `mean-shift` 91.87 %, **+0.24 pp** (95 % CI `[+0.00, +1.27]`, 25/13/1, p = 0.0105, cross-domain
  `q_BH = 0.0140`).
- **`inter39 bf16` (`n = 39`, full v1.4 batch, `n_c3 / n_c1 = 213 / 141`, exploratory):** `3c`
  **93.07 %** vs `1c` 87.36 %, median paired difference **+1.91 pp** (95 % CI `[−0.62, +5.63]`,
  25/14/0, p = 0.0386, `q_BH = 0.0386`); `3c` vs paired `mean-shift` 86.27 %, **+0.41 pp** (95 % CI
  `[+0.00, +1.63]`, 22/10/7, **p = 0.0015**, `q_BH = 0.0030`).
- **Expanded `union80 NF4` (`AASDHPPT → CCDC115`, complete `80/80`, `6/6` reps/target, non-random
  `A–C` prefix; `1` overlap `CCDC115`, `79` new; RISK §33.2):**
    - `3c` vs `1c` (`n_c3 / n_c1 = 211 / 177.5`): **87.55 % vs 71.53 %**, median paired difference
      **+8.58 pp** (95 % CI `[+6.76, +10.41]`, **63/17/0**, **p = 8.11 × 10⁻¹¹**, `q_BH = 1.62 × 10⁻¹⁰`).
    - **`3c` vs paired `mean-shift`: 87.55 % vs 85.20 %, median paired difference 0.00 pp (95 % CI
      `[−0.22, +0.00]`, 31/38/11, p = 0.5559, tie).**
    - **Overlap-excluded sensitivity (`n = 79`, excluding `CCDC115`):** `3c − 1c` is **+8.39 pp**
      (62/17/0, p = 1.52 × 10⁻¹⁰); `3c − mean-shift` stays **0.00 pp** (31/37/11, p = 0.4937, tie).

*(Supersession note: the earlier partial `67/80` RPE1 `union80` archive, SHA-256 `e67c28de…f09`, is
excluded from every table; all figures above come from the complete `80/80` archive, SHA-256
`130262a1…9d2`, RISK §35.5.)*

**Honest boundary:** HepG2 and RPE1 `union80` establish that the consensus filter reliably beats
single-cell generation (`+6.42 pp` and `+8.58 pp`) even on 76–79 new targets, **but beating `1c` is
not beating the prior.** On the expanded `n = 80` non-random `A–C` set, RPE1 loses its exploratory
`inter39` advantage over mean-shift and ties it exactly at `0.00 pp` (31 wins, 38 losses, 11 ties),
while HepG2 falls to NS excluding its 4 overlapping targets (Figure 4).

**Precision-separated HepG2 and RPE1 comparison table (`m = 2` BH-FDR within each cohort):**

| Cohort (precision separated) | `n` | `3c` / `1c` / `ms` med | `n_c3 / n_c1` | `3c − 1c` [95 % CI] (`W/L/T`) | `p` / `q_BH` | `3c − ms` [95 % CI] (`W/L/T`) | `p` / `q_BH` |
|---|---:|---|---:|---|---|---|---|
| HepG2 `inter35` (`bf16`) | 35 | 79.41 / 71.43 / 76.24 % | 168 / 200.0 | +0.72 pp `[−2.56, +5.47]` (20/15/0) | 0.2071 / 0.2071 | **+0.58 pp** `[+0.00, +1.96]` (20/11/4) | **0.0143 / 0.0286** |
| RPE1 `inter39` (`bf16`)* | 39 | 93.07 / 87.36 / 86.27 % | 213 / 141.0 | **+1.91 pp** `[−0.62, +5.63]` (25/14/0) | **0.0386 / 0.0386** | **+0.41 pp** `[+0.00, +1.63]` (22/10/7) | **0.0015 / 0.0030** |
| HepG2 `inter35` (`NF4`) | 35 | 83.12 / 68.58 / 75.78 % | 156 / 221.0 | +5.85 pp `[−0.51, +8.97]` (22/12/1) | 0.0503 / 0.1006 | +0.00 pp `[−0.57, +0.48]` (17/13/5) | 0.3286 / 0.3286 |
| HepG2 `union80` (`NF4`, A–C)† | 80 | 80.30 / 64.51 / 77.83 % | 170 / 201.5 | **+6.42 pp** `[+3.66, +7.92]` (55/25/0) | **4.20e-7 / 8.40e-7** | +0.23 pp `[+0.00, +0.76]` (40/25/15) | 0.0459 / 0.0459 |
| RPE1 `inter39` (`NF4`)* | 39 | 94.24 / 84.32 / 91.87 % | 213 / 157.0 | **+4.34 pp** `[+0.55, +8.09]` (27/12/0) | **0.0035 / 0.0071** | **+0.24 pp** `[+0.00, +1.27]` (25/13/1) | **0.0105 / 0.0105** |
| RPE1 `union80` (`NF4`, A–C)† | 80 | 87.55 / 71.53 / 85.20 % | 211 / 177.5 | **+8.58 pp** `[+6.76, +10.41]` (63/17/0) | **8.11e-11 / 1.62e-10** | **+0.00 pp** `[−0.22, +0.00]` (31/38/11) | 0.5559 / 0.5559 (tie) |

*\*Exploratory / post-hoc subgroup (RPE1 fails primary Pearson Δ endpoint). †Non-random alphabetical `A–C` prefix; excluding overlaps (`4` HepG2, `1` RPE1 `CCDC115`), HepG2 `3c − ms` becomes `p = 0.0815` (NS) and RPE1 `3c − ms` remains `0.00 pp` (`p = 0.4937`).*

![Figure 4. HepG2 and RPE1 expansion boundary test comparing inter (n = 35/39) and union80 alphabetical A-C prefixes (n = 80 each, NF4 separate from bf16 inter reference): (A) absolute median accuracies (1c, mean-shift, 3c), (B) paired 3c - 1c gains, and (C) paired 3c - mean-shift margin exposing the RPE1 union80 0.00 pp tie (31/38/11, p = 0.556).](figures/fig4_union80_prior_boundary.png)

### 3.8 Essentiality control (DepMap 24Q4)

Audited from `main` (`scripts/depmap_strata_baseline.py`, importing `scripts/depmap_essentiality.py`,
RISK §23 & §35.4): DepMap Public 24Q4 `CRISPRGeneEffect_24Q4.csv`, HepG2 `ACH-000739` (`CVCL_0027`)
and **`ACH-002464`** (full coverage: 35/35 and 39/39, no missing genes, nothing imputed).
**Critical cell-line caveat:** Cellosaurus (`CVCL_C8DS`) identifies **`ACH-002464` as `RPE1-SS6`**, a
reversine-treated aneuploid derivative (extra chromosome 7) — **not** parental `hTERT-RPE1`
(`CVCL_4388`), which is absent from DepMap.

**Stratification of 3-cell consensus directional accuracy (`NF4`, `inter`) vs paired `mean-shift`:**

| Line (DepMap ID) | Essential (gene effect ≤ −0.5) | Non-essential (> −0.5) |
|---|---|---|
| HepG2 (`ACH-000739`) | 87.85 % vs 90.08 % (`n = 22`, 11/8, p = 0.5732, NS) | 62.17 % vs 62.03 % (`n = 13`, 6/5, p = 0.3281, NS) |
| `RPE1-SS6` (`ACH-002464`, proxy for `hTERT-RPE1`) | **94.79 % vs 92.62 %** (`n = 27`, 18/9, **p = 0.0076**) | 74.17 % vs 68.95 % (`n = 12`, 7/4, p = 0.5937, NS) |

In both lines, directional accuracy is higher in essential genes than in non-essential genes, and
in `RPE1-SS6` strata the `inter39` consensus filter beats paired `mean-shift` specifically in
essential genes (`p = 0.0076`). In HepG2 non-essential genes (`n = 13`), `62.17 %` essentially ties
paired `mean-shift` (`62.03 %`). Global `Spearman(gene_effect, margin)` correlations across the
three lines are consistent in sign and all underpowered (`K562 ACH-000551`: `ρ = −0.1672`,
`p = 0.2018`, `n = 60`, PR #78 / RISK §35.4; pre-audit `HepG2`: `−0.185`, `p = 0.286`, `n = 35`;
pre-audit `RPE1`: `−0.150`, `p = 0.363`, `n = 39`, `AUDIT §A14`), while HepG2
`partial_spearman(delta_l2, margin | DepMap) = −0.1006` (`p = 0.617`, NS; distinct from K562's
`+0.4179` mitochondrial residual correlation in §3.4). `delta_l2` by DepMap stratum remains
unpopulated (`n = 0`) because `--effect-targets` was omitted (`MEDICIONES_PENDIENTES.md` §3).

### 3.9 Tahoe A549 (pharmacological perturbations, `n = 95` unseen drugs)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset tahoe`, RISK §22 & §24):
NF4, `3 × 2` design, `TOPE = 400`, **95/95 unseen drugs** at 5.0 µM in lung adenocarcinoma `A549`
(`tahoe.CVCL_0023`) from Arc `PIE_splits` (`pie_splits_tahoe_a549_unseen_pert.json`), evaluated
against `Tahoe-100M` pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`, 3,179,153
rows from shards `00000–00020`, `missing_truth = 0`, `NaN = 0`).

**Prefix-length distribution (mandatory per preregistration RISK §22.5):** across `n = 569` usable
replicates (`94×6 + 1×5`), median **400.0** genes, IQR **244.0** (`Q25 = 300`, `Q75 = 544`), min
100, max 1,000 (`309/569 ≥ 400`).

**Preregistered primary endpoint (RISK §22.3–§22.4, written before seeing any of the 95 drugs):**

- `consensus_3cells` vs `single_cell_only` (`TOPE = 400`, balanced 2 rep/cell): **74.70 % vs
  63.16 %**, median paired difference **+9.41 pp** (95 % bootstrap CI `[+5.88, +12.42]`),
  **73/95**, **p = 2.01 × 10⁻⁷**, **`q_BH = 8.05 × 10⁻⁷`**.
- **Preregistered verdict (RISK §22.4): `FALSA`** (`+9.41 pp > +5.22 pp`). The preregistered
  hypothesis predicted a *smaller* gain than K562 (`+5.22 pp`) because the consensus discards fewer
  genes in Tahoe. Falsifying that hypothesis rules out a trivial "discard-fraction" artifact and
  shows that 3-cell consensus isolates reproducible pharmacological signal across cell states.
- `consensus_3cells` vs paired `mean-shift`: **74.70 % vs 67.69 %**, median paired difference
  **+1.69 pp** (95 % CI `[+0.64, +3.18]`), **60/95**, **p = 0.0014**, **`q_BH = 0.0055`**.
- Sensitivity by consensus size: `n_cons ≥ 200` (`n = 61`): `+8.43 pp`, `41/61`, `p = 0.0062`;
  `n_cons < 200` (`n = 34`): `+13.89 pp`, `32/34`, `p = 1.2 × 10⁻⁸`.
- Note on scope: A549 is a lung adenocarcinoma line, so Tahoe extends the modality (small
  molecules, SMILES input) and tissue, while RPE1 (§3.7) remains the non-transformed boundary.

**Cross-domain summary of the four official cohorts (`n = 229` evaluable `3c vs 1c` / `230` total;
`m = 4` BH-FDR across domains solely for multiplicity adjustment — no samples, profiles, or tests
pool `bf16` and `NF4`, RISK §24.3):**

| Domain | Precision | `n` (`3c-1c` / `3c-ms`) | `3c − 1c` med paired [95 % CI] (`W/n`) | `p` / `q_BH` (`m = 4`) | `3c − ms` med paired [95 % CI] (`W/n`) | `p` / `q_BH` (`m = 4`) |
|---|---|---:|---|---|---|---|
| K562 (leukemia, CRISPRi) | `bf16` | 60 / 61 | +5.22 pp `[+2.14, +8.87]` (44/60) | 2.42e-5 / 4.84e-5 | +1.11 pp `[+0.00, +2.33]` (36/61) | 0.0044 / 0.0087 |
| HepG2 `inter35` (hepatoblastoma, CRISPRi) | `nf4` | 35 / 35 | +5.85 pp `[−0.51, +8.97]` (22/35) | 0.0503 / 0.0503 | +0.00 pp `[−0.57, +0.48]` (17/35) | 0.3286 / 0.3286 |
| RPE1 `inter39` (non-transformed, CRISPRi)* | `nf4` | 39 / 39 | +4.34 pp `[+0.55, +8.09]` (27/39) | 0.0035 / 0.0047 | +0.24 pp `[+0.00, +1.27]` (25/39) | 0.0105 / 0.0140 |
| Tahoe A549 (small molecules, 5 µM) | `nf4` | 95 / 95 | **+9.41 pp** `[+5.88, +12.42]` (73/95) | 2.01e-7 / 8.05e-7 | **+1.69 pp** `[+0.64, +3.18]` (60/95) | 0.0014 / 0.0055 |

*\*Exploratory post-hoc subgroup (RPE1 fails global Pearson Δ primary endpoint). Full `bf16` HepG2/RPE1 and `NF4` `union80` cohorts appear in the precision-separated table in §3.7 and Figure 1.*

![Figure 1. Named-gene 3-cell consensus filter across four biological domains (K562, Tahoe A549, HepG2, hTERT-RPE1), strictly faceted into bf16 (top row) and NF4 (bottom row, including non-random union80 A-C prefixes), displaying paired median gains with IQR, 95% bootstrap CI, wins/n, and Wilcoxon p-values.](figures/fig1_four_domains_consensus.png)

### 3.10 Preregistered control (`RISK §25`, closed in `§34`): cellular diversity (`3×2`) vs matched sample size (`1×6`) and paired DiD

To separate **control-cell diversity** from **sample-size variance reduction** (`M = 6` replicates),
we preregistered a matched single-cell control (`holdout_tahoe_a549_cell0_m6_nf4`: `cell_idx = 0`,
`M = 6` replicates across all 95 Tahoe drugs, partitioned into three 2-replicate blocks by seed
order; `RISK §25`). Evaluated deterministically with `scripts/eval_m6_vs_diversity.py` (strictly
balanced **`n = 94`** drugs; `DAIDZIN` excluded for having `5/6` usable replicates in `1×6`;
`94×6 + 1×5` in both arms; median prefix length 400.0 in both arms). In v1.4 (`RISK §34`), we close
the previously pending per-drug **difference-in-differences (DiD)** estimator
`(3×2 − ms) − (1×6 − ms)`:

| Contrast (`Tahoe A549`, `NF4`, `n = 94`) | Med `a` | Med `b` | Med paired diff | IQR | 95 % bootstrap CI | `W/L/T` | Wilcoxon `p` (method) |
|---|---:|---:|---:|---|---|---:|---:|
| `3×2 − 1×6` (raw accuracy) | 74.79 % | 74.92 % | **+1.26 pp** | `[−2.25, +4.47]` | `[+0.39, +2.41]` | 57/37/0 | **0.0223** (exact) |
| `3×2 − mean-shift` (margin) | 74.79 % | 68.57 % | **+1.68 pp** | `[−1.77, +6.78]` | `[+0.58, +2.92]` | 59/32/3 | **0.0021** (normal) |
| `1×6 − mean-shift` (margin) | 74.92 % | 67.94 % | +0.52 pp | `[−3.77, +6.69]` | `[−1.06, +1.87]` | 50/43/1 | 0.2152 (normal, NS) |
| **DiD `(3×2 − ms) − (1×6 − ms)`** | 1.68 % | 0.52 % | **+1.75 pp** | `[−0.84, +3.60]` | **`[+1.11, +2.33]`** | **62/32/0** | **1.934 × 10⁻⁴** (exact) |
| Prior shift `ms(3×2) − ms(1×6)` | 68.57 % | 67.94 % | −0.11 pp | `[−1.53, +1.57]` | `[−0.63, +0.46]` | 45/49/0 | 0.6990 (exact, NS) |
| Retained genes `n_genes` (`3×2` vs `1×6`) | **239.5** | **292.5** | **−43.5** | `[−84.5, −16.25]` | `[−56.5, −36.0]` | 11/81/2 | **1.124 × 10⁻¹²** (normal) |

- **Preregistered verdict (`RISK §25.2`): `DIVERSIDAD_CELULAR_CONFIRMADA`** (`+1.26 pp > +1.0 pp`
  and `p < 0.05`). BH-FDR over the three original hypotheses (head-to-head and each arm vs prior)
  gives `q = 0.0335`, `0.0063`, and `0.2152`.
- **Closure via paired DiD (`RISK §34`):** Because each arm's prior is evaluated on its own gene
  set, subtracting `1×6 − ms` from `3×2 − ms` directly nets out set difficulty without relying on a
  "difference of significance". The paired DiD is **+1.75 pp** (95 % CI `[+1.11, +2.33] pp`; note that `1.68 − 0.52 = 1.16 pp` differs from `+1.75 pp` because the median of paired differences is not the difference of arm medians, as in §3.3,
  **62/32/0**, exact Wilcoxon **p = 1.934 × 10⁻⁴**), while the prior shift between arms is
  indistinguishable from zero (`−0.11 pp`, 95 % CI `[−0.63, +0.46]`, `p = 0.6990`).
- **Remaining caveats stated plainly:** (1) `3×2` retains **18 % fewer genes** than `1×6` (median
  **239.5 vs 292.5**, paired difference `−43.5`, `p = 1.12 × 10⁻¹²`), so selectivity remains part of
  the operating point; (2) the marginal medians are indistinguishable (`74.79 %` vs `74.92 %`,
  `−0.13 pp`), and the raw head-to-head win fraction (`57/94 = 60.6 %`, exact binomial `p = 0.0495`,
  95 % CI `[0.5002, 0.7056]`) barely clears chance; and (3) this control exists **only** in Tahoe
  A549 (`NF4`) — HepG2 and RPE1 still lack `1×6` controls (Limitation 21, Figure 2).

![Figure 2. Preregistered RISK §25 / §34 matched-budget (M = 6) control in Tahoe A549 (NF4, n = 94): (A) 3x2 vs 1x6 paired accuracy scatter (+1.26 pp, p = 0.0223), (B) margin over paired mean-shift, and (C) paired difference-in-differences (3x2 - ms) - (1x6 - ms) (+1.75 pp, 95% CI +1.11 to +2.33 pp, 62/32/0, exact p = 1.93e-4) alongside retained genes (239.5 vs 292.5) and prior shift (-0.11 pp, p = 0.699).](figures/fig2_risk25_diversity_vs_m6.png)

### 3.11 Full 95/95 `bf16` vs `NF4` calibration and SMILES representation non-invariance (`RISK §27–§30`)

Expanding the Tahoe A549 `bf16` run to **all 95/95 unseen drugs** (`570` usable replicates, `0`
partial, L4 without CPU offload; SHA-256 in RISK §27) confirms three findings at full scale:

1. **3-cell consensus holds in full `bf16` (`n = 94` paired `3c vs 1c`, `n = 95` vs `mean-shift`):**
   `consensus_3cells` vs `single_cell_only` rises from 62.57 % to 72.36 % (median paired difference
   **+6.03 pp**, **64/30/0 wins**, Wilcoxon **p = 2.00 × 10⁻⁶**, verdict `FALSA`;
   `LEVOBUPIVACAINE (HYDROCHLORIDE)` had `314` consensus genes and `0` `single_cell_only` genes,
   explaining `n = 94` vs `72.30 %` baseline at `n = 95`). On raw Kekulized Tahoe SMILES, `bf16`
   retains more consensus genes (`274` vs `235` in `multicell_tahoe_nf4_risk22.json` / `239.5` in
   balanced `n = 94`) and ties paired `mean-shift` (`+0.00 pp`, `47/47/1`, `p = 0.5450`, NS).

2. **Large-scale reproduction of Lee (2026) (`n = 95`, `precision_jaccard_paired.py --pair-by cell`):**
   `intra_bf16 = 0.5625` (`n = 285`), `intra_nf4 = 0.5569` (`n = 284`), **`inter = 0.4898`**
   (`n = 1,138`; `q_BH = 6.12 × 10⁻⁷` vs `bf16`, `q_BH = 2.43 × 10⁻⁵` vs `NF4`; already adjusted in
   its own Jaccard family — not double-corrected). Against wet-lab truth, raw `1c` ties (`+0.91 pp`,
   `p = 0.0651`, NS), whereas under 3-cell consensus the paired difference is positive (`74.70 %`
   `NF4` vs `72.30 %` `bf16`, **`+2.22 pp`**, 95 % CI `[+1.02, +3.07]`, **66/29/0**, exact
   `p = 1.895 × 10⁻⁶` / asymptotic `p = 3.953 × 10⁻⁶`), supporting *"no loss of directional accuracy
   detected under 3-cell consensus"* (§3.5, Limitation 7).

3. **SMILES representation non-invariance (Hugging Face `google/cellgemma-e4b` discussion #35;
   `scripts/smiles_invariance_control.py`; `RISK §28–§30`, `§35.4`):**
   `Tahoe-100M` stores **Kekulized** SMILES (uppercase `C=C`), whereas RDKit canonicalizes them to
   **aromatic** SMILES (lowercase `c`, `n`). Note on software version: `pyproject.toml` declares
   RDKit in the PEP 735 `chem` dependency-group (`uv sync --group chem`, `rdkit>=2024.3`), `uv.lock` pins **`2026.9.3`** (Zenodo
   record `24569577`), and RDKit is not installed in the Linux CPU audit `.venv` (Limitation 22).
   All `q_BH` values below follow `RISK §30`'s precision-separated families (`s28_bf16 m = 5`,
   `s28_nf4 m = 5`, `s29_bf16 m = 4`, `s29_nf4 m = 4`, `s29_cross m = 2`; verified against unrounded
   `cmp_*.json` with zero verdict changes, `RISK §35.4`).

    - **Initial `n = 10` pilot (`original` vs `canonical` vs `randomized`, `RISK §28`, `m = 5` per precision):**
      Replacing Kekulized SMILES with RDKit `canonical` SMILES boosts `3c` accuracy by `+16.00 pp`
      in `bf16` (61.66 % → 82.43 %, `10/10`, `p = 0.0020`, `q_BH = 0.0098` unrounded / `0.0100`
      script; vs `mean-shift`: `p = 0.0098`, `q_BH = 0.0244`; `randomized`: 79.69 %, `p = 0.0273`,
      **borderline `q_BH = 0.0456` unrounded / `0.0455` script**) and `+13.63 pp` in `NF4` (68.58 %
      → 82.01 %, `10/10`, `p = 0.0020`, `q_BH = 0.0098`; vs `mean-shift`: `p = 0.0137`,
      `q_BH = 0.0228`; `randomized`: 80.94 %, `p = 0.0098`, `q_BH = 0.0228`). All four `1c` pilot
      contrasts remain NS (`q_BH = 0.0806–0.6250`). **Addendum (`RISK §35.4`):** the pilot phrase
      *"exclusivamente en sinergia con el filtro de consenso de 3 células"* is **falsified at
      `n = 95`**, where raw `1c` also improves strongly in both precisions.

    - **Full-scale `n = 95` canonical sweep (`570` usable replicates per precision, `0` partial, `RISK §29–§30`):**
        - **`bf16` (`n = 95`, `m = 4`):** `3c` reaches **84.96 %** (`303` genes) vs `1c` 68.94 %
          (median paired **+11.08 pp**, `69/26/0`, `p = 6.16 × 10⁻⁹`, **`q_BH = 2.46 × 10⁻⁸`**),
          beating `mean-shift` 73.42 % (**+5.47 pp**, `71/23/1`, `p = 1.02 × 10⁻⁷`,
          **`q_BH = 2.04 × 10⁻⁷`**). Paired vs Kekulized `original`: `3c` gains **+5.38 pp**
          (72.30 % → 84.96 %, `72/95`, `p = 4.39 × 10⁻⁷`, **`q_BH = 5.85 × 10⁻⁷`**); `1c` gains
          **+5.49 pp** (`p = 1.09 × 10⁻⁶`, **`q_BH = 1.09 × 10⁻⁶`**).
        - **`NF4` (`n = 95`, `m = 4`):** `3c` reaches **86.14 %** (`270` genes) vs `1c` 70.97 %
          (median paired **+11.86 pp**, `75/20/0`, `p = 1.27 × 10⁻¹¹`, **`q_BH = 2.54 × 10⁻¹¹`**),
          beating `mean-shift` 72.22 % (**+6.82 pp**, `77/18/0`, `p = 3.69 × 10⁻¹²`,
          **`q_BH = 1.48 × 10⁻¹¹`**). Paired vs Kekulized `original`: `3c` gains **+7.30 pp**
          (74.70 % → 86.14 %, `64/95`, `p = 3.48 × 10⁻⁶`, **`q_BH = 3.48 × 10⁻⁶`**); `1c` gains
          **+6.71 pp** (`p = 7.00 × 10⁻⁸`, **`q_BH = 9.33 × 10⁻⁸`**).
        - **Self-consistency & cross-precision (`m = 2` accuracy family):** `intra_bf16 = 0.6627`,
          `intra_nf4 = 0.6392`, `inter = 0.6139` (`q_BH = 3.75 × 10⁻⁸` vs `bf16`, `0.0659` NS vs
          `NF4` — own Jaccard family); paired `NF4 − bf16` in `3c` is **+1.78 pp** (95 % CI
          `[+1.06, +2.83]`, `64/31/0`, `p = 1.42 × 10⁻⁶`, **`q_BH = 2.83 × 10⁻⁶`**; `1c` ties at
          `+0.62 pp`, `p = 0.0745`, `q_BH = 0.0745`, NS), paired with slightly lower consensus
          coverage (`270` vs `303` genes).

### 3.12 Decoder zero-expression floor audit (`RISK §31`, `§35.1`): `SUELO_DESCARTADO`

Because `ExpressionDecoder` clips the baseline at zero (`np.maximum(0.0, ctrl_expr + mean_delta_global)`
in `biolab/cellgemma.py`; `delta = (baseline + residual) − ctrl_expr`), negative shifts are capped
while positive shifts are uncapped. We preregistered a five-criterion falsifiable CPU audit
(`scripts/decoder_floor_audit.py`, `RISK §31`) to test whether this mechanism explains RPE1's
primary-endpoint failure. *(The motivating public comment carries no preprint or DOI and is not
cited here; only the code-verified mechanism is tested.)*

**Level A (input property, independent of precision; `RISK §31.5`):** median `frac_clip` is
`0.0969` in K562 (`frac_neg_prior_clipped = 0.4166`, `18,238` genes), `0.1960` in HepG2 (`0.6552`,
`18,238`), `0.2502` in RPE1 (`0.7211`, `18,238`), and `0.2630` in Tahoe (`0.5912`, `19,720`). Thus
**C1 = `NO`** (`ratio = 0.9512 < 1.1`; restricted to `18,238`-gene panels, `rpe1/hepg2 = 1.2767`,
`INDETERMINADO`) and **C2 = `SI`** (`0.7211 ≥ 0.65` — clipping is real and widespread, not unique
to RPE1).

**Level B (strictly precision-separated BH-FDR families; `RISK §35.1`):**

| Precision family (`m`) | Dataset | `n` | Asym med (`err_down − err_up`) | IQR | Wilcoxon `p` | `q_BH` | `ρ(clip, margin)` | `p_ρ` |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **`bf16` (`m = 4`)** | `k562_bf16` | 61 | +0.5572 | `[+0.1028, +0.7480]` | 3.94e-13 | **7.88e-13** | **+0.5981** | 3.58e-7 |
| **`bf16` (`m = 4`)** | `tahoe_bf16` (`§36.1`) | 95 | **+0.1937** | `[+0.0382, +0.3706]` | **1.85e-15** | **7.39e-15** | **+0.3280** | — |
| **`bf16` (`m = 4`)** | `hepg2_inter35_bf16` | 35 | +0.0791 | `[+0.0108, +0.1676]` | 0.0052 | **0.0069** | **+0.3432** | 0.0435 |
| **`bf16` (`m = 4`)** | `rpe1_inter39_bf16` | 39 | +0.0263 | `[−0.0181, +0.1242]` | 0.0374 | **0.0374** | **+0.3253** | 0.0433 |
| **`NF4` `inter` (`m = 4`)** | `k562_nf4` (`§31.6`)† | 61 | +0.2324 | — | 3.71e-9 | **7.42e-9** | **+0.4954** | 4.93e-5 (`t`) |
| **`NF4` `inter` (`m = 4`)** | `tahoe_nf4` | 95 | +0.0950 | `[+0.0112, +0.2597]` | 1.32e-9 | **5.26e-9** | **+0.1454** | 0.1599 |
| **`NF4` `inter` (`m = 4`)** | `hepg2_inter35_nf4` | 35 | +0.0168 | `[−0.0388, +0.1250]` | 0.3429 | 0.4571 | **+0.4648** | 0.0049 |
| **`NF4` `inter` (`m = 4`)** | `rpe1_inter39_nf4` | 39 | +0.0014 | `[−0.0427, +0.0293]` | 0.9051 | 0.9051 | **+0.0289** | 0.8611 |
| **`NF4` `union80` (`m = 4`)**‡ | `hepg2_union80_nf4` | 80 | +0.0006 | `[−0.1297, +0.0712]` | 0.5032 | 0.6709 | **+0.3505** | 0.0014 |
| **`NF4` `union80` (`m = 4`)**‡ | `rpe1_union80_nf4` | 80 | +0.0000 | `[−0.0657, +0.0436]` | 0.9010 | 0.9010 | **+0.1312** | 0.2459 |

*†`k562_nf4` raw batch resides on the owner's machine (`RISK §31.6`). ‡`union80` `m = 4` family pairs `k562_nf4`, `tahoe_nf4`, `hepg2_union80_nf4`, and `rpe1_union80_nf4` (exact same `q_BH` for `k562_nf4` and `tahoe_nf4`).*

**Verdict in both `inter` and `union80` `NF4` families: `SUELO_DESCARTADO`** (`C1 = NO`, `C2 = SI`,
`C3 = NO` in RPE1, `C4 = NO` in RPE1, `C5 = SI` nominally because all signs are positive though
two of four `NF4` domains are near zero). *Preregistration-vs-code note (`bf16 m = 4` and `§31.6`):*
`RISK §31.6` originally reported only one `bf16` domain (`k562`, unadjusted); the `m = 4` `bf16` family
above was completed in v1.4 once full `HepG2`/`RPE1` and `Tahoe` `bf16` runs finished (`RISK §36.1`). In that `bf16` family,
`rpe1_inter39_bf16` yields `+0.0263` (`q = 0.0374`), so `C3 = SI`; under `RISK §31.3` prose (`C3 = SI`
with `C1` or `C4 = NO`) that reads `SUELO_CONTRIBUYE`, whereas `scripts/decoder_floor_audit.py:274–282`
evaluates `C1 = NO ∧ C4 = NO` *before* `C3` and therefore returns `SUELO_DESCARTADO` for both precisions.
In `NF4` (`inter39` and `union80`), `C3 = NO` so code and prose agree on `SUELO_DESCARTADO`.
Strikingly, directional asymmetry is largest where the
model performs *best* (K562, Tahoe) and absent in RPE1 (`+0.0014` / `+0.0000`), and **all ten
`ρ(clip, margin)` estimates across both `bf16` (`m = 4`) and `NF4` (`m = 4` `inter`/`union80`) are positive** — the opposite sign to a
floor-causes-failure mechanism (Figure 5A–B).

### 3.13 Invariant-echo audit (`RISK §32`, `§32.7`, `§35.2`): PR #141 rerun (`umbral ≥ 90 %` vs `top-1000`)

To test whether the consensus filter merely enriches a fixed, input-invariant gene set (Dong et al.
2026), we ran the preregistered out-of-sample split-hash audit (`scripts/invariant_echo_audit.py`,
`RISK §32`) in two modes: extreme-frequency **`umbral ≥ 90 %`** (`F_INV = 0.90`) and **`top-1000`**
(`TOP_INV = 1000`). Criterion 1 was suspended as a gate prior to running due to a combinatorial
ceiling (`RISK §32.5`). **Second-run harness fix (`RISK §32.7`, PR #141, `4d79fc2`):** after the
initial run labeled small `n = 35/39` halves `CONSENSO_ES_ECO` even when `|INV| = 0` or gain *rose*
upon exclusion, PR #141 made three changes without moving any `SI`/`NO` threshold: (i) only `ratio
<= 1/3` can trigger `NO` (`q >= 0.05` becomes `INDETERMINADO`); (ii) an admission gate returns
`SIN_DATOS` when the half's raw original gain is indistinguishable from zero (`p_gain >= 0.05`); and
(iii) `C2` and `C4` read **`q_bh_activas`** (3 active tests, excluding suspended `C1`). The first-run
pre-#141 table is preserved verbatim in `RISK §32.7` / `§35.2`.

**Preregistered cohorts (`RISK §32.3`: `k562`, `hepg2 inter35`, `rpe1 inter39`, `tahoe`) lead;**
`union80` (`A–C` non-random prefixes) appears below strictly as a **post-hoc expansion / sensitivity
check** (no `"adequately powered"` cutoff was preregistered). **Under `umbral ≥ 90 %` zero rows return `CONSENSO_ES_ECO`; under `top-1000`, `tahoe_bf16` (`RISK §36.2`) returns `CONSENSO_ES_ECO` (`ratio = 0.118`).**

| Cohort role | Report (precision separate) | `n` | Mode | Verdict (PR #141) | `c2` (`ratio`) | `g_excl / g_orig` | `q4` / **`q3` (act.)** | `c5` med (`<15 %`) | `dir0` / `dir1` ovlp (ch.) |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| **Prereg.** | `k562_bf16` | 61 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.913) | +0.0475 / +0.0520 | 0.0478 / **0.0359** | 121.8 (0.0 %) | 0.80 % / 1.37 % (0.01 %) |
| **Prereg.** | `tahoe_bf16` (`§36.2`) | 95 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.977) | +0.0531 / +0.0543 | 0.0083 / **0.0063** | 273.5 (0.0 %) | 0.35 % / 0.32 % (0.00 %) |
| **Prereg.** | `tahoe_nf4` | 95 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.985) | +0.0947 / +0.0962 | 0.0028 / **0.0021** | 235.0 (0.0 %) | 0.40 % / 1.11 % (0.00 %) |
| **Prereg.** | `hepg2_inter35_nf4` | 35 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0502 / +0.0478 | 0.4749 / 0.4749 | 142.0 (0.0 %) | 13.58 % / 1.46 % (0.31 %) |
| **Prereg.** | `rpe1_inter39_nf4` | 39 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0542 / +0.0545 | 0.5946 / 0.6620 | 203.5 (0.0 %) | 4.55 % / 0.00 % (0.32 %) |
| **Prereg.** | `hepg2_inter35_bf16` | 35 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0422 / +0.0472 | 0.5432 / 0.5822 | 159.8 (0.0 %) | 5.37 % / 2.32 % (0.23 %) |
| **Prereg.** | `rpe1_inter39_bf16` | 39 | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (—)* | +0.0247 / +0.0265 | 0.8677 / 0.8755 | 205.5 (0.0 %) | 2.76 % / 0.00 % (0.18 %) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4` | 80 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.975) | +0.0603 / +0.0619 | 0.0189 / **0.0141** | 141.5 (0.0 %) | 22.03 % / 5.74 % (0.51 %) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4` | 80 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (0.945) | +0.0794 / +0.0840 | 2.42e-4 / **1.81e-4** | 160.5 (0.0 %) | 17.78 % / 31.22 % (0.50 %) |
| **Prereg.** | `tahoe_bf16` (`§36.2`) | 95 | `top-1000` | **`CONSENSO_ES_ECO`** | `NO` (0.118) | +0.0064 / +0.0543 | 0.6401 / 0.4815 | 79.5 (0.9 %) | 70.41 % / 67.82 % (3.57 %) |
| **Prereg.** | `tahoe_nf4` | 95 | `top-1000` | **`CONSENSO_PARCIALMENTE_ECO`** | `INDETERMINADO` (0.648) | +0.0623 / +0.0962 | 0.3201 / 0.2401 | 63.0 (7.3 %) | 70.54 % / 71.00 % (3.57 %) |
| **Prereg.** | `k562_bf16` | 61 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0464 / +0.0520 | 0.4694 / 0.5281 | 16.8 (49.3 %) | 91.80 % / 78.81 % (12.13 %) |
| **Prereg.** | `hepg2_inter35_nf4` | 35 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0133 / +0.0478 | 0.4788 / 0.5387 | 17.2 (40.8 %) | 90.38 % / 79.84 % (10.39 %) |
| **Prereg.** | `rpe1_inter39_nf4` | 39 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0039 / +0.0545 | 0.3736 / 0.3736 | 33.0 (48.3 %) | 64.98 % / 95.65 % (11.43 %) |
| **Prereg.** | `hepg2_inter35_bf16` | 35 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0509 / +0.0472 | 0.8983 / 0.8873 | 20.8 (39.2 %) | 82.55 % / 76.79 % (10.39 %) |
| **Prereg.** | `rpe1_inter39_bf16` | 39 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0198 / +0.0265 | 0.7337 / 0.7337 | 35.8 (43.2 %) | 66.82 % / 94.51 % (11.43 %) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4` | 80 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | −0.0033 / +0.0619 | 0.9678 / 0.9678 | **6.0 (67.4 %)** | **94.92 % / 95.61 %** (10.39 %) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4` | 80 | `top-1000` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | +0.0918 / +0.0840 | 0.3439 / 0.2579 | **3.0 (76.3 %)** | **98.87 % / 98.75 %** (11.43 %) |

*\*`SIN_DATOS` admission gate (`p_gain` raw, worst half): `hepg2_inter35_nf4` `p_gain = 0.5958` (`ratio` pre-gate `1.050`); `rpe1_inter39_nf4` `p_gain = 0.4180` (`0.994`); `hepg2_inter35_bf16` `p_gain = 0.3300` (`0.894`); `rpe1_inter39_bf16` `p_gain = 0.6507` (`0.930`). `tahoe_bf16` `top-1000` splits `0→1: +0.0614 → +0.0194`, `1→0: +0.0472 → −0.0066` (`RISK §36.2`).*

**Criterion 3 cross-domain replication (`invariant_echo_audit.py veredicto`, strictly precision-separated per `RISK §5.1`):**
- **Preregistered `bf16` (`umbral`, `m = 4`: `k562`, `hepg2_inter35`, `rpe1_inter39`, `tahoe`):** **`C3 = SIN_DATOS`** (`n_dominios = 2` evaluable: `k562` and `tahoe` `SI`; `hepg2`/`rpe1` `SIN_DATOS`).
- **Preregistered `NF4` (`umbral`, `m = 3`: `hepg2_inter35`, `rpe1_inter39`, `tahoe`):** **`C3 = SIN_DATOS`** (`n_dominios = 1` evaluable: `tahoe` `SI`; `hepg2`/`rpe1` `SIN_DATOS`). *(Mixing `k562_bf16` with `NF4` is explicitly refused by `veredicto`, exit code 2.)*
- **Sensitivity `NF4` (`umbral`, `m = 3`: `hepg2_union80`, `rpe1_union80`, `tahoe`):** **`C3 = SI` (`3/3`, `0` `NO`)** — post-hoc expansion only, non-random `A–C` prefixes in HepG2/RPE1.
- **`top-1000` (`bf16` `m = 4` and `NF4` `m = 3` prereg. or `union80`):** **`C3 = SIN_DATOS`** (`n_dominios = 1` in `bf16` [`tahoe_bf16` `NO`], `0` in `NF4`).

**Required dual reading:** On the **preregistered** cohorts under **`umbral ≥ 90 %`**, K562 (`bf16`),
Tahoe (`bf16`), and Tahoe (`NF4`) return **`CONSENSO_INDEPENDIENTE`** (`ratio = 0.913, 0.977, 0.985`), HepG2 `inter35` and
RPE1 `inter39` return **`INDETERMINADO` (`SIN_DATOS`)**, and `C3` is **`SIN_DATOS`** in each
precision. The `union80 NF4` sensitivity cohorts also return **`CONSENSO_INDEPENDIENTE`** (`ratio =
0.975, 0.945`), so `RISK §32.3`'s rewrite trigger is **not** activated. Under the broader
**`top-1000`** diagnostic — which overlaps heavily with the prior (`|mean_shift|` overlap: `546`
K562, `656` HepG2, `696` RPE1, `441` Tahoe genes; `RISK §35.2`) — **`tahoe_bf16` returns
`CONSENSO_ES_ECO` (`ratio = 0.118`, `RISK §36.2`)**, **`tahoe_nf4` returns
`CONSENSO_PARCIALMENTE_ECO` (`ratio = 0.648`, `q_activas = 0.2401`, `c2 = INDETERMINADO`,
`c4 = NO`)**, and K562, HepG2, and RPE1 all collapse into **`INDETERMINADO_LISTA_CORTA`** (e.g.,
`67.4 %` of HepG2 `union80` and `76.3 %` of RPE1 `union80` targets fall below 15 remaining genes).
**A broad-list pan-perturbation echo is therefore NOT ruled out** (Figure 5C–D, Limitation 20).

![Figure 5. Two-row mechanistic diagnostic audit (bf16 and NF4 kept strictly separate): (A) RISK §31 decoder zero-floor asymmetry (SUELO_DESCARTADO; K562 NF4 median from §31.6) and (B) Spearman rho(frac_clip, margin) positive in all ten cohorts; (C) RISK §32.7 (PR #141) umbral >= 90% retained consensus gain with active 3-test q_BH (preregistered inter35/inter39 INDETERMINADO/SIN_DATOS; K562/Tahoe bf16 & NF4/union80 CONSENSO_INDEPENDIENTE; zero CONSENSO_ES_ECO) and (D) top-1000 remaining non-invariant genes vs the 15-gene floor (INDETERMINADO_LISTA_CORTA in K562/HepG2/RPE1; CONSENSO_ES_ECO in Tahoe bf16; CONSENSO_PARCIALMENTE_ECO in Tahoe NF4).](figures/fig5_decoder_floor_and_echo_audit.png)

---

## 4. Discussion

Read together with the preprints that motivated it (Lee 2026 v2, Pham et al. 2026 v2, Dong et al.
2026 v1, and Chai & Karniadakis 2026 v1), this audit supports a narrow and useful conclusion:
CellGemma carries real perturbation-specific signal inside its own held-out split, that signal is
an order of magnitude smaller than the published margin, and it is concentrated in a small,
identifiable subset of outputs rather than spread across the decoded transcriptome.

The concentration is structural, not incidental. The model names on the order of 400–750 genes out
of 18,238 and the decoder assigns the training mean shift to the rest `[paper M.1.3]`, so two
whole decoded vectors resemble each other even when their named lists differ substantially — which
is why the mean-shift prior is such a strong competitor on whole-profile metrics, and why
whole-profile metrics are a poor instrument for detecting what the model adds. Our results place
the model's contribution in three overlapping subsets: the 50 most consistently named genes, the
genes named under all three control cells, and the genes where the model contradicts the prior.
In K562 `top50_named`, the model is right **73.21 %** of the time overall (n = 56, RISK §20) and
**78.5 %** in the upper-half `delta_l2` stratum (RISK §21) — a usable property for hypothesis
generation in strong perturbations, though a weak one for quantitative prediction. Yet as Limitation
8 and §3.4 show, `100.00 %` `Top-50` flip medians in HepG2 and RPE1 rest on only `0.0–1.0` flips per
target (`58/80` zero-flip targets in RPE1 `union80 NF4`) and should never be quoted without their
denominators.

The relation to Pham et al. (2026 v2) is a contrast of regimes rather than a disagreement. They
report CellGemma trailing the mean-shift prior by −0.1435 across five out-of-distribution cohorts;
the published benchmark reports it leading by +0.116 in-split; we measure a positive margin
in-split in K562 (+0.0144) and in HepG2 (+0.0109) and a negative one in RPE1 (−0.0158).

**These numbers are not a series and must not be read as one.** They are not on a common scale:
K562's truth is a pseudobulk log-of-mean, HepG2's and RPE1's are single-cell mean-of-logs with
unpublished normalization depths, and Tahoe-100M A549's is differential expression pseudobulk (§2.5).
Only the *sign* and the *within-tissue* comparison of model against prior are meaningful across
domains. Pham et al.'s finding that static gene-list attenuation fails to generalize to held-out
genes remains a direct warning against the post-hoc fix we had considered and have not implemented.

The relation to Lee (2026 v2) is confirmation with partial mitigation. We reproduce the
dissociation they report — high rank agreement, unstable named lists — across control cells and
two numerical precisions, at scale in Tahoe A549 (`n = 95`, `inter = 0.4898` vs `0.5625 / 0.5569`,
`q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵`). Once the 3-cell consensus filter is applied, we observe **no
loss of directional accuracy detected in `NF4`** (+2.22 pp, 95 % CI `[+1.02, +3.07] pp`, 66/95,
exact p = 1.895 × 10⁻⁶ / asymptotic p = 3.953 × 10⁻⁶), which rules out degradation on directional
accuracy without establishing formal equivalence or general superiority. Complementary to precision
drift, our SMILES audit (`§3.11`, `RISK §28–§30`) shows large input-representation sensitivity:
RDKit aromatic canonical SMILES raise `3c` accuracy to 84.96 % in `bf16` (+5.38 pp, `q_BH = 5.85 × 10⁻⁷`)
and 86.14 % in `NF4` (+7.30 pp, `q_BH = 3.48 × 10⁻⁶`), and improve `1c` as well (`q_BH ≤ 1.09 × 10⁻⁶`).

Two v1.4 additions tighten the boundaries of the consensus claim. First, in Tahoe A549 (`n = 94`,
`§3.10`, `RISK §34`), the paired **DiD `+1.75 pp`** (`95 % CI [+1.11, +2.33]`, `62/32/0`, exact
`p = 1.934 × 10⁻⁴`, prior shift `−0.11 pp`, `p = 0.6990`) replaces the "difference of significance"
gap with a direct paired test supporting `DIVERSIDAD_CELULAR_CONFIRMADA`, though `3×2` still retains
18 % fewer genes (`239.5` vs `292.5`) and HepG2/RPE1 lack `1×6` controls. Second, the `union80`
`NF4` expansions (`§3.6–§3.7`, `RISK §33.2`) confirm that `3c` reliably outperforms `1c` across
76–79 new targets, **but expose the prior boundary**: **RPE1 `union80` ties mean-shift at `0.00 pp`
(`p = 0.5559`)**, and HepG2 `union80` loses significance vs mean-shift without its 4 overlapping
targets (`p = 0.0815`). Thus `3c` reliably denoises *relative to single-cell generation*, yet
beating the blind mean-shift prior is domain- and subset-dependent.

Finally, the two v1.4 mechanistic audits answer two competing critiques asymmetrically. The
decoder zero-floor hypothesis (`§3.12`, `RISK §31, §36.1`) is cleanly falsified as an explanation of
RPE1's failure (**`SUELO_DESCARTADO`**, all ten `ρ(clip, margin) > 0`). By contrast, the
invariant-echo audit (`§3.13`, `RISK §32, §32.7`, PR #141) yields **`CONSENSO_INDEPENDIENTE`**
in preregistered K562 (`bf16`) and Tahoe (`NF4`), **`INDETERMINADO` (`SIN_DATOS`)** in preregistered
HepG2 `inter35` and RPE1 `inter39` (so cross-domain `C3` is `SIN_DATOS`), and **`CONSENSO_INDEPENDIENTE`**
in sensitivity `union80 NF4`, **but does not rule out a broad `top-1000` pan-perturbation echo**
(**`CONSENSO_ES_ECO`** in Tahoe `bf16`, `ratio = 0.118`, `RISK §36.2`; **`CONSENSO_PARCIALMENTE_ECO`**
in Tahoe `NF4`; `INDETERMINADO_LISTA_CORTA` in K562, HepG2, and
RPE1 where up to 98.9 % of consensus genes overlap the top-1,000 list).

Two natural objections remain bounded by our paired controls. First, although median margins over
`mean-shift` are small (`+1.11 pp` K562, `+0.24 pp` RPE1 `inter39` / `0.00 pp` `union80`, `+1.69 pp`
Tahoe Kekulized, `+5.47/+6.82 pp` Tahoe canonical), `mean-shift` is structurally incapable of
predicting a sign flip (0 % accuracy whenever a perturbation opposes the cell-line average); in
K562 `top50_named`, CellGemma achieves `73.21 %` overall (`78.5 %` in the upper-half `delta_l2`
stratum). Second, we score `mean-shift` on the **exact same `consensus_3cells` gene set** for every
target, ruling out an "easy-gene subset" artifact in the cohorts that beat the prior while reporting
every null or tie plainly.

What a reader should take away for practice: canonicalize drug SMILES with RDKit before inference;
use the named genes, not the decoded vector; require agreement across control cells before acting
on a gene; check consensus counts and flip denominators; expect the clearest advantage in strong
perturbations; and do not assume in-split gains beat a strong prior in non-transformed lines or
broad gene-list expansions.

---

## 5. Limitations

This section is deliberately long. Each item is a limitation we have measured or can name
precisely, not a ritual hedge.

1. **Nothing here is validated experimentally.** Every result is *in silico*: model output scored
   against previously published pseudobulk profiles. No prediction in this manuscript has been
   tested at the bench, in any line, by us. Statements about mitochondrial module response,
   directional accuracy or sign recovery are statements about agreement with an existing dataset,
   and are not evidence of biological correctness.

2. **The consensus filter trades recall for precision, and the trade is large.** In K562 the
   filter retains a median of **125** genes against 302 named in a single cell. In RPE1 `inter39`
   (`NF4`), the 94.24 % sign accuracy is computed over a median of **213** genes per target out of
   8,072 shared genes — roughly **2.6 %** of the measured transcriptome (and **211** genes, 2.6 %,
   in `union80`). The filtered accuracy is not comparable to a transcriptome-wide accuracy and must
   never be quoted as one.

3. **RPE1 fails the primary endpoint.** The global Pearson Δ margin loses 16/39 (exact sign test
   p = 0.3368, −0.0158). The filtered results for RPE1 (`inter39` and `union80`) are exploratory,
   post-hoc subgroup analyses and are labeled exploratory throughout. A preprint that led with
   94.24 % or 87.55 % and omitted 16/39 (and the `0.00 pp` `union80` tie) would be misleading.

4. **HepG2 is hepatoblastoma (ATCC HB-8065), not primary hepatocyte, and RPE1 is
   hTERT-immortalized.** "Multi-tissue" in this manuscript means four immortalized human cell
   lines (K562, HepG2, hTERT-RPE1, and A549), three of them transformed. It does not mean
   multi-tissue healthy human biology, and no claim about hepatic physiology, drug metabolism or
   tissue-level response follows from the HepG2 result.

5. **Sample sizes are small and the samples are subsets, not the benchmark.** `n = 61`, `35`, `39`
   CRISPRi intersection/draw targets, `n = 80` each for HepG2/RPE1 `union80`, and `n = 95` Tahoe
   A549 unseen drugs. K562 is a random draw (seed 20261213) from an effect-filtered pool of 768;
   HepG2 and RPE1 `inter` are deterministic three-fold intersections (36 and 39, with `LARS`
   excluded in HepG2, RISK §23.1). None is the published benchmark, and we did not attempt to
   reproduce it.

6. **The ground truth has no adjusted p-values, and is not built the same way across the four
   domains.** Where the published benchmark selects significant genes, we substitute the top 200 by
   magnitude and declare the substitution. Beyond that, K562's profiles are a log of a mean of
   counts, HepG2's and RPE1's are a mean of logs with an unpublished normalization depth, and
   Tahoe-100M A549's is pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`; §2.5),
   so absolute Pearson values are **not comparable across domains** — only the sign and the
   within-domain model-versus-prior comparison are. A systematic error in how perturbation profiles
   are summarized would propagate across all four domains.

7. **Cross-precision calibration power varies by domain (`RISK §27`, `§33.1`).** Sentinel
   `lfc_spearman`/`sign_agr_named` audits remain `n = 5` in HepG2/RPE1 and `n = 9` in Tahoe; full
   paired `bf16` vs `NF4` cohorts now cover HepG2 (`n = 35`), RPE1 (`n = 39`), and Tahoe A549
   (`n = 95`). None establishes formal list-level equivalence (TOST). In Tahoe A549 (`n = 95`), raw
   list drift between `bf16` and `NF4` is significant (`q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵`), yet
   consensus directional accuracy against wet-lab truth shows **no loss of directional accuracy
   detected under 3-cell consensus** (`74.70 %` vs `72.30 %`, `+2.22 pp`, 95 % CI `[+1.02, +3.07] pp`,
   `66/29/0`, exact `p = 1.895 × 10⁻⁶` / asymptotic `p = 3.953 × 10⁻⁶`), which rules out degradation
   on directional accuracy without being a test of equivalence or proof of general superiority.

8. **`sign_agreement` is saturated at ~1.0 and carries no information.** It is reported for
   completeness and excluded from every inference. Any other metric reported at or near 100 % —
   including the **RPE1 and HepG2 Top-50 sign-flip precisions** — is subject to the same objection
   until its denominator **(flips per target)** is reported. CPU audits in v1.4 (`RISK §35.3`,
   balanced `3 × 2 cellidx` replicates) confirm that objection: `RPE1 inter39` (`bf16`/`NF4`)
   `Top-50` `100.00 %` medians rest on median **`1.0`** flip/target (`19/39` zero-flip targets;
   pooled `170/174 = 97.70 %` and `155/158 = 98.10 %`); `RPE1 union80 NF4` `Top-50` `100.00 %`
   rests on median **`0.0`** flips/target (`58/80` zero-flip targets; pooled `147/155 = 94.84 %`),
   and `consensus_3cells` drops to `89.13 %` (`p = 0.0791`, NS); `HepG2 union80 NF4` `Top-50`
   `100.00 %` rests on median **`1.0`** flip/target (`39/80` zero flips; pooled `126/160 = 78.75 %`).
   *(Note: PR #142 / `RISK §36.3` migrated all ten scripts including `scripts/sign_flip_eval.py`
   from `read_bulk_truth()` to `read_truth()`. `torch 2.15.0+cpu` was installed locally in `.venv`,
   **not** via `uv.lock`; GPU/PyTorch deps live in `requirements-gpu.txt`.)*

9. **Fixed-cell batches understate variability.** The K562 reference batch (§3.1) shares one
   control cell across replicates, so its replicate agreement measures sampling noise at T = 0.7
   only. §3.2 measures the size of that understatement (Jaccard 0.34 → 0.26). All reproducibility
   figures from fixed-cell batches are optimistic bounds.

10. **Agreement between replicates is not accuracy.** §3.2 measures how much the model agrees with
    itself under a changed control cell. Self-consistency is necessary and not sufficient; the
    accuracy claims rest on §3.1, §3.3, §3.4, §3.5, §3.6, §3.7, §3.9, §3.10, §3.11, §3.12, and
    §3.13, against the truth sources.

11. **The margin remains approximately eightfold smaller than published.** +0.0144 against 0.116
    for the same benchmark cell. Five candidate causes remain open and none is closed: the
    denominator of shared genes, one-row truth, the significance substitution, replicate count,
    and the borrowed split-half ceiling. We do not claim to have reproduced the published number,
    and we do not claim to have refuted it.

12. **The ordering of tied genes in the published `Source:` sentence is not reproducible** from the
    released control-cell file (0/100 cells under either tie-breaking rule; §2.1). We consume the
    published sentence as data. The measured effect on the K562 margin is null at matched
    replicate count, but this remains an unexplained gap between our harness and the authors'.

13. **A silent batch-generation bug produced a 4 + 2 + 0 cell split in the first 3 × 2 run**
    (RISK §13.5), deterministic across all 61 targets. It was found by auditing the batch rather
    than by the test failing. We report it because it bears on how much weight any single batch in
    this field should carry, including ours.

14. **The 400-gene cap is retained for comparability and confers no advantage.** The sweep shows
    the median margin increasing monotonically with list length, with no cap equal or better
    (RISK §10.1). Results under the cap are therefore not optimal-configuration results.

15. **One-hot ordering of the decoder's task encoding is not published**, so our prior may not be
    the regime the benchmark used for this cell; and the split-half ceiling is borrowed from the
    publication rather than measured by us.

16. **The essentiality controls are underpowered, `ACH-002464` is a derivative line, and
    `delta_l2` by stratum is still pending.** With `n = 35–60` targets, `Spearman(gene_effect, margin)`
    is consistent in sign and non-significant everywhere (`K562 ACH-000551`: `ρ = −0.1672`,
    `p = 0.2018`, `n = 60`, PR #78 / RISK §35.4; pre-audit `HepG2`: `−0.185`, `p = 0.286`, `n = 35`;
    pre-audit `RPE1`: `−0.150`, `p = 0.363`, `n = 39`, `AUDIT §A14`), and HepG2
    `partial_spearman(delta_l2, margin | DepMap)` is `−0.1006` (`p = 0.617`, NS; RISK §23.1). That
    is *"no evidence of confounding at this power"*, not proof of independence. In HepG2
    non-essential genes (`n = 13`), consensus accuracy (`62.17 %`) essentially ties its paired
    `mean-shift` baseline (`62.03 %`), and in `RPE1`, **`ACH-002464` is `RPE1-SS6` (`CVCL_C8DS`)**,
    an aneuploid derivative (extra chromosome 7) rather than parental `hTERT-RPE1` (`CVCL_4388`).
    `delta_l2` by DepMap stratum remains uncomputed (`n = 0`; `MEDICIONES_PENDIENTES.md` §3).

17. **Single operator, two machines, no third-party replication.** All batches were generated and
    analyzed by one group on one cloud L4 and one local RTX 5070. The bf16/NF4 agreement in §3.2
    and §3.5 is the closest thing to an independent replication in this work, and it is a
    replication of a measurement, not of an analysis.

18. **Non-random alphabetical `A–C` prefix sampling in `union80` (`HepG2` & `RPE1`).** Both
    `union80` `NF4` cohorts (`AATF → CDC123` in HepG2, `AASDHPPT → CCDC115` in RPE1; `RISK §33.2`)
    are deterministic alphabetical prefixes of the `PIE_splits` fold unions, **not** random draws.
    They overlap `inter35`/`inter39` on **4** HepG2 targets (`ACTR8, ASF1B, CCDC115, CCDC174`) and
    **1** RPE1 target (`CCDC115`), and cannot be extrapolated as unbiased estimates of the full
    822-gene or 967-gene unions.

19. **`RPE1 union80` ties the paired `mean-shift` prior (`Δ = 0.00 pp`, `p = 0.5559`).** Although
    `3c` beats `1c` strongly on the expanded `n = 80` set (`+8.58 pp`, `p = 8.11 × 10⁻¹¹`), it
    does **not** beat the blind mean-shift prior (`31` wins, `38` losses, `11` ties; `n = 79`
    without `CCDC115`: `0.00 pp`, `p = 0.4937`). Likewise, `HepG2 union80` drops to NS against
    mean-shift once its 4 overlapping targets are excluded (`+0.23 pp`, `p = 0.0815`).

20. **Preregistered `C3` replication is `SIN_DATOS`, and broad-list invariant echo (`echo_top1000`)
    is non-evaluable in three domains (`RISK §32, §32.7, §35.2`, PR #141).** Under the corrected
    PR #141 harness (`umbral ≥ 90 %`), preregistered K562 (`bf16`), Tahoe (`bf16`), and Tahoe (`NF4`) return
    `CONSENSO_INDEPENDIENTE`, while preregistered HepG2 `inter35` and RPE1 `inter39` return
    `INDETERMINADO` (`SIN_DATOS`), leaving `C3 = SIN_DATOS` in each precision (`union80 NF4` yields
    `CONSENSO_INDEPENDIENTE` as post-hoc `A–C` sensitivity). Under `top-1000`, Tahoe `bf16` yields
    **`CONSENSO_ES_ECO`** (`ratio = 0.118`, `RISK §36.2`), Tahoe `NF4` yields
    **`CONSENSO_PARCIALMENTE_ECO`** (`c2 = INDETERMINADO`, `ratio = 0.648`, `q_activas = 0.2401`),
    and K562, HepG2, and RPE1 yield **`INDETERMINADO_LISTA_CORTA`** (98.87 % / 98.75 % overlap
    leaving median `3.0` genes in RPE1 `union80`; 94.92 % / 95.61 % leaving `6.0` genes in HepG2
    `union80`). Broad-list pan-perturbation echo is **not** ruled out.

21. **Single-cell `1×6` matched-compute control is still missing in HepG2 and RPE1.** The
    `M = 6` control separating cell diversity from replicate count (§3.10) exists only in Tahoe
    A549 (`NF4`). HepG2 and RPE1 require ~2 h GPU runs each (`MEDICIONES_PENDIENTES.md` §6).
    (`tahoe_bf16` in `§31`–`§32` is now complete, `RISK §36.1–§36.2`.)

22. **Software-environment, unpinned Hub inputs, script debt, and external-link notes.** `RDKit` is
    pinned at `2026.9.3` in the PEP 735 `chem` dependency-group (`uv sync --group chem`, not `pip
    install .[chem]`) and is not installed in the Linux CPU audit `.venv`; `torch` is **not** in
    `uv.lock` or `pyproject.toml` (`requirements-gpu.txt` manages the GPU stack). All **ten** scripts previously calling `read_bulk_truth()` have been migrated to `read_truth()`
    (PR #142, `RISK §36.3`). **Unpinned Hub downloads (`AUDIT §A3`):**
    `biolab/cellgemma.py:362-364, 392` calls `hf_hub_download(model_id, filename)` without
    `revision=`; local SHA-256 digests from cached snapshot `6212145e0131d3744171739ea5232afc6aaa7c76`
    are recorded in `RISK §35.5` (pinning `revision=` in `biolab/cellgemma.py` is pending a separate
    PR because that file is frozen by another agent). The original archived Tahoe Jaccard JSONs retain default header `dataset='k562'` (re-runs with
    explicit `--dataset tahoe` are recorded in `RISK §37`). Raw `K562 NF4` batches and Level A floor JSONs reside on the
    owner's machine (`RISK §31.5–§31.6`). Manual owner confirmation before release remains open for
    Hugging Face discussion `#35`, Zenodo v1.4 asset upload (`10.5281/zenodo.25264111`), and ORCID
    `0009-0009-3354-2248` visibility.

---

## 6. Data and code availability

Code, preregistrations and measured results live in `cellular_study_v1`, with every preregistration
written into `RISK_ASSESSMENT_AND_MITIGATION.md` (`§1–§35`) **before** the corresponding generation,
and every result in a dated section of the same file. `DATASET_VERSION = 3.2.0` (`biolab/dataset.py`).
Target lists live in `shared_data/gene_sets/`. Key reproducibility artifacts added or updated in v1.4:

- **Preprint PDF pipeline:** `scripts/build_preprint_pdf.py` compiles this Markdown file into a
  self-contained HTML/CSS/PDF monograph with base64-embedded figures, stamping each build with its
  Git commit SHA, Python-Markdown version, and Chromium version (output PDF held outside git).
- **Reproducible figure pipeline:** `scripts/generate_preprint_figures.py` regenerates Figures 1–5
  (300 DPI PNG, Matplotlib `Agg`) directly from verified JSON reports without hardcoded values.
- **Single-command CPU audit workflow:** `scripts/audit_workflow.py` (documented in
  `docs/AUDIT_WORKFLOW.md`) runs precision-safe provenance hashing, `multicell`, `level-b`,
  `echo_umbral`, `echo_top1000`, and optional `--pair-dir` Jaccard checks with strict `EXIT 2`
  precision guards.
- **Interactive Virtual Cell Studio:** `docs/studio/index.html` (guide: `docs/studio/README.md`)
  provides a standalone 13-language interactive exploration interface (including RTL Arabic/Urdu
  support and the Workflow Studio CLI builder) published via GitHub Pages.
- **Zenodo deposition:** the **concept DOI `https://doi.org/10.5281/zenodo.25264111`** resolves to
  the latest versioned release; the compiled **v1.4 release asset PDF** is deposited separately as
  a versioned Zenodo asset alongside the versioned tag.
- **SHA-256 provenance manifest:** `RISK_ASSESSMENT_AND_MITIGATION.md` §24.4, §25.3, §26–§31.6, and
  **§35.5** list verified SHA-256 digests for all four truth tables (`K562_gwps_raw_bulk_01.h5ad`,
  `nadig24_hepg2_preprocessed.h5ad`, `replogle22_rpe1_preprocessed.h5ad`,
  `tahoe_a549_5uM_truth.parquet`), sorted `tahoe_canonical_n95` directory digests, batch ZIP
  archives (explicitly distinguishing complete `80/80` RPE1 `union80` SHA-256 `130262a1…9d2` from
  superseded `67/80` `e67c28de…f09`), and `provenance_rpe1_nf4.json`. Raw generation batches remain
  outside git, strictly separated by precision, and are referenced by SHA-256 for independent
  re-verification. **Hub input snapshot (`AUDIT §A3`):** `RISK §35.5` records local SHA-256 digests
  for `controls_sample.json` and all four `decoders/*/mean_delta_global.json` files from
  `google/cellgemma-e4b` snapshot `6212145e0131d3744171739ea5232afc6aaa7c76` (plus committed
  `shared_data/{hepg2,rpe1}_controls_sample.json`); pinning `revision=` inside
  `biolab/cellgemma.py` remains pending in a separate PR. Canonical SMILES reproducibility depends
  on `RDKit 2026.9.3` (PEP 735 `chem` dependency-group: `uv sync --group chem`).

## 7. References

1. Lee OK. *Rank correlation conceals the numerical instability of gene lists reported by
   virtual-cell models.* bioRxiv `2026.12.05.771555v2`, posted 2026-12-10.
   `doi:10.64898/2026.12.05.771555`
2. Pham TL, Nguyen DK, Dang Dinh PD, Nguyen Dang LC, Pham CP. *Mechanistic out-of-distribution
   audit of static-prior anchoring and post-hoc calibration in CellGemma.* bioRxiv
   `2026.12.06.771668v2`, posted 2026-12-14. `doi:10.64898/2026.12.06.771668`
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
   (A549 5.0 µM pseudobulk DE truth `tahoe_a549_5uM_truth.parquet`).
10. Landrum G, et al. *RDKit: Open-source cheminformatics*, version **`2026.9.3`** (Zenodo record
    `https://zenodo.org/records/24569577`; PEP 735 `chem` dependency-group pinned in `uv.lock`, install via `uv sync --group chem`, used to
    generate the `canonical` and `randomized` SMILES of §3.11).
11. `google/cellgemma-e4b` Hugging Face community discussion #35, *SMILES canonicalization during
    CellGemma training and sensitivity to equivalent SMILES representations*,
    https://huggingface.co/google/cellgemma-e4b/discussions/35.
12. Dong Y, Li M, Yin M, et al. *Prior, not prediction: what a cell-perturbation foundation model
    returns for cadmium.* bioRxiv `2026.12.07.771870v1`, posted 2026-12-09.
    `doi:10.64898/2026.12.07.771870`
13. Chai Z, Karniadakis GE. *Asking the Cell-Response Language Model CellGemma: Prompt Coverage,
    Specificity and Inference Cost.* bioRxiv `2026.12.11.773294v1`, posted 2026-12-14.
    `doi:10.64898/2026.12.11.773294`
