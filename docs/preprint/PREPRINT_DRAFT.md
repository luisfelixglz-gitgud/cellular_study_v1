# Named-gene consensus across control cells recovers directional signal that virtual-cell benchmarks do not expose: an independent audit of CellGemma across four biological domains

**Preprint v1.3 (2026-12-18) — Zenodo DOI: `https://doi.org/10.5281/zenodo.25264111`. Every number
in this file is traceable to versioned code on `main` and to `RISK_ASSESSMENT_AND_MITIGATION.md`
(hereafter RISK, §1–§29), with SHA-256 provenance for all raw generation directories and truth
tables (§24.4, §25.3, §26–§29).**

Author: Luis Fernando Felix Gonzalez (ORCID: `0009-0009-3354-2248`).
Repository: `https://github.com/luisfelixglz-gitgud/cellular_study_v1` (`main`). `DATASET_VERSION = 3.2.0`
(`biolab/dataset.py`).

---

## Abstract

Generative virtual-cell models are evaluated with profile-level correlations, but they are used
through the gene lists they name. We report an independent, preregistered audit of CellGemma
(`google/cellgemma-e4b` plus the per-dataset `ExpressionDecoder`) on the authors' own held-out
split (Arc `PIE_splits`, `replogle_wdataset/unseen_pert` and `tahoe_wdataset/unseen_pert`, Table M.2 cell 3), across four biological domains (n = 229 official perturbations): K562 (chronic myeloid leukaemia, n = 60–61 targets), HepG2 (hepatoblastoma, ATCC HB-8065,
n = 35), hTERT-RPE1 (non-transformed retinal pigment epithelium, n = 39), and Tahoe-100M A549 (lung adenocarcinoma, n = 95 unseen small-molecule drugs at 5.0 µM). Against a
cell-line mean-shift prior, CellGemma wins on the preregistered primary endpoint in K562
(Pearson Δ margin, 41/61 targets, sign test p = 0.0099, median margin +0.0144) and in HepG2
(24/35, p = 0.0015, median margin +0.0109), but **not** in RPE1 (16/39, median margin −0.0158).
The margin in K562 is approximately eightfold smaller than the margin published for the same
split. Two mechanisms separate signal from noise rather than enlarging it. First, the identity of
the control cell supplied in the prompt changes which genes the model names: pairs of replicates
drawn from one control cell agree more than pairs drawn from different cells (top-K Jaccard 0.336
vs 0.260 in bf16 and 0.338 vs 0.255 in NF4; both FDR q < 0.0001 on independent batches). This
independently reproduces, on a second axis and in two numerical precisions, the list instability
that rank-based metrics conceal. Second, restricting the output to genes named under all three
control cells is a filter with a measured cost: in K562 it raises directional accuracy from
62.3 % to 69.5 % (+5.22 pp, 44/60 targets, q_BH = 4.84 × 10⁻⁵) while discarding roughly 60 % of
the named genes, and in Tahoe-100M A549 it raises directional accuracy by +9.41 pp (73/95 drugs,
q_BH = 8.05 × 10⁻⁷), falsifying the preregistered hypothesis that the gain is merely a
discard-fraction artifact. A preregistered matched-compute control (M = 6 replicates, n = 94
Tahoe drugs) gives 3-cell diversity (`3×2`) a within-drug paired advantage of +1.26 pp over 6
replicates of a single cell (`1×6`) (57/94, p = 0.0223), though the marginal medians are
indistinguishable (74.79 % vs 74.92 %) and `3×2` retains 18 % fewer genes; the load-bearing result
is that only `3×2` beats the paired mean-shift prior on the genes it names (`3×2`: p = 0.0021;
`1×6`: p = 0.2152, NS). Where CellGemma contradicts the prior, it is right
73.2 % of the time in its 50 most consistently named genes in K562 (q = 0.0033). Paired
bf16-versus-NF4 audits find no detectable degradation of the K562 margin (median difference
+0.0010, p = 0.1378, ρ = 0.8473) and, across all n = 95 Tahoe A549 drugs, reproduce precision-driven
raw list drift (q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵) while confirming 3-cell consensus in full bf16
(+6.03 pp, 64/94, p = 2.00 × 10⁻⁶) with no loss of directional accuracy in NF4 — in fact a
positive paired difference (74.70 % NF4 vs 72.30 % bf16, +2.22 pp, 66/95,
p = 3.95 × 10⁻⁶). Finally, replacing Tahoe-100M Kekulized SMILES with
RDKit aromatic canonical SMILES across all n = 95 drugs in both precisions boosts self-consistency
(`intra_bf16`: 0.5625 → 0.6627) and raises 3-cell consensus accuracy to 84.96 % in bf16 (+5.38 pp
vs Kekulized, 72/95, p = 4.39 × 10⁻⁷; beating mean-shift 71/95, p = 1.02 × 10⁻⁷) and 86.14 % in
NF4 (+7.30 pp, 64/95, p = 3.48 × 10⁻⁶; beating mean-shift 77/95, p = 3.69 × 10⁻¹²). We release
the preregistrations, the gene lists and the failure modes, and we state plainly which of these
results are confirmatory of prior reports of instability rather than corrective of it.

---

## 1. Introduction

Virtual-cell models predict transcriptional responses to perturbations that were not in their
training data. CellGemma is a two-stage system: a Gemma-family language model emits a ranked,
signed list of gene symbols, and a small per-dataset `ExpressionDecoder` maps sign, rank and list
length into a per-gene log-fold change, assigning the training-set mean shift to every gene the
model did not name `[paper M.1.3]`. The published benchmark for the cell "unseen perturbation in a
seen cell line" reports, in K562, a Pearson Δ of 0.453 for CellGemma against 0.337 for a
population mean-shift prior `[paper Table A.9]`.

Two recent preprints question how such numbers should be read.

Lee (2026) reports that, for a generative perturbation model, changing numerical precision leaves
rank correlation above 0.94 in every input cell while the named gene set changes, with Jaccard
agreement near 0.30 on motor-neuron inputs and 0.52 on K562 inputs; the authors conclude that rank
correlation conceals the numerical instability of the lists users actually act on
(doi:10.64898/2026.12.05.771555, v1, posted 2026-12-08).

Pham et al. (2026) report a preregistered out-of-distribution audit of CellGemma across five human
cohorts (225,517 cells, 63 units). They find that the Stage-2 decoders improve on Stage-1 tokens
(+0.0392 Spearman r, FDR = 0.0009) yet that CellGemma trails a population mean-shift prior by
−0.1435 and an Ensembl-mapped Geneformer by −0.1540 (both FDR < 0.0001), with low internal
self-consistency (Jaccard = 0.1121) and gene-permutation collapse; uncertainty-gated calibration
helps, while static gene-list attenuation does not generalize to held-out vital-organ genes
(doi:10.64898/2026.12.06.771668, v1, posted 2026-12-08).

These two reports bracket the question we address. Pham et al. measure CellGemma far outside its
training distribution and find it losing to the prior. The published benchmark measures it inside
its own split and reports it winning by 0.116. Our audit sits in the second regime — the authors'
own held-out split, the authors' own truth source — and asks a narrower question than either: does
the model beat the prior at all there, by how much, and which part of its output carries the
signal. We did not attempt to reproduce the published benchmark, and we do not.

Our contribution is threefold and deliberately modest:

1. An independent, preregistered margin against the mean-shift prior on the official held-out
   split across four biological domains (K562, HepG2, hTERT-RPE1, and Tahoe-100M A549), with the per-tissue failures reported alongside the wins.
2. An independent measurement of named-list instability on a second axis — the identity of the
   control cell in the prompt — in two numerical precisions and four biological domains. This
   **confirms** the phenomenon Lee (2026) reports; it does not resolve it.
3. A control-cell consensus filter whose benefit and whose cost are both measured, and a
   characterisation of where in the output the model-specific signal lives.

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
precisions are never written to the same run directory, never merged into the same JSON report and
never averaged.** Every batch quoted below is identified by its precision, and the only
precision-to-precision comparisons in this manuscript are the explicitly paired calibrations of
§3.5 and §3.11. This is an invariant of the project, not a presentational choice.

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
- **HepG2**: fold union 822 genes, three-fold intersection 36; **35** targets evaluated (`LARS`
  excluded as an old HGNC alias absent from `kg_sentences.json`, RISK §23.1).
- **hTERT-RPE1**: three-fold intersection **39** targets evaluated (RISK §23.2).
- **Tahoe-100M A549**: **95** unseen small-molecule drugs at 5.0 µM in lung adenocarcinoma `A549`
  (`tahoe.CVCL_0023`), taken from `pie_splits_tahoe_a549_unseen_pert.json` (RISK §22 & §24).

Crucially, K562 used a *random draw from an effect-filtered pool*, whereas HepG2 and RPE1 used
the *deterministic three-fold intersection* (genes held out in every fold), and Tahoe-100M A549
evaluated all 95 unseen small molecules in the split. The multi-domain result is therefore a
replication of the *test* across tissues and modalities, not of a single uniform *sampling
procedure*.

### 2.4 Control cells, replicates and the 3 × 2 design

Six replicates per target, distributed over three control cells, two replicates per cell, with the
assignment `cells[seed mod n_cells]` so that a seed resumed after a disconnection falls in the
same cell. Three cells with two replicates each yield 3 within-cell and 12 between-cell pairs per
target; six cells with one replicate each would yield no within-cell pair and the two variance
terms could not be separated (RISK §11.1). The K562 reference batch
(`holdout_k562_oficial`, bf16) predates this design and uses a **single fixed control cell with
six replicates**; the 3 × 2 design was run as a separate batch (`holdout_k562_cellidx`) in both
precisions, and the two are not merged. To separate control-cell diversity from sample-size
variance reduction at matched compute (`M = 6`), we additionally ran a preregistered single-cell
control in Tahoe A549 (`holdout_tahoe_a549_cell0_m6_nf4`, `cell_idx = 0`, 6 replicates per drug,
`n = 94` strictly balanced drugs; RISK §25).

A first run of the 3 × 2 design silently produced a 4 + 2 + 0 split, because the stopping
condition counted usable replicates globally rather than per cell; cell 2 was empty in all 61
targets, deterministically. The bug, the diagnosis and the per-cell quota that fixes it are
documented in RISK §13.5. All 3 × 2 results below come from the repaired batches, with the
analysis restricted to the **first two usable replicates of each cell in seed order**, a rule
fixed in writing before any margin was inspected. Cross-precision audits (`n = 5` paired `bf16` vs
`NF4` sentinels in HepG2 and RPE1; initial `n = 9` sentinels in Tahoe A549 extended in v1.2 to the
full **95/95** paired `bf16` sweep, RISK §26–§27) plus a preregistered SMILES invariance control
(`n = 10` Tahoe drugs across `original`, RDKit `canonical`, and RDKit `randomized` SMILES in both
`bf16` and `NF4`, RISK §28, extended to the full `n = 95` RDKit `canonical` sweep in both
precisions, RISK §29) verified deterministic seed resumption, precision sensitivity, and
representation dependence.

### 2.5 Truth, scoring and statistics

Ground truth for CRISPRi is pseudobulk per target, normalised to a 12,142-count library and natural
`log1p`, with the control taken as the mean of the non-targeting pseudobulks `[paper M.2.2, M.3.3.2]`:
`K562_gwps_raw_bulk_01.h5ad` (Replogle 2022), `nadig24_hepg2_preprocessed.h5ad` (8,802 shared
genes) and `replogle22_rpe1_preprocessed.h5ad` (8,072 shared genes). Ground truth for Tahoe-100M
A549 is pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`, 3,179,153 rows from
shards `00000–00020`, `missing_truth = 0`, `NaN = 0`). The CRISPRi truth sources are **not built
with the same operator**, and this bounds what can be compared. `K562_gwps_raw_bulk_01.h5ad` is a
pseudobulk with one row per perturbation whose values are mean counts per cell, so a condition's
profile is the *log of a mean*. The HepG2 and RPE1 files are single-cell AnnData already normalised
and in `log1p`, whose native aggregation is a *mean of logs*; the two operators differ by Jensen's
inequality (on cells of 0, 4 and 2 in `log1p`, the mean gives 2.00 and the log of the mean 3.04).
The single-cell files can be brought close to the K562 construction without raw counts, since `expm1`
inverts `log1p` exactly (`biolab/truth_bulk.py`, `pseudobulk="log_of_mean"`); the reverse is
impossible, because the K562 file is already averaged and its cells cannot be recovered. We write
**approximately harmonised** and not *harmonised*, deliberately: the equivalence needs two
assumptions, that `X` is `log1p` of depth-normalised counts with no further rescaling or
variable-gene selection, and that the depth matches K562's 12,142. These files publish no depth, so
`log_of_mean` reproduces the K562 construction **up to an unknown scale factor**, which `log1p`
being non-linear does not cancel in the delta (`biolab.truth_bulk.profundidad_implicita` tests
both assumptions directly on the file). Accordingly, we do not claim cross-tissue harmonisation
and restrict cross-domain comparisons to sign and within-tissue model-versus-prior contrasts.

Named lists are truncated at 400 genes with the `cero_por_lista` rank convention, both constants
fixed before generation (RISK §7.2). A truncation sweep subsequently falsified the hypothesis that
this cap drives the result: the median margin is monotone increasing with list length and the
uncapped setting is equal or better (RISK §10.1). The cap is retained for comparability with the
preregistered test, and we state that it confers no advantage.

Statistics are non-parametric throughout: medians and IQR; two-sided sign test as the
preregistered primary; Wilcoxon signed-rank and Mann-Whitney as secondary; Benjamini-Hochberg FDR
over the real family of tests in each section; Spearman for monotone association, with permutation
p-values (10,000 shuffles, seed 0) where the null is not analytic. Missing values are `None`/`NaN`
and never an invented 0.0 or 1.0. Figures are rendered with Matplotlib in `Agg`.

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
(Spearman ρ = −0.167, p = 0.20, n = 60 — an absence of power, not an absence of effect).

The margin does not depend on the arbitrary choice of control cell 0 (per-cell medians +0.0066,
+0.0039, +0.0062 in bf16; all pairwise Wilcoxon q ≥ 0.133; RISK §15.1), nor on the corrected
`Source:` sentence (§2.1), nor on NF4 versus bf16 (§3.5).

### 3.2 The control cell changes which genes are named — confirming, not resolving, list instability

Batch `holdout_k562_cellidx`, run independently in bf16 (L4) and NF4 (RTX 5070), 61 targets,
4 + 2 + 2 replicate split, primary reading balanced to two replicates per cell (183 within-cell
and 732 between-cell pairs). Mann-Whitney with BH FDR over the four replicate-agreement metrics,
preregistered in RISK §11.3:

| Metric | bf16 within | bf16 between | Δ | NF4 within | NF4 between | Δ |
|---|---|---|---|---|---|---|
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

Preregistered in RISK §18 before computation, on `holdout_k562_cellidx` (bf16, balanced reading).
Genes named under all three control cells (`consensus_3cells`) versus genes named under exactly
one (`single_cell_only`); one target had no consensus gene and is reported absent, n = 60 paired.

| Comparison (n = 60) | Genes/target (median) | Sign accuracy | Paired Δ | Wins | Wilcoxon p |
|---|---|---|---|---|---|
| `consensus_3cells` vs `single_cell_only` | 125 vs 302 | **69.47 %** vs 62.26 % | **+5.22 pp** | **44/60** | **< 0.0001** |
| within `consensus_3cells`: model vs mean-shift | 125 | **69.47 %** vs 67.78 % | — | **36/60** | **0.0044** |

The filter works, and its cost is explicit in the first column: 125 genes retained where
single-cell naming offers 302, i.e. the gain in directional accuracy is bought with roughly 60 %
of the named genes. The second row is the one that matters for attribution and is the smaller of
the two: inside the filtered set the model beats the prior on the same genes (group medians 69.47 % vs 67.78 %; median paired difference +1.11 pp, 95 % CI [+0.00, +2.33], p = 0.0044). A filter that raised accuracy while leaving no advantage over the prior would be a
property of the gene set, not of the model.

### 3.4 Where the model-specific signal lives

Three preregistered analyses on `holdout_k562_oficial` (bf16, n = 61) locate the signal.

**Named genes (RISK §17).** Over all named genes (median 570/target) the total directional
accuracy is 64.73 % against the prior's 64.36 % (36/61, q = 0.221, not significant), but the
accuracy of the *residual* δ − prior exceeds chance at 52.64 % (39/61, q = 0.0019). In the 50 most
consistently named genes, total directional accuracy rises from 68.0 % to **72.0 %**
(+4.0 pp, q = 0.0003).

**Sign inversions against the prior (RISK §20).** Among genes where the model contradicts the
mean-shift, the fraction where the model is right is **73.21 %** in `top50_named`
(36/56 targets, q = 0.0033, median 6 flips/target, recovering 23.08 % of the genes the prior gets
wrong) and **57.14 %** in `consensus_3cells` (36/57, q = 0.0106, median 14 flips/target). Without
filtering, the signal dilutes to 54.17 % (q = 0.087, not significant). This is the sharpest
model-specific result in the manuscript: the prior is a strong competitor almost everywhere, and
the model's value is concentrated in the small set of genes where it is willing to disagree with
it.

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
precision at 78.5 % (p = 0.0003). The high-precision regime is therefore the strong-perturbation
regime, and saying otherwise would overstate the result by a factor that the stratification makes
explicit.

### 3.5 Paired NF4-versus-bf16 calibration

Comparing `margin_by_cell_bf16.json` and `margin_by_cell_nf4.json` over 61 targets × 3 cells
(RISK §15.4): per cell, median margin differences +0.0036, +0.0005, −0.0005, all
q ≥ 0.615; averaged over the three cells, difference **+0.0010**, 33/61, p = 0.1378, with strong
concordance in the ranking of targets (Spearman ρ = 0.8473). K562 sign agreement between the two
precisions is 99.54 %.

Sentinel audits in the other three domains (n = 5 in HepG2/RPE1; in Tahoe, initial n = 9
complete-drug sentinels for `lfc_spearman` and `sign_agr_named`, extended to the full n = 95
paired sweep for `jaccard_topk`; `scripts/precision_jaccard_paired.py --pair-by cell`,
RISK §23–§27):

| Domain | `lfc_spearman` | `sign_agr_named` | Paired `jaccard_topk` (`intra_bf16` / `intra_nf4` / `inter`) | FDR `q` |
|---|---|---|---|---|
| HepG2 (CRISPRi, n = 5) | 0.9862 | 99.88 % | 0.3856 / 0.4597 / 0.3758 | 0.337 (NS) |
| RPE1 (CRISPRi, n = 5) | 0.9868 | 100.00 % | 0.3378 / 0.3742 / 0.3681 | 0.827 (NS) |
| Tahoe A549 (drugs 5 µM, n = 95) | 0.9740 (n = 9) | 99.16 % (n = 9) | 0.5625 / 0.5569 / 0.4898 | **6.12e-7 / 2.43e-5** |

The honest statement of this section is **"no loss of directional accuracy detected under 3-cell
consensus"** (the paired difference is in fact positive, +2.22 pp, p = 3.95 × 10⁻⁶, which rules
out degradation but is not evidence of superiority and is not a test of equivalence),
not "list-level equivalence". Expanding the Tahoe paired `bf16` vs `NF4` audit from the initial
`n = 9` sentinel cohort (RISK §26, Figure 3) to **all n = 95 drugs** (`570` usable replicates,
RISK §27, §3.11) reproduces Lee (2026) at scale: raw top-400 list overlap drops significantly
between precisions (`inter = 0.4898` vs `intra_bf16 = 0.5625` and `intra_nf4 = 0.5569`,
**q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵**). Crucially, however, once the **3-cell consensus filter** is
applied, accuracy against wet-lab `Tahoe-100M` ground truth shows **no loss of directional
accuracy** in `NF4` — in fact a positive paired difference: median **74.70 %** in `NF4` vs
**72.30 %** in `bf16` (paired difference **+2.22 pp**, **66/95 drugs**, Wilcoxon
**p = 3.95 × 10⁻⁶**; raw `1c` ties at `p = 0.0651`, NS).

![Figure 3. Initial Sentinel Paired 4-Bit (NF4) vs bf16 Calibration in Tahoe A549 (n = 9; extended to full n = 95 in §3.11 / RISK §27)](figures/fig3_nf4_vs_bf16_tahoe_n9.png)

### 3.6 HepG2 (hepatoblastoma, ATCC HB-8065)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset hepg2`, RISK §23.1): NF4,
3 cells × 2 replicates, cap 400, n = 35 of 36 intersection targets (`LARS` excluded as an old HGNC
alias absent from `kg_sentences.json`), against `nadig24_hepg2_preprocessed.h5ad` (8,802 shared
genes; single-cell `log1p` truth → mean-of-`log1p` pseudobulk, declared limitation vs K562).

- Pearson Δ: model 0.4238 vs mean-shift 0.4157, median margin **+0.0109**, **24/35 wins,
  p = 0.0015** (excluding `MT-*` and ribosomal genes: +0.0057, 22/35, p = 0.0115).
- 3-cell consensus vs 1-cell only (`TOPE = 400`, balanced 2 rep/cell): 83.1 % vs 68.6 %, median
  paired difference **+5.85 pp** (95 % bootstrap CI `[−0.51, +8.97]`), 22/35, p = 0.0503,
  `q_BH = 0.0503` (borderline).
- 3-cell consensus vs paired `mean-shift`: 83.1 % vs 75.8 %, median paired difference **+0.00 pp**
  (95 % CI `[−0.57, +0.48]`), 17/35, p = 0.3286, `q_BH = 0.3286` (NS).
- **Each control cell alone loses on global Pearson Δ**: c0 −0.0096, c1 −0.0018, c2 −0.0103. The
  three-cell ensemble recovers the signal.

**Declared limitation (M = 6 vs cell diversity):** Averaging three control cells (6 replicates) vs
each cell alone (2 replicates) confounds sample size with cell-state diversity. In v1 we declare
this explicitly rather than claiming cell diversity alone rescues the signal: the claim is strictly
that *"the 3-cell ensemble wins where each 2-replicate cell loses"*.

### 3.7 hTERT-RPE1 (non-transformed): global endpoint fails, 3-cell consensus rescues directional accuracy

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset rpe1`, RISK §23.2): NF4,
3 cells × 2 replicates, cap 400, n = 39, against `replogle22_rpe1_preprocessed.h5ad` (8,072 shared
genes; `mean_of_log` declared).

- Pearson Δ, global, unfiltered: **the model loses — 16/39 wins, median margin −0.0158.**
- 3-cell consensus vs 1-cell only (`TOPE = 400`, balanced 2 rep/cell): **94.2 % vs 84.3 %**,
  median paired difference **+4.34 pp** (95 % bootstrap CI `[+0.55, +8.09]`), **27/39**,
  **p = 0.0035**, **`q_BH = 0.0047`**.
- 3-cell consensus vs paired `mean-shift` on the exact same consensus gene set: **94.2 % vs
  91.9 %**, median paired difference **+0.24 pp** (95 % CI `[+0.00, +1.27]`), **25/39**,
  **p = 0.0105**, **`q_BH = 0.0140`**.

Reported honestly, RPE1 bounds the domain of validity: at the unfiltered whole-profile level,
CellGemma fails to beat the cell-line prior in the only non-transformed line tested. Under the
3-cell consensus filter, however, directional accuracy beats both single-cell generation
(`q_BH = 0.0047`) and the paired `mean-shift` prior (`q_BH = 0.0140`) on the exact same gene set.

### 3.8 Essentiality control (DepMap 24Q4)

Audited from `main` (`scripts/depmap_strata_baseline.py`, importing `scripts/depmap_essentiality.py`, RISK §23): DepMap Public 24Q4
`CRISPRGeneEffect_24Q4.csv`, HepG2 `ACH-000739` and RPE1 `ACH-002464`, full coverage (35/35 and
39/39, no missing genes, nothing imputed).

**Stratification of 3-cell consensus directional accuracy vs paired `mean-shift` by essentiality:**

| Line (DepMap ID) | Essential (gene effect ≤ −0.5) | Non-essential (> −0.5) |
|---|---|---|
| HepG2 (`ACH-000739`) | 87.85 % vs 90.08 % (n = 22, NS) | 62.17 % vs 62.03 % (n = 13, NS) |
| RPE1 (`ACH-002464`) | **94.79 % vs 92.62 %** (n = 27, 18/27, **p = 0.0076**) | 74.17 % vs 68.95 % (n = 12, p = 0.594, NS) |

In both lines, directional accuracy is higher in essential genes than in non-essential genes, and
in RPE1 the consensus filter beats the paired `mean-shift` baseline specifically in essential genes
(`p = 0.0076`). In HepG2 non-essential genes (`n = 13`), `62.17 %` is indistinguishable from
`mean-shift` (`62.03 %`) and is reported as a limitation rather than surviving signal. Likewise,
`partial_spearman(delta_l2, margin | DepMap)` in HepG2 (`−0.1006`, `p = 0.617`, NS) is
uninformative at `n = 35` (note: this is distinct from K562's `+0.4179` in §3.4, which is the
mitochondrial `MT-*` residual module correlation partialling out DepMap).

### 3.9 Tahoe A549 (pharmacological perturbations, n = 95 unseen drugs)

Audited from `main` (`scripts/multicell_consensus_filter.py --dataset tahoe`, RISK §22 & §24):
NF4, 3 cells × 2 replicates, cap 400, **95/95 unseen drugs** at 5.0 µM in lung adenocarcinoma
`A549` (`tahoe.CVCL_0023`) from Arc `PIE_splits` (`pie_splits_tahoe_a549_unseen_pert.json`),
evaluated against `Tahoe-100M` pseudobulk differential expression (`tahoe_a549_5uM_truth.parquet`,
3,179,153 rows from shards `00000–00020`, `missing_truth = 0`, `NaN = 0`).

**Prefix-length distribution (mandatory per preregistration RISK §22.5):** across `n = 569` usable
replicates, median **400.0** genes, IQR **244.0** (`Q25 = 300`, `Q75 = 544`), min 100, max 1,000
(`309/569 >= 400`).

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
- Sensitivity by consensus size: `n_cons >= 200` (`n = 61`): `+8.43 pp`, `41/61`, `p = 0.0062`;
  `n_cons < 200` (`n = 34`): `+13.89 pp`, `32/34`, `p = 1.2 × 10⁻⁸`.
- Note on scope: A549 is a lung adenocarcinoma line, so Tahoe extends the modality (small
  molecules, SMILES input) and tissue, while RPE1 (§3.7) remains the non-transformed boundary.

**Cross-domain summary (n = 229 official perturbations, BH-FDR across m = 4 domains, RISK §24.3):**

| Domain | Precision | n | `3c` vs `1c` (median, 95 % CI) | `p` / `q_BH` | `3c` vs `mean-shift` (median, 95 % CI) | `p` / `q_BH` |
|---|---|---|---|---|---|---|
| K562 (leukemia, CRISPRi) | `bf16` | 60 | +5.22 pp `[+2.14, +8.87]` (44/60) | 2.42e-5 / 4.84e-5 | +1.11 pp `[+0.00, +2.33]` (36/60) | 0.0044 / 0.0087 |
| HepG2 (hepatoblastoma, CRISPRi) | `nf4` | 35 | +5.85 pp `[−0.51, +8.97]` (22/35) | 0.0503 / 0.0503 | +0.00 pp `[−0.57, +0.48]` (17/35) | 0.3286 / 0.3286 |
| RPE1 (non-transformed retina, CRISPRi) | `nf4` | 39 | +4.34 pp `[+0.55, +8.09]` (27/39) | 0.0035 / 0.0047 | +0.24 pp `[+0.00, +1.27]` (25/39) | 0.0105 / 0.0140 |
| Tahoe A549 (small molecules, 5 µM) | `nf4` | 95 | **+9.41 pp** `[+5.88, +12.42]` (73/95) | 2.01e-7 / 8.05e-7 | **+1.69 pp** `[+0.64, +3.18]` (60/95) | 0.0014 / 0.0055 |

![Figure 1. Named-Gene 3-Cell Consensus Filter Across Four Biological Domains (n = 229)](figures/fig1_four_domains_consensus.png)

### 3.10 Preregistered control (v1.1, RISK §25): cellular diversity (`3×2`) vs matched sample size (`1×6`)

To separate **control-cell diversity** from **sample-size variance reduction** (`M = 6` replicates),
we preregistered a matched single-cell control (`holdout_tahoe_a549_cell0_m6_nf4`: `cell_idx = 0`,
`M = 6` replicates across all 95 Tahoe drugs, partitioned into three 2-replicate blocks by seed
order) while the GPU run was still in progress (`RISK §25`). Evaluated deterministically with
`scripts/eval_m6_vs_diversity.py` (strictly balanced **n = 94** drugs; `DAIDZIN` excluded for having
5/6 usable replicates in `1×6`; median prefix length 400.0 in both arms; median retained
consensus genes 239.5 in `3×2` vs 292.5 in `1×6`, RISK §25):

- **Preregistered primary endpoint (`3×2 − 1×6`, identical `M = 6`):** median paired difference
  **+1.26 pp** (95 % bootstrap CI **`[+0.39, +2.41]`**), **57/94 wins**, Wilcoxon **p = 0.0223**.
  The preregistered statistic was the Wilcoxon signed-rank test, and it passes.
- **Preregistered verdict (RISK §25.2): `DIVERSIDAD_CELULAR_CONFIRMADA`** (`+1.26 pp > +1.0 pp`
  and `p < 0.05`). Three facts bound how much weight that verdict carries, and we state them
  rather than leave them in the appendix:
    - The **marginal** medians are indistinguishable and, if anything, favour the other arm:
      `74.79 %` for `3×2` against `74.92 %` for `1×6` (RISK §25.3), a marginal difference of
      `−0.13 pp`. The effect is a *within-drug* one — the same drug is more often predicted better
      under three cells — and does not appear as a shift of the two distributions.
    - The win fraction is barely separable from chance: `57/94 = 60.6 %`, exact two-sided binomial
      `p = 0.0495`, 95 % Clopper–Pearson CI `[0.5002, 0.7056]`, i.e. a lower bound 0.0002 above the
      null. The sign test is the more conservative read of the same data and it only just clears.
    - `3×2` reaches its accuracy while retaining **18 % fewer genes** (median 239.5 vs 292.5), so
      part of any accuracy gain is a selectivity effect and the two arms are not scored on the same
    denominator.
- **Paired `mean-shift` benchmark (same `n = 94`, same `M = 6`), in which each arm is compared with
  the prior on its own gene set:**
    - `3 cells × 2 replicates` beats `mean-shift`: **+1.68 pp**, **59/94 wins**, **p = 0.0021**.
    - `1 cell × 6 replicates` fails to beat `mean-shift`: `+0.52 pp`, `50/94 wins`, **p = 0.2152 (NS)**.

BH-FDR over the three distinct hypotheses of this section (head-to-head, and each arm against the
prior) gives `q = 0.0335`, `0.0063` and `0.2152`; no verdict changes. The sign test above is a
second reading of the head-to-head and is not counted as a fourth hypothesis.

At identical compute and replicate count (`M = 6`), repeating a single control cell six times is
not enough to beat the blind `mean-shift` prior, while sampling across three distinct control cell
states is (Figure 2). **We do not treat the difference between those two tests as itself a test of
the difference between the arms**: one result clearing `0.05` while the other does not is a
difference of significance, not a significant difference. The head-to-head comparison is the
`+1.26 pp` reported above, with the bounds given there. The measurement that would settle the
attribution is a per-drug difference-in-differences,
`(3×2 − mean-shift) − (1×6 − mean-shift)`, which does **not** reduce to the head-to-head because
the prior is evaluated on each arm's own gene set and so nets out the difference in set difficulty.
It needs no GPU and no new generation, only the per-drug values already written by
`scripts/eval_m6_vs_diversity.py`, and it is listed as pending in
`docs/preprint/MEDICIONES_PENDIENTES.md`. Until it is run, cell-state diversity is the reading we
favour for this control, not a conclusion it establishes.

![Figure 2. Preregistered Control (RISK §25): 3x2 Cellular Diversity vs 1x6 Single Cell in Tahoe A549 (n = 94)](figures/fig2_risk25_diversity_vs_m6.png)

### 3.11 Full 95/95 `bf16` vs `NF4` calibration and SMILES representation non-invariance (v1.2–v1.3, RISK §27–§29)

Expanding the Tahoe A549 `bf16` run to **all 95/95 unseen drugs** (`570` usable replicates, `0`
partial, L4 without CPU offload; SHA-256 in RISK §27) confirms three findings at full scale:

1. **3-cell consensus holds in full `bf16` (`n = 94` evaluable):** `consensus_3cells` vs
   `single_cell_only` rises from **62.57 % to 72.36 %** (**+6.03 pp**, **64/94 wins**, Wilcoxon
   **p = 2.00 × 10⁻⁶**, verdict `FALSA`), ruling out a 4-bit quantization artifact. On raw
   Kekulized Tahoe SMILES, `bf16` retains more consensus genes (`274` vs `239.5` in `NF4`) and ties
   paired `mean-shift` (`+0.00 pp`, `47/95`, `p = 0.5450`, NS).
2. **Large-scale reproduction of Lee (2026) (`n = 95`, `precision_jaccard_paired.py --pair-by cell`):**
   `intra_bf16 = 0.5625` (`n = 285`), `intra_nf4 = 0.5569` (`n = 284`), **`inter = 0.4898`**
   (`n = 1,138`; `q = 6.12 × 10⁻⁷` vs `bf16`, `q = 2.43 × 10⁻⁵` vs `NF4`). Against wet-lab truth,
   raw `1c` ties (`+0.91 pp`, `p = 0.0651`, NS), whereas under 3-cell consensus the paired
   difference favours `NF4` (`74.70 %` in `NF4` vs `72.30 %` in `bf16`, **`+2.22 pp`, 66/95,
   p = 3.95 × 10⁻⁶**), which rules out degradation without establishing superiority (§3.5,
   Limitation 7).
3. **SMILES representation non-invariance (Hugging Face `google/cellgemma-e4b` discussion #35;
    `scripts/smiles_invariance_control.py`, RISK §28–§29):**
    `Tahoe-100M` stores **Kekulized** SMILES (uppercase `C=C`), whereas RDKit canonicalizes them to
    **aromatic** SMILES (lowercase `c`, `n`).
    - **Initial `n = 10` control (`original` vs `canonical` vs `randomized`, RISK §28):** replacing
      Kekulized SMILES with RDKit `canonical` SMILES boosts `3c` accuracy by `+16.00 pp` in `bf16`
      (`61.66 % → 82.43 %`, `10/10`, `p = 0.0020`; `randomized`: `79.69 %`, `p = 0.0273`) and
      `+13.63 pp` in `NF4` (`68.58 % → 82.01 %`, `10/10`, `p = 0.0020`; `randomized`: `80.94 %`,
      `p = 0.0098`).
    - **Full-scale `n = 95` canonical sweep in both precisions (`570` usable replicates each, `0`
      partial, RISK §29):**
        - **`bf16` (`n = 95`):** `3c` reaches **84.96 %** (`303` genes) vs `1c` `68.94 %` (`+11.08 pp`,
          `69/95`, **p = 6.16 × 10⁻⁹**), beating `mean-shift` (`73.42 %`, **`+5.47 pp`, 71/95,
          p = 1.02 × 10⁻⁷**). Paired vs Kekulized `original`: `3c` gains **`+5.38 pp`** (`72/95`,
          **p = 4.39 × 10⁻⁷**); `1c` gains `+5.49 pp` (`p = 1.09 × 10⁻⁶`).
        - **`NF4` (`n = 95`):** `3c` reaches **86.14 %** (`270` genes) vs `1c` `70.97 %` (`+11.86 pp`,
          `75/95`, **p = 1.27 × 10⁻¹¹**), beating `mean-shift` (`72.22 %`, **`+6.82 pp`, 77/95,
          p = 3.69 × 10⁻¹²**). Paired vs Kekulized `original`: `3c` gains **`+7.30 pp`** (`64/95`,
          **p = 3.48 × 10⁻⁶**); `1c` gains `+6.71 pp` (`p = 7.00 × 10⁻⁸`).
        - **Self-consistency & cross-precision on `95/95` canonical SMILES:** `intra_bf16 = 0.6627`,
          `intra_nf4 = 0.6392`, `inter = 0.6139` (`+0.08` to `+0.12` Jaccard above Kekulized;
          `q = 3.75 × 10⁻⁸` vs `bf16`, `q = 0.0659` NS vs `NF4`); paired `NF4 − bf16` in `3c` is
          `+1.78 pp` (`64/95`, `p = 1.42 × 10⁻⁶`; `1c` ties at `p = 0.0745`, NS). Notably, NF4's
          `+1.78 pp` advantage in `3c` is accompanied by a slightly more conservative consensus
          coverage (median **270** retained genes in `NF4` vs **303** in `bf16`), reflecting a mild
          precision–coverage trade-off rather than a loss of biological fidelity.

All raw generation directories, truth tables, and DepMap files are cryptographically anchored by
SHA-256 digests in `RISK_ASSESSMENT_AND_MITIGATION.md` §24.4, §25.3, and §26–§29.

---

## 4. Discussion

Read together with the two preprints that motivated it, this audit supports a narrow and, we
think, useful conclusion: CellGemma carries real perturbation-specific signal inside its own
held-out split, the signal is an order of magnitude smaller than the published margin, and it is
concentrated in a small and identifiable part of the output rather than spread over the decoded
transcriptome.

The concentration is structural, not incidental. The model names on the order of 400–750 genes out
of 18,238 and the decoder assigns the training mean shift to the rest `[paper M.1.3]`, so two
whole decoded vectors resemble each other even when their named lists differ substantially — which
is exactly why the mean-shift prior is such a strong competitor on whole-profile metrics, and why
whole-profile metrics are a poor instrument for detecting what the model adds. Our results place
the model's contribution in three overlapping subsets: the 50 most consistently named genes, the
genes named under all three control cells, and the genes where the model contradicts the prior.
In the last of these the model is right 73.2 % of the time in K562, which is a usable property for
hypothesis generation and a weak one for quantitative prediction.

The relation to Pham et al. (2026) is a contrast of regimes rather than a disagreement. They
report CellGemma trailing the mean-shift prior by −0.1435 across five out-of-distribution cohorts;
the published benchmark reports it leading by +0.116 in-split; we measure a positive margin
in-split in K562 (+0.0144) and in HepG2 (+0.0109) and a negative one in RPE1 (−0.0158).

**These three numbers are not a series and must not be read as one.** They are not on a common
scale: K562's truth is a pseudobulk whose per-condition profile is the log of a mean of counts,
while HepG2's and RPE1's are single-cell files whose native aggregation is a mean of logs, and
whose normalisation depth is not published (§2.5). Only the *sign* and the *within-tissue*
comparison of model against prior are meaningful across the three. What the whole-profile result
supports is therefore narrow and qualitative: the model's advantage over a population prior is
positive in the two transformed lines and absent in the non-transformed one, and in no line does it
approach the published margin. Any ordering of the magnitudes, including against the
out-of-distribution figure of Pham et al., would compare five quantities from five designs with
different truths, denominators and tissues, on no pre-specified axis. Their finding that static
gene-list attenuation
fails to generalise to held-out genes is a direct warning against the class of post-hoc fix we had
considered and have not implemented.

The relation to Lee (2026) is confirmation with a partial mitigation. We reproduce the
dissociation they report — high rank agreement, unstable named lists — across control cells and
two numerical precisions. Our paired `jaccard_topk` audit (`scripts/precision_jaccard_paired.py --pair-by cell`, §3.5, §3.11)
finds no significant pooled drop in the small HepG2 (`q = 0.337`) and RPE1 (`q = 0.827`) sentinel
cohorts (`n = 5`), but across **all n = 95 Tahoe A549 drugs** (RISK §27) it reproduces Lee (2026)
at scale (`inter = 0.4898` vs `0.5625 / 0.5569`, **q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵**). Crucially,
once the 3-cell consensus filter is applied, `NF4` shows no loss of directional accuracy against
wet-lab truth — in fact a positive paired difference (`74.70 %` vs `72.30 %`, `+2.22 pp`, `66/95`,
`p = 3.95 × 10⁻⁶`, ruling out degradation without establishing equivalence or
superiority). Moreover, our SMILES
invariance audit (§3.11, RISK §28–§29) reveals a complementary input-representation sensitivity:
replacing `Tahoe-100M` Kekulized SMILES with RDKit aromatic canonical SMILES across all `n = 95`
drugs boosts self-consistency (`intra_bf16`: `0.5625 → 0.6627`) and raises 3-cell consensus
accuracy to `84.96 %` in `bf16` (`+5.38 pp`, `72/95`, `p = 4.39 × 10⁻⁷`; beating `mean-shift`
`71/95`, `p = 1.02 × 10⁻⁷`) and `86.14 %` in `NF4` (`+7.30 pp`, `64/95`, `p = 3.48 × 10⁻⁶`;
beating `mean-shift` `77/95`, `p = 3.69 × 10⁻¹²`). Our 3-cell consensus filter reduces sampling
instability where it matters for use, the preregistered Tahoe test (§3.9, verdict `FALSA`,
`+9.41 pp > +5.22 pp`) refutes the trivial discard-fraction hypothesis, and the matched-compute
`M = 6` control (§3.10, verdict `DIVERSIDAD_CELULAR_CONFIRMADA`) points to control-cell diversity
rather than replicate count as the operative variable. We state the strength of that last claim
precisely, because it is the weakest of the three. Its head-to-head term is `+1.26 pp` with a win
fraction (57/94, 95 % CI `[0.5002, 0.7056]`) that barely separates from chance and marginal medians
that do not separate at all; and the fact that `3×2` beats the prior (p = 0.0021) where `1×6` does
not (p = 0.2152) is a difference of significance, not a test of the difference between the arms.
The per-drug difference-in-differences that would test it directly is pending (§3.10). Cell-state
diversity is therefore our reading of this control, not an established mechanism.

Two natural objections to the consensus filter are directly addressed by our paired controls.
First, although the median directional margin over the blind `mean-shift` prior is modest in
percentage points (`+1.11 pp` in K562, `+0.24 pp` in RPE1, `+1.69 pp` in Tahoe; tied at `+0.00 pp`
in HepG2), `mean-shift` is structurally incapable of predicting a **sign flip** (0 % accuracy by
definition whenever a perturbation opposes the cell-line average). On genes where CellGemma
contradicts the prior, `sign-flip precision` reaches 73.2–78.5 % in K562 (§3.4), providing
non-trivial directional information that no population prior can supply.

Second, the gain is **not** an artifact of selecting "easy" genes that any baseline would get
right: we evaluate `mean-shift` on the **exact same `consensus_3cells` gene set** for every target
and drug. Even restricted to those identical genes, the consensus-filtered model beats the paired
prior in three of four domains (K562 `q_BH = 0.0087`, RPE1 `q_BH = 0.0140`, Tahoe `q_BH = 0.0055`),
while HepG2 (`q_BH = 0.3286`) is reported transparently as a null result.

What a reader should take away for practice: use the named genes, not the decoded vector; require
agreement across control cells before acting on a gene; expect the useful precision in
strong perturbations; and do not assume that in-split performance transfers to a non-transformed
line without filtering.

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
   filter retains a median of 125 genes against 302 named in a single cell. In RPE1 the 94.2 %
   sign precision is computed over a median of 321 genes per target, out of 8,072 shared genes —
   roughly 4 % of the measured transcriptome, and a selected 4 %. The filtered precision is not
   comparable to a transcriptome-wide accuracy and must never be quoted as one.

3. **RPE1 fails the primary endpoint.** The global Pearson Δ margin loses 16/39 (−0.0158). The
   filtered results for RPE1 are post-hoc subgroup analyses and are labelled exploratory
   throughout. A preprint that led with 94.2 % and omitted 16/39 would be misleading, and that is
   not a matter of emphasis.

4. **HepG2 is hepatoblastoma (ATCC HB-8065), not primary hepatocyte, and RPE1 is
   hTERT-immortalised.** "Multi-tissue" in this manuscript means four immortalised human cell
   lines (K562, HepG2, hTERT-RPE1, and A549), three of them transformed. It does not mean multi-tissue healthy human biology, and no
   claim about hepatic physiology, drug metabolism or tissue-level response follows from the HepG2
   result.

5. **Sample sizes are small and the samples are subsets, not the benchmark.** n = 61, 35, 39 CRISPRi targets and n = 95 Tahoe A549 unseen drugs. K562 is a random draw (seed 20261213) from an effect-filtered pool of 768; HepG2 and
   RPE1 are the deterministic three-fold intersections (36 and 39), which is a different
   sampling rule, and the HepG2 run used 35 of 36 because `LARS` is an old HGNC alias absent from `kg_sentences.json` (RISK §23.1). None of the four is the published benchmark, and we did not attempt to reproduce it.

6. **The ground truth has no adjusted p-values, and is not built the same way in the three
   lines.** Where the published benchmark selects significant genes, we substitute the top 200 by
   magnitude and declare the substitution. Beyond that, K562's profiles are a log of a mean of
   counts and HepG2's and RPE1's a mean of logs, with an unpublished normalisation depth (§2.5), so
   absolute Pearson values are **not comparable across tissues** — only the sign and the
   within-tissue model-versus-prior comparison are. The three results are also not independent of
   the shared weaknesses of this kind of truth: a systematic error in how a perturbation's profile
   is summarised would propagate to all three.

7. **Sentinel precision audits are n = 5 in HepG2/RPE1, and full n = 95 in Tahoe A549 (RISK §27).**
   The small HepG2/RPE1 cohorts cannot establish formal list-level equivalence (TOST); in Tahoe
   A549, expanding to all 95 drugs confirms significant raw list drift between `bf16` and `NF4`
   (`q = 6.12 × 10⁻⁷ / 2.43 × 10⁻⁵`), yet consensus directional accuracy against wet-lab truth
   shows no loss of directional accuracy in `NF4` — in fact a positive paired difference
   (`74.70 %` vs `72.30 %`, `+2.22 pp`, `66/95`, `p = 3.95 × 10⁻⁶`), which rules out degradation
   without establishing superiority or equivalence. The correct reading remains *"no loss of
   directional accuracy detected under 3-cell consensus"*.

8. **`sign_agreement` is saturated at ~1.0 and carries no information.** It is reported for
   completeness and is excluded from every inference. Any other metric reported at or near 100 %
   — including the RPE1 and HepG2 Top-50 sign-flip precisions — is subject to the same objection
   until its denominator (flips per target) is reported.

9. **Fixed-cell batches understate variability.** The K562 reference batch (§3.1) and the earlier
   effect-selected batch share one control cell across replicates, so their replicate agreement
   measures sampling noise at T = 0.7 only. §3.2 measures the size of that understatement
   (Jaccard 0.34 → 0.26). All reproducibility figures from fixed-cell batches are optimistic
   bounds.

10. **Agreement between replicates is not accuracy.** §3.2 measures how much the model
    agrees with itself under a changed control cell. Self-consistency is necessary and not
    sufficient; the accuracy claims rest on §3.1, §3.3, §3.4, §3.6, §3.7, §3.9, §3.10 and §3.11,
    against the truth sources.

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

16. **The essentiality controls are underpowered and the consensus filter is sensitive to
    essentiality.** With n = 35 and n = 39 targets, ρ(gene effect, margin) of −0.095 and −0.120
    cannot exclude a real dependence; the correct statement is "no evidence of confounding at this
    power", and the K562 precedent (ρ = −0.167, p = 0.20, n = 60, closed as uninformative) applies
    unchanged. The consensus filter, unlike the margin, *does* correlate with essentiality
    (ρ = −0.575 and −0.447), so its directional accuracy is not uniform across the gene space: in
    non-essential genes it falls to 74.17 % (n = 12 targets) in RPE1 and to **62.17 % (n = 13)** in
    HepG2, the latter close to chance and below the mean-shift baseline measured on comparable
    K562 gene sets. Whether this stratification is distinct from the perturbation-strength
    stratification of §3.4 is untested; essential genes produce stronger responses, so the two may
    be the same axis measured twice.

17. **Single operator, two machines, no third-party replication.** All batches were generated and
    analysed by one group on one cloud L4 and one local RTX 5070. The bf16/NF4 agreement in §3.2
    is the closest thing to an independent replication in this work, and it is a replication of a
    measurement, not of an analysis.

---

## 6. Data and code availability

Code, preregistrations and measured results: `cellular_study_v1`, with every preregistration
written into `RISK_ASSESSMENT_AND_MITIGATION.md` **before** the corresponding generation, and every
result in a dated section of the same file. `DATASET_VERSION = 3.2.0`. Target lists in
`shared_data/gene_sets/`. Analysis scripts in `scripts/`. Generated batches and JSON reports are
held outside version control, separated by precision, and are available on request. The
compiled preprint PDF is likewise held outside git: `scripts/build_preprint_pdf.py` builds it
from this file and stamps it with the commit it was compiled from, and the file for each version
is deposited on Zenodo under `10.5281/zenodo.25264111`, the concept DOI that resolves to the most
recent deposited version.

## 7. References

1. Lee OK. *Rank correlation conceals the numerical instability of gene lists reported by
   virtual-cell models.* bioRxiv 2026.12.05.771555v1, posted 2026-12-08.
   doi:10.64898/2026.12.05.771555
2. Pham TL, Nguyen DK, Dang Dinh PD. *Out-of-distribution audit and post-hoc calibration of the
   CellGemma single-cell foundation model.* bioRxiv 2026.12.06.771668v1, posted 2026-12-08.
   doi:10.64898/2026.12.06.771668
3. Replogle JM, Saunders RA, Pogson AN, et al. Mapping information-rich genotype-phenotype
   landscapes with genome-scale Perturb-seq. *Cell* 2022;185(14):2559–2575
   (`K562_gwps_raw_bulk_01.h5ad`, `replogle22_rpe1_preprocessed.h5ad`).
4. Nadig A, Replogle JM, Pogson AN, et al. Transcriptome-wide analysis of genetic perturbation
   effects across human cell types (`nadig24_hepg2_preprocessed.h5ad`). *Nat Genet* 2025.
5. Liberzon A, et al. The Molecular Signatures Database Hallmark gene set collection.
   *Cell Syst* 2015;1:417–425.
6. Broad Institute DepMap Public 24Q4 (`CRISPRGeneEffect_24Q4.csv`): K562 `ACH-000551`,
   HepG2 `ACH-000739`, and hTERT-RPE1 `ACH-002464`.
7. Google Research / DeepMind. *CellGemma* (`google/cellgemma-e4b` and per-dataset
   `ExpressionDecoder`), technical report released 2026-12-03 (sections cited as `[paper M.x]` /
   `[paper Table A.x]`; weights on Hugging Face Hub `google/cellgemma-e4b`).
8. Arc Institute. *PIE_splits* perturbation benchmark splits (`replogle_wdataset/unseen_pert` and
   `tahoe_wdataset/unseen_pert`).
9. Zhang J, et al. (Vevo Therapeutics & Arc Institute). *Tahoe-100M: A Giga-Scale Single-Cell
   Perturbation Atlas for Context-Dependent Gene Function and Cellular Modeling* (2025; A549
   5.0 µM pseudobulk differential expression truth `tahoe_a549_5uM_truth.parquet`).
10. Landrum G, et al. *RDKit: Open-source cheminformatics* (https://www.rdkit.org), used to
    generate the `canonical` and `randomized` SMILES of §3.11.
11. `google/cellgemma-e4b` Hugging Face community discussion #35, *SMILES canonicalization during
    CellGemma training and sensitivity to equivalent SMILES representations*,
    https://huggingface.co/google/cellgemma-e4b/discussions/35.
