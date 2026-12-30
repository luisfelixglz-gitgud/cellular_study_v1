# Draft Forum Erratum & v1.5 Update — Google AI Developers Forum (Thread #214512)

**Status:** Draft (`v1.5`, 2026-12-29) — prepared for manual review and posting by the author on
`https://discuss.ai.google.dev/t/independent-4-domain-audit-of-cellgemma-e4b-3-cell-consensus-filtering-9-41-pp-on-tahoe-100m-paired-nf4-vs-bf16-calibration-zenodo-doi/214512`
and any linked community discussion.

---

## Erratum and v1.5 Audit Update (2026-12-29)

Following subsequent expansions, mechanistic negative controls, and an adversarial audit of my earlier v1.0/v1.1 post (2026-12-16), I am posting three factual clarifications and the updated v1.5 scope boundaries:

### 1. Citation & Attribution Correction (`10.64898/2026.12.06.771668v2`)
- The bioRxiv preprint **`doi:10.64898/2026.12.06.771668v2`** (*Mechanistic out-of-distribution audit of static-prior anchoring and post-hoc calibration in CellGemma*, posted 2026-12-14) is authored by **Pham The Lam, Nguyen Dinh Ky, Dang Dinh Phuc Duy, Nguyen Dang Linh Chi, and Pham Cam Phuong** (Hanoi Medical University and Bach Mai Hospital).
- Any informal reference conflating `10.64898/2026.12.06.771668v2` with **Michele Ronco** (`allkure.org`) was erroneous and is retracted. Ronco's public commentary regarding `ExpressionDecoder` zero-expression clipping carries no preprint or DOI; I tested the code-level clipping mechanism independently in `scripts/decoder_floor_audit.py` (`RISK §31, §35.1, §36.1`) without citing unverified external figures, and the mechanism was falsified as an explanation for RPE1's failure (`SUELO_DESCARTADO`; all 10 Spearman `ρ(clip, margin)` estimates across `bf16` and `NF4` are positive).

### 2. Zenodo Concept vs. Versioned Record DOIs
- My original post linked `https://doi.org/10.5281/zenodo.25264111` as the preprint DOI. In Zenodo's record hierarchy:
  - **`https://doi.org/10.5281/zenodo.25264110`** is the **concept DOI** (resolving automatically to the latest deposited version).
  - **`https://doi.org/10.5281/zenodo.25264111`** is the versioned record DOI for **v1.0** (`2026-12-16T02:14Z`).
  - **`https://doi.org/10.5281/zenodo.25292964`** is the versioned record DOI for **v1.1** (`2026-12-16T13:24Z`).
  - The v1.5 PDF will be deposited as a new version under concept DOI `10.5281/zenodo.25264110`.

### 3. Scientific Scope Boundaries Added in v1.5 (What Changed Since v1.1)
1. **Broad-list pan-perturbation echo is NOT ruled out (`RISK §32.7, §35.2, §36.2`):** While 3-cell named-gene consensus (`3 × 2`) consistently improves directional accuracy over single-cell lists (`1c`) at reduced gene coverage (retaining `125–303` median genes), out-of-sample `top-1000` invariant-gene auditing (motivated by Dong et al., `doi:10.64898/2026.12.07.771870v1`) shows that on **Tahoe-100M A549 in `bf16` (`n = 95`)**, removing the top-1,000 most frequent genes collapses the paired consensus gain (`retained-gain ratio = 0.118 <= 1/3`, verdict `CONSENSO_ES_ECO`). Tahoe `NF4` returns `CONSENSO_PARCIALMENTE_ECO` (`ratio = 0.648`), and K562, HepG2, and RPE1 leave too few non-invariant consensus genes (`3.0–35.8` median genes) to evaluate (`INDETERMINADO_LISTA_CORTA`).
2. **Beating `1c` does not guarantee beating the `mean-shift` prior on expanded gene sets (`RISK §33.2`):** Expanding HepG2 and RPE1 in `NF4` to deterministic alphabetical `A–C` prefixes (`union80`, `n = 80` each; non-random) preserves large `3c − 1c` gains (`+6.42 pp` and `+8.58 pp`), **but RPE1 `union80` shows no statistically significant difference against paired `mean-shift` (`Δ = +0.00 pp`, IQR `[−0.62, +0.63] pp`, Wilcoxon `p = 0.5559`)**, and HepG2 `union80` loses significance vs. `mean-shift` once its 4 overlapping `inter35` targets are excluded (`n = 76`, `+0.23 pp`, `p = 0.0815`).
3. **Primary CRISPRi whole-profile endpoint (precision-separated FDR) & CellGemma `Table A.5`/`Table A.9` comparison:** Keeping `bf16` and `NF4` in separate FDR families (`RISK §5.1`), on the preregistered two-sided exact binomial sign test (`Pearson Δ > mean-shift`), K562 (`bf16`, `m = 1`, `41/61`, unadjusted `p = 0.0099`) passes, while in `NF4` (`m = 2`) HepG2 (`24/35`, `p = 0.0410`, `q_BH = 0.0819`, NS; paired Wilcoxon `p = 0.0015`) and RPE1 (`16/39`, `p = 0.3368`, `q_BH = 0.3368`, NS) do not clear multiplicity (`m = 3` homogeneous `bf16` remains `BLOQUEADO_ARCHIVO_AUSENTE` pending `out/confirmacion_{hepg2,rpe1}_bf16.json`). Relative to CellGemma `Table A.5`/`Table A.9` (which report *means* over `k = 3` balanced PCA micro-pseudobulks, `[paper M.2.2, Table M.4]`), my condition-level *bulk/pseudobulk medians* are `8.06×` smaller in K562 (`+0.0144` vs. `+0.116`), `8.07×` smaller in HepG2 (`+0.0109` vs. `+0.088`), and sign-inverted in RPE1 (`−0.0158` vs. `+0.048`).
4. **Cross-precision (`NF4` vs. `bf16`) and SMILES sensitivity (`RISK §27–§30, §37`):** Full `n = 95` Tahoe calibration confirms significant top-400 list drift between `bf16` and `NF4` (`jaccard_topk` `0.4842` inter vs. `0.5630` `bf16` / `0.5496` `NF4` under `--dataset tahoe`), alongside positive paired `3c` directional differences in `NF4` (`+2.22 pp`, 95% bootstrap CI `[+1.02, +3.07] pp` on original Kekulized SMILES; `+1.78 pp`, `[+1.06, +2.83] pp` on RDKit aromatic canonical SMILES — no TOST equivalence test performed). Canonicalizing Tahoe Kekulized SMILES with RDKit `2026.9.3` raises `3c` directional accuracy to `84.96%` (`bf16`, vs. `73.42%` `mean-shift`) and `86.14%` (`NF4`, vs. `72.22%` `mean-shift`).
