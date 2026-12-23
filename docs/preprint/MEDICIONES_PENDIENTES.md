# Mediciones para el preprint: estado y comandos exactos (actualizado v1.4, 2026-12-23)

Estado consolidado al cierre de `v1.4` (`RISK_ASSESSMENT_AND_MITIGATION.md` §1–§35). Los ítems
históricos marcados como **COMPLETADO** se conservan con su comando reproducible (rutas portables)
y su referencia exacta en `RISK` / `PR`.

Regla que respetan todos los scripts: **una precisión por corrida y por informe (`RISK §5.1`)**. El
único sitio donde `bf16` y `NF4` aparecen en la misma tabla es el informe de calibración pareada
(`precision_jaccard_paired.py` / `nf4_vs_bf16_paired.py`), que es un informe de calibración y no
de resultados.

---

## Resumen de estado (`v1.4`, 2026-12-23)

| # | Medición | Estado | Evidencia / bloqueo |
| :--- | :--- | :---: | :--- |
| 1 | `jaccard_topk` pareado `bf16` vs `NF4` (`§A5`) | **COMPLETADO** (HepG2, RPE1, Tahoe) · *pendiente K562 `NF4` `cellidx` si no está archivado fuera de la máquina local* | `RISK §23–§24, §26–§27, §29, §33.1` (`n=5`, `n=35`, `n=39`, `n=95` kek. y can.) |
| 2 | Línea base `mean-shift` en `consensus_3cells` (HepG2 y RPE1, `§A6.1`/`§A16`) | **COMPLETADO** | `RISK §23.1–§23.2, §33.1–§33.2` (PR #107; `inter` `bf16`/`NF4` y `union80` `NF4`) |
| 3 | Estratos DepMap: `mean-shift` + `delta_l2` (`§A15`) | **PARCIAL** (`mean-shift` listo; `delta_l2` pendiente) | `RISK §23.1–§23.2, §35.4` (`depmap_strata_{hepg2,rpe1}.json`; falta `--effect-targets`) |
| 4 | Escritura `RISK §22–§24`, `PR #78` y denominadores Top-50 (`§A11`) | **PARCIAL** (cifras medidas; deuda de script `read_bulk_truth`) | `RISK §22–§24, §35.3–§35.4`; falta migrar 10 scripts a `read_truth()` (9 con `--dataset`; `RISK §23.2, §35.3`) |
| 5 *(antes 4b)* | `§3.10` DiD pareada `(3×2 − ms) − (1×6 − ms)` (`Tahoe NF4`, `n = 94`) | **COMPLETADO** | `RISK §34` (`+1.75 pp`, IC95 `[+1.11, +2.33]`, `62/32/0`, exacto `p = 1.934e-4`) |
| 6 *(antes 5)* | Controles GPU y muestras aleatorias pendientes | **PENDIENTE** | `HepG2`/`RPE1` `1×6` (GPU), lotes aleatorios de unión, `tahoe_bf16` en `§31`/`§32` |

---

## 1. `jaccard_topk` pareado `bf16` vs `NF4` — COMPLETADO (HepG2, RPE1, Tahoe)

Replica directamente a Lee (2026) (`doi:10.64898/2026.12.05.771555`, **`v2`**, 2026-12-10): Jaccard
`0.52` en K562 al cambiar de precisión mientras la correlación de rango se mantiene `> 0.94`.

- **Ejecutado y verificado:**
  - `Tahoe A549` kekulizado `n = 95`: `intra_bf16 = 0.5625`, `intra_nf4 = 0.5569`, `inter = 0.4898` (`q = 6.121e-7 / 2.425e-5`, `RISK §27, §33.1`).
  - `Tahoe A549` canónico `n = 95`: `intra_bf16 = 0.6627`, `intra_nf4 = 0.6392`, `inter = 0.6139` (`q = 3.750e-8 / 0.0659`, `RISK §29, §33.1`).
  - `HepG2 inter35` (`n = 35`): `intra_bf16 = 0.4109`, `intra_nf4 = 0.4165`, `inter = 0.3758` (`q = 0.1141 / 0.1533`, NS, `RISK §33.1`).
  - `RPE1 inter39` (`n = 39`): `intra_bf16 = 0.4676`, `intra_nf4 = 0.4599`, `inter = 0.4283` (`q = 0.0160 / 0.0508`, `RISK §33.1`).
- **Pendiente menor:** `K562 NF4 cellidx` (`--pair-by cell`) no está presente en el entorno de auditoría actual; ejecutar en la máquina que conserve ese lote:

```bash
uv run python scripts/precision_jaccard_paired.py \
  --bf16-dir <bf16-run-dir> \
  --nf4-dir <nf4-run-dir> \
  --dataset k562 \
  --pair-by cell \
  --out <out-json>
```

*(Nota: pasar siempre `--dataset tahoe|hepg2|rpe1` para evitar la cabecera por defecto `'k562'` registrada en `RISK §33.1`.)*

---

## 2. Línea base `mean-shift` en `consensus_3cells` (HepG2 y RPE1) — COMPLETADO

Resuelto el cableado de `§A16` en `scripts/multicell_consensus_filter.py` (PR #107). Las cifras
pre-auditoría (`99.35 %` en RPE1 y `81.25 %` en HepG2) quedaron sustituidas por las evaluaciones
reproducibles con `--dataset` y `--controls-json` explícitos:

- `HepG2 inter35 NF4`: `3c = 83.12 %` vs `ms = 75.78 %` (`+0.00 pp`, `p = 0.3286`, `RISK §23.1`).
- `HepG2 inter35 bf16`: `3c = 79.41 %` vs `ms = 76.24 %` (`+0.58 pp`, `p = 0.0143`, `q_BH = 0.0286`, `RISK §33.1`).
- `HepG2 union80 NF4` (`A–C`): `3c = 80.30 %` vs `ms = 77.83 %` (`+0.23 pp`, `p = 0.0459`; excl. 4 solapes `n = 76`: `p = 0.0815` NS, `RISK §33.2`).
- `RPE1 inter39 NF4`: `3c = 94.24 %` vs `ms = 91.87 %` (`+0.24 pp`, `p = 0.0105`, `RISK §23.2`).
- `RPE1 inter39 bf16`: `3c = 93.07 %` vs `ms = 86.27 %` (`+0.41 pp`, `p = 0.0015`, `q_BH = 0.0030`, `RISK §33.1`).
- `RPE1 union80 NF4` (`A–C`): `3c = 87.55 %` vs `ms = 85.20 %` (**`+0.00 pp`, `31/38/11`, `p = 0.5559`, empate**, `RISK §33.2`).

```bash
uv run python scripts/multicell_consensus_filter.py \
  --run-dir <run-dir> \
  --truth-bulk <truth-h5ad> \
  --dataset hepg2 \
  --controls-json shared_data/hepg2_controls_sample.json \
  --out <out-json>
```

---

## 3. Línea base y `delta_l2` por estrato DepMap — PARCIAL

- **COMPLETADO (`mean-shift` por estrato, `RISK §23.1–§23.2, §35.4`):** las cifras pre-auditoría (`99.1 %` y `60.3 %` en HepG2) quedaron sustituidas por `HepG2` (`ACH-000739`) esencial `87.85 %` vs `90.08 %` (`p = 0.5732`, `n = 22`) y no esencial `62.17 %` vs `62.03 %` (`p = 0.3281`, `n = 13`); y `RPE1` (`ACH-002464`, **nota: derivado aneuploide `RPE1-SS6` `CVCL_C8DS`, no `hTERT-RPE1` parental**) esencial `94.79 %` vs `92.62 %` (`p = 0.0076`, `n = 27`) y no esencial `74.17 %` vs `68.95 %` (`p = 0.5937`, `n = 12`).
- **PENDIENTE (`delta_l2` por estrato):** `depmap_strata_{hepg2,rpe1}.json` se ejecutaron sin `--effect-targets`, por lo que el diagnóstico de confusión entre esencialidad y fuerza de perturbación sigue abierto:

```bash
uv run python scripts/depmap_strata_baseline.py \
  --consensus-json <multicell-consensus-json> \
  --depmap <CRISPRGeneEffect.csv> --model-id ACH-000739 \
  --effect-targets <effect-targets-delta-l2-json> \
  --out <out-json>
```

---

## 4. Documentación en `RISK`, antecedente `PR #78` y denominadores de `sign-flip` (`§A11`) — PARCIAL

- **`RISK §22` (Tahoe), `§23` (HepG2/RPE1) y `§24` (cierre Tahoe + SHA-256):** **COMPLETADO** (todos los `[UNVERIFIED IN REPO]` cerrados en `PR #113`).
- **`PR #78` (`K562 DepMap n = 60`, `ACH-000551`):** **REGISTRADO** en `RISK §35.4` como referencia trazable (`Spearman = -0.1672`, `p = 0.2018`; pendiente solo su re-ejecución si se desea archivar el JSON en el mismo manifiesto).
- **Denominadores de flips por diana en `Top-50` (`§A11`):** **calculados en CPU (`RISK §35.3`)** (`torch 2.15.0+cpu` instalado localmente en `.venv`, **no** en `uv.lock`; pila GPU en `requirements-gpu.txt`) (p. ej. `RPE1 union80 NF4 top50`: mediana `0.0` flips/diana, `58/80` con cero flips, `147/155 = 94.84 %` agrupado frente a `100.00 %` mediana).
- **Deuda de script PENDIENTE (`RISK §23.2, §35.3`):** **diez** scripts aún llaman a `read_bulk_truth()` en vez de `read_truth()` (**nueve** aceptan `--dataset`: `confirm_truncation`, `margin_by_cell`, `module_response_eval`, `named_gene_enrichment`, `named_genes_accuracy`, `normalized_recovery`, `sign_flip_eval`, `source_phrase_effect`, `truncation_sweep`; más `select_effect_targets`).

---

## 5. *(antes §4b)* Cierre de `§3.10`: diferencia de diferencias (DiD) en `Tahoe NF4` (`n = 94`) — COMPLETADO

Evaluada sobre `eval_m6_vs_diversity_tahoe.json` (SHA-256 `cb728bb7…27d`, **`RISK §34`**):

- **DiD `(3×2 − ms) − (1×6 − ms)`:** mediana pareada **`+1.75 pp`**, IQR `[-0.84, +3.60]`, IC95 bootstrap **`[+1.11, +2.33]`**, **`62/32/0`**, Wilcoxon exacto **`p = 1.934e-4`**.
- **Desplazamiento del prior `ms(3×2) − ms(1×6)`:** `-0.11 pp` (IC95 `[-0.63, +0.46]`, `45/49/0`, exacto `p = 0.6990`, NS).
- **Cobertura retenida:** mediana `239.5` vs `292.5` genes (`-43.5` pareado, `p = 1.124e-12`).
- **Conclusión:** la palabra `DIVERSIDAD_CELULAR_CONFIRMADA` (`RISK §25`) queda respaldada por el estimador DiD pareado en `Tahoe A549` (`NF4`).

---

## 6. *(antes §5)* Pendientes reales (GPU, muestreo y auditorías sin correr)

1. **Control de 6 réplicas en UNA sola célula (`1×6`) para `HepG2` y `RPE1`** (GPU, ~2 h cada uno): hoy solo `Tahoe A549` (`NF4`) tiene control `M = 6` (`§34`). Sin él, diversidad celular y `M` siguen confundidos en `HepG2` y `RPE1` (`§A7`).
2. **Muestras aleatorias completas de la unión en `HepG2` y `RPE1`** (GPU): los lotes `union80` actuales (`RISK §33.2`) son prefijos alfabéticos **`A–C`**, no sorteos aleatorios de las uniones de `822` y `967` dianas.
3. **`tahoe_bf16` (`n = 95`) en `decoder_floor_audit.py level-b` e `invariant_echo_audit.py`** (CPU; los 95 JSONs `bf16` ya existen en disco): hoy `RISK §35.1` (`bf16`) tiene `m = 3` (`K562`, `HepG2`, `RPE1`) sin `Tahoe`.
4. **Eco invariante en lista ancha (`top-1000`, `RISK §32.7, §35.2`, PR #141):** sigue siendo `INDETERMINADO_LISTA_CORTA` en `K562`, `HepG2` y `RPE1` (en `RPE1 union80`, `98.87 % / 98.75 %` de solape dejando mediana `3.0` genes) y **`CONSENSO_PARCIALMENTE_ECO`** en `Tahoe NF4` (`70.54 %`, `ratio = 0.648`, `c2 = INDETERMINADO`, `q_activas = 0.2401`); un eco de lista ancha no queda descartado. *(Además, `biolab/cellgemma.py` aún requiere `revision=` en `hf_hub_download`, `AUDIT §A3` / `B5`.)*
5. **Re-ejecución opcional de `K562` `PR #78` (`DepMap`) y `delta_l2` por estrato (§3)** y migración `read_bulk_truth()` → `read_truth()` (§4).

