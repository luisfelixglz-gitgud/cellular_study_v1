# notebook_context.md — cellular_study_v1 & Workflow Multi-LLM

**Última actualización:** 2026-12-21  
**Repositorio:** `cellular_study_v1` (público)

Contexto, no norma: si algo de aquí contradice a `CLAUDE.md` o al código, mandan `CLAUDE.md` y el código. Cada
afirmación lleva su procedencia: `[repo: fichero §]`, `[preprint: DOI]`, `[sin verificar]` o `[hipotesis]`.

## 1. Constitución de Ingeniería y Rigor Científico (Regla Cero)
- **Procedencia sobre umbrales:** Prohibido usar ruido sintético o Monte Carlo sobre fórmulas deterministas para marcar datos como `is_clean=True`. La puerta de admisión de `SOLUTION_SCHEMA` depende de la procedencia (`INFERENCE_BACKEND="cellgemma"` con al menos `MIN_SAMPLES_CLEAN` réplicas estocásticas a `CELLGEMMA_TEMPERATURE`).
- **Fallo ruidoso obligatorio:** Si se solicita modo científico sin GPU, pesos o dependencias (`torch`), lanzar `InferenceUnavailable`. Prohibido caer en silencio a un surrogate.
- **Filtro Idiot Index (< 6):** Descartar variables especulativas sin fundamento empírico o sobreingeniería prematura. Mantener entradas validadas de CellGemma (SMILES, genes/CRISPR + STRING, citocinas, contexto tisular) y leyes físicas calibradas.
- **No inventar constantes:** Toda constante biofísica debe derivarse de literatura o escalas temporales explícitas (`turn_duration_s`).
- **Ciencia y playtest separados:** Toda sesión externa se marca estructuralmente con `is_clean=False` (`reject_reason="external_playtest"`).
- **Portabilidad:** Prohibidas rutas absolutas fijas de Windows (`C:\`, `D:\`) en código fuente; deducir `REPO_ROOT` desde `__file__`, leer `HF_HOME` de variables de entorno y mantener finales de línea `LF` (`.gitattributes`).
- **Esquema Parquet auditado:** Todo cambio que altere la distribución de salidas exige incrementar `DATASET_VERSION` y mantener el split determinista por hash invariante al orden (`combo_key`).
- **Disciplina de ejecución y estadística:** Verificar `git status` antes de ejecutar cambios, avanzar con PRs serializados (`A -> B -> C`), `pytest` en verde, `ruff` (120 chars), y estadística no paramétrica (medianas, IQR, Wilcoxon/Mann-Whitney con FDR, Spearman).

## 2. Evidencia — CellGemma-E4B y Reproducibilidad

### 2.1. Medido en este repositorio
- **Variabilidad entre células de control:** el Jaccard del top-K baja de `0.3356` (misma célula) a `0.2595` (células distintas) en `bf16`, y de `0.3378` a `0.2548` en `NF4`; `q < 0.0001` en las dos `[repo: RISK_ASSESSMENT_AND_MITIGATION.md §14.1]`.
- **Consenso 3x2 (3 células x 2 réplicas) contra 1x6 (1 célula x 6 réplicas), Tahoe A549, `NF4`, `n = 94`:** diferencia pareada mediana de `+1.26 pp` en exactitud direccional, Wilcoxon `p = 0.0223`. El brazo 3x2 retiene menos genes (mediana `239.5` contra `292.5`) `[repo: RISK_ASSESSMENT_AND_MITIGATION.md §25.3]`.
- El consenso es `zero-shot`: no usa etiquetas para filtrar. Que no corrige fallas del decodificador es `[hipotesis]`.
- Mantener `source_sentence: "oficial_si_existe"` en el contrato de los lotes nuevos; un lote sin esa clave usó otro prompt y no se compara con ellos `[repo: RISK_ASSESSMENT_AND_MITIGATION.md §12.3]`.

### 2.2. Publicado por terceros
- **Pham et al., auditoría OOD de CellGemma** `[preprint: 10.64898/2026.12.06.771668 v2]`: alucinación sobre nulos, con norma L2 de `2.0088` contra `2.0196`. **No es una medición de este repositorio.**

### 2.3. Sin verificar, no citable
Cifras de Michele Ronco comunicadas en comentarios de LinkedIn, sin DOI ni datos publicados que conozcamos, y no reproducidas aquí `[sin verificar]`. No deben entrar en el manuscrito ni sostener una decisión.
- Alcance declarado: `MIX-Seq` contra `Broad PRISM`, 766 pares, 169 líneas celulares.
- Baseline agnóstico (*leave-one-out* drug mean): Pearson delta `0.755` vs. `0.124` zero-shot.
- Acantilado determinista (*deterministic cliff*): estados internos congelados `+0.218` (base) / `+0.198` (condicionado) -> frontera token de turno `+0.081` -> texto generado `+0.028` (`14/14`).
- Asimetría en `RPE1` (*hard clipping*): piso en cero comprime `65%-91%` de cambios negativos (`-0.835` a `-0.752`) dejando lineales los positivos (`+0.035` a `+0.228`).
- Probe lineal supervisado (`L2 Ridge`): `+0.239` vs. `+0.028` (`11/14`). Split `cell-line-disjoint` (5-fold CV, 20% líneas; NO *drug-disjoint*). Zero-shot reportado aparte: `+0.067`.
- **No comparar `+0.239` con cifras zero-shot:** el probe es supervisado.

## 3. Skills de agente
Las skills de agente (`SKILL.md`) son configuración local de cada herramienta. No están versionadas en este repositorio y nada de él depende de ellas.

## 4. Literatura Primaria
- CellGemma, *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma* (Google DeepMind, v1, 2026-12-07): https://www.biorxiv.org/content/10.64898/2026.12.02.770332v1
- Pham et al., *Mechanistic out-of-distribution audit of static-prior anchoring and post-hoc calibration in CellGemma* (v2, 2026-12-14): https://www.biorxiv.org/content/10.64898/2026.12.06.771668v2
- Chai & Karniadakis, *Asking the Cell-Response Language Model CellGemma: Prompt Coverage, Specificity and Inference Cost* (v1, 2026-12-14): https://www.biorxiv.org/content/10.64898/2026.12.11.773294v1
- Tahoe-100M (v3, 2025-05-10): https://www.biorxiv.org/content/10.1101/2025.02.20.639398v3
- scGPT (preprint v2, 2023-07-02; publicado en Nature Methods, 2024): https://www.biorxiv.org/content/10.1101/2023.04.30.538439v2 · https://doi.org/10.1038/s41592-024-02201-0
- RDKit docs: https://www.rdkit.org/docs/GettingStartedInPython.html
- DepMap / PRISM: https://depmap.org/portal/download/
- Minimum Bayes Risk (Vashurin et al., 2025): https://arxiv.org/abs/2502.04964
