# Evaluación de riesgos y protocolo de mitigación — BioLab In-Silico

Fuente de verdad compartida por los agentes (planificación/PRs y ejecución local en la RTX 5070) para la **primera
corrida real con `INFERENCE_BACKEND=cellgemma`**. Leer antes de tocar el motor de inferencia o el análisis.

Convención: todo número sin fuente lleva la marca **[provisional, sin fuente]**. Se sustituye cuando haya dato
medido o cita; no se usa como criterio científico definitivo mientras la lleve.

Estado base: `main` con el PR #14 mergeado. La versión del dataset y el número de tests no se copian aquí (caducan):
`DATASET_VERSION` en `biolab/dataset.py`, `uv run pytest` para el conteo.

## 1. Matriz de riesgos

| ID | Riesgo | Impacto | Causa raíz (verificada en el repo salvo indicación) | Mitigación obligatoria |
|---|---|---|---|---|
| **R0** | **El modelo y el prompt no están validados** | Crítico | `CellGemmaSampler` está implementado pero nunca se ha ejecutado (`biolab/inference.py`, docstring "SIN VERIFICAR"). El id `google/cellgemma-e4b` **sí existe y es accesible** (medido 2026-12-10 en la RTX 5070: `hf download` de `config.json` OK, snapshot `6212145e`, con torch 2.11.0+cu128, transformers 5.27.0, bitsandbytes 0.50.2). Siguen sin verificar la carga completa y el prompt: `cell_line: … deltas:` es un formato propio, no el del entrenamiento del modelo. Un formato ajeno da texto que `_parse` rechaza (`InferenceUnavailable`) o, peor, números sin significado biológico. | Antes del piloto: leer la *model card* para el formato de prompt. Primera carga con `scripts/gpu_first_load.py` (Hub, versión de transformers, NF4, M=5 a T=0.7 sobre una combinación). Si el formato no coincide, se para y se abre un PR que adapte `build_prompt` a la *model card*; no se ajusta el parseo para "que pase". |
| **R0b** | **Contrato del modelo distinto del nuestro (confirmado)** | Crítico, bloqueante | Medido el 2026-12-10 en la RTX 5070: con nuestro prompt el modelo devuelve una lista `+GEN`/`-GEN` (ribosomales y mitocondriales, con repeticiones), no 29 números; `_parse` la rechaza. La [guía de inferencia](https://gemma.ai/models/cellgemma/inference/) y la [model card](https://gemma.ai/models/cellgemma/model-card/) definen otro contrato. **Entrada:** preámbulo fijo, frase de `kg_sentences.json` para knockdowns, `Source:` con los 1000 genes más expresados del control, `Mean Global prediction:` y `Target:`, envuelto en `<bos><|turn>user … <turn|><|turn>model`. **Salida:** lista ordenada de DEG residuales con signo; un `ExpressionDecoder` por dataset (`decoders/<dataset>/`, p. ej. `k562` CRISPR, `tahoe` fármacos) la convierte en LFC por gen. Nuestro prompt no lleva nada de eso (STRING no forma parte del contrato) y el perfil basal tiene 29 genes, no 1000. La guía dice además que **NF4 no está evaluado**, que bf16 pide ~18 GB y que hace falta `max_new_tokens` de hasta 8192. | Ninguna fila `cellgemma` es válida hasta adoptar el contrato oficial (decisión del propietario). Comparar siempre contra la línea base `mean_delta_global`: un [análisis en scverse](https://discourse.scverse.org/t/things-to-check-before-trusting-cellgemmas-perturbation-predictions/4183) encontró que esa base sola acertaba la dirección en K562 el 88 % de las veces, frente al 86 % del modelo. |
| **R1** | **Degradación de señal por cuantización NF4** | Alto | `CELLGEMMA_LOAD_4BIT=1` por defecto. La cuantización puede reducir la varianza entre réplicas o desplazar las predicciones. Magnitud desconocida para este modelo [sin medir]. | Medirlo, no suponerlo: el mismo lote piloto en NF4 y en `bfloat16` (si cabe en VRAM; el cargador exige ≥ 6 GiB libres), y comparar `snr_median` por `combo_key` con Wilcoxon pareado. **Medido (2026-12-10, RTX 5070, 11.91 GiB, 10.78 libres):** la carga NF4 con `device_map="auto"` falla ("Some modules are dispatched on the CPU or the disk"): lo que bnb no cuantiza (embeddings) queda en bf16 y el total no cabe. Plan de memoria [2b] medido: 7.731 B params, ~8.85 GiB en GPU sin offload (`embed_tokens_per_layer` 5.65 GiB y `embed_tokens` 1.35 GiB en bf16; el resto, 4-bit), cota inferior sin overhead de bnb ni activaciones. Causa probable del fallo: `device_map="auto"` reserva en GPU el módulo más grande cuando hay CPU en el plan. **Ruta 1 (por defecto):** todo en la GPU 0 (`{"": 0}`), ~1.9 GiB de margen; si no cabe, OOM ruidoso. **Ruta 2:** `CELLGEMMA_CPU_OFFLOAD=embed_tokens_per_layer`, que lleva ese módulo a CPU en fp32 (~11.3 GiB de RAM; el script comprueba la RAM libre antes) y nunca a disco. Cuesta latencia, y los módulos descargados quedan en fp32, más precisos, no menos. Las filas generadas con configuraciones de carga distintas no se mezclan sin registrar la configuración (ver `TODO.md`). |
| **R2** | **Fuera de dominio** | Alto | `shared_data/basal_profiles.json` solo tiene **A549, HEK293T, HeLa y K562**. Que el corpus de CellGemma se concentre en líneas oncológicas/inmunes es [sin fuente: verificar en la *model card*]. | Las campañas `is_clean=True` se limitan a esos cuatro linajes. Añadir uno nuevo exige su perfil basal con fuente. |
| **R3** | **Panel de genes pequeño** | Medio | El panel es `min(CELLGEMMA_N_GENES, genes del perfil)`: con 29 genes por linaje en el perfil actual, se modelan **29**, no 1000. El prompt sí incluye contexto STRING (hasta 200 aristas). | Documentar en cada informe el tamaño real del panel. Ampliar el perfil basal con fuente (p. ej. expresión de CCLE/DepMap) es un cambio de salida: sube `DATASET_VERSION`. **R3 quedó superado por R11:** el problema medido no es que el panel sea pequeño, sino que no está enriquecido en lo que el modelo predice. |
| **R11** | **El panel inicial de 29 genes no está enriquecido en la salida del modelo** | Crítico, bloqueante | Medido 2026-12-12: de los 29 genes del panel, 4 en la unión y 1 en la intersección de 5 réplicas de MYC; hipergeométrico p = 0,086 y p = 0,272, o sea indistinguible de un sorteo al azar. Pedir genes nominales a un predictor de listas DEG es un error de interfaz. Con 25 de 29 sin señal, `snr_median` cae y `is_clean` rechaza por `"snr_bajo"`. Ver §4e. | Leer módulos sobre el vector completo de 18.238 genes o sobre genes nombrados / residual δ − prior en vez de un panel nominal fijo. |
| **R12** | **El residual no existe en una perturbación simple** | Crítico, resuelto en v3.0.0 | `combo_k = add_k` sin combo, así que `resid_matrix` es idénticamente cero y el SNR del residual sale 0 para todos los genes: la fila se rechazaba siempre por `"snr_bajo"`. Ver §4g. | El SNR de una perturbación simple se mide sobre la dispersión del propio delta, con la columna `snr_basis` para no agregar las dos clases juntas. |

## 2. Criterios Go / No-Go para escalar el dataset en GPU

1. **Calidad estocástica.** Al menos el **60 %** [provisional, sin fuente] de las filas del piloto con
   `inference_backend == "cellgemma"` tienen `snr_median >= 2.0` (el umbral sí es el del código: `is_clean()`).
   **Importante:** se mide sobre *todas* las filas del piloto, no solo las `is_clean=True`. La puerta ya descarta
   `snr_median < 2.0`, así que entre las limpias la tasa sería 100 % por construcción. Para tenerlas, el piloto se
   envía con `filter_clean=false`.
2. **Estabilidad bioenergética.** Ningún turno `rest` sin estímulo termina con `homeostatic_collapse == True`. Se
   usa el indicador del motor en lugar de un corte de ATP inventado. Los turnos `rest` siempre son `is_clean=False`
   (`turno_solo_fisiologia`), así que este criterio se evalúa sobre filas no limpias, y el informe lo indica.
3. **Integridad.** El 100 % de las filas del piloto pasan `SOLUTION_SCHEMA` (lo garantiza `write_solutions`) y no
   tienen `NaN`/`inf` en `snr_median`, `epistasis_index` ni `atp_final`.

"Control positivo" sigue sin definir en el repo: hace falta elegir una perturbación con efecto conocido sobre el
panel de 29 genes (con cita) antes de usarla como referencia. Hasta entonces, el criterio 1 se aplica al piloto
completo.

## 3. Protocolo de la primera corrida (Windows, PowerShell 5.1)

```powershell
# 0. Estado real
git status; git log -1 --oneline            # main con #14 o posterior
# 1. Entorno: el orden importa (ver cabecera de requirements-gpu.txt)
uv sync --locked --inexact
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-gpu.txt
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
# 2. Caché de pesos: variable de entorno, nunca en el código. Ejemplo para esta máquina:
$env:HF_HOME = "D:\AI\stuffforai\.cache\huggingface"
uv run hf auth whoami                       # huggingface-cli está obsoleto
# 3. Modo científico (falla ruidoso si falta algo)
$env:INFERENCE_BACKEND = "cellgemma"; $env:CELLGEMMA_TEMPERATURE = "0.7"
```

Después: primera carga (R0) con `uv run python scripts/gpu_first_load.py`, y luego un piloto con `n_samples=6`
(el contrato admite 4 a 32; la puerta exige ≥ 5, `MIN_SAMPLES_CLEAN`) sobre los
cuatro linajes, enviado con `filter_clean=false`. Reportar `snr_median` (mediana e IQR) y la tasa del criterio 1
antes de escalar.

## 3b. Epistasis: riesgo del residual (no verificado)

El eje de epistasis del juego calcula `combo − (A + B)`. Verificado en el
[informe técnico](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf):

- **[paper M.7]** Para una intervención combinatoria multi-objetivo cuyas dos perturbaciones simples se vieron en
  entrenamiento, el modelo usa un prior aditivo `Δ̄additive = Δ̄pert,p1 + Δ̄pert,p2`, inyectado en el prompt con la
  etiqueta `Mean Additive prediction:` (**[paper M.2]**, junto a `Mean Perturbation prediction:` y
  `Mean Cell Line prediction:`). No es el mismo campo que `Mean Global prediction:`, que es el prior global del
  dataset (**[paper §4]**, **[docs]**).
- **Consecuencia:** el residual mide epistasis *entrenada* solo en ese régimen, hoy Norman CRISPRa en K562 con los dos
  genes vistos. Fuera de él (combos de CRISPRi, o genes no vistos) no existe `Δ̄additive`, y `combo − (A + B)` suma la
  epistasis con el error de extrapolación fuera de distribución del modelo. No es una medida válida de interacción.
- **[paper M.1.3]** El decoder se entrena por dataset "y para cada línea celular dentro de" los cribados CRISPRi de
  Nadig & Replogle, porque la profundidad objetivo y las distribuciones basales varían. **[paper M.4]** da una
  profundidad por dataset: 12 142 para Nadig & Replogle y 12 441 para Norman, no una por línea celular. Así que CRISPRi
  K562 y CRISPRa K562 son cabezales distintos, aunque compartan la línea.

Tareas en `TODO.md`. Para la perturbación simple que usa el PR actual, `Mean Global prediction:` es el campo correcto
y `Mean Additive prediction:` no aplica.

## 4. Diseño de la calibración NF4 frente a bf16

Objetivo: decidir si NF4, la única precisión que cabe entera en la RTX 5070, es aceptable para generar filas
`is_clean`. La guía oficial dice que NF4 no está evaluado (R0b).

**Configuraciones.**
- **bf16:** `CELLGEMMA_LOAD_4BIT=0` y `CELLGEMMA_CPU_OFFLOAD=embed_tokens_per_layer`. El embedding por capa va a la
  CPU en bf16 (~5.65 GiB de RAM; sin bnb no se fuerza fp32) y el resto, ~8.8 GiB, a la GPU. Estimado con el plan [2b];
  falta medirlo. Nunca a disco.
- **NF4:** la configuración por defecto, todo en la GPU.

**Diseño.**
- **Perturbaciones:** 10 knockdowns CRISPR en K562 (decoder `k562`, control de `controls_sample.json`). Los genes
  tienen que estar en `kg_sentences.json`. La lista queda por fijar y debe ir con cita (Replogle/Nadig).
- **Réplicas:** M = 5 por precisión y por perturbación, con las **mismas semillas** en las dos precisiones (pares).
- **Nivel 1, salida nativa** (no depende del decoder ni de la tarjeta de decisión): lista `+GEN`/`-GEN`.
  Métricas: concordancia de signo en los genes compartidos, Jaccard del top-K y Spearman del rango con signo.
- **Nivel 2, LFC por gen** (requiere el decoder, opción 1 de la tarjeta): Spearman y concordancia de signo del LFC.
- **Criterio, relativo y no absoluto.** La discrepancia NF4↔bf16 se compara con la discrepancia bf16↔bf16 entre
  réplicas, que es el suelo de ruido a T=0.7. Prueba: Wilcoxon pareado por perturbación (inter frente a intra) y FDR
  sobre las métricas. NF4 pasa si la discrepancia inter no supera la intra más un margen
  **[provisional, sin fuente]**. Un umbral fijo tipo ρ ≥ 0.9 **[provisional, sin fuente]** solo se reporta, no decide.
- **Línea base `mean_delta_global`.** Para el Go/No-Go "el modelo mejora a la línea base" hace falta la **verdad
  observada** (LFC medido en Perturb-seq K562). Sin ese dato solo se mide cuánto se separa el modelo de la línea base,
  no si acierta. Es una dependencia de datos abierta.
- **Coste.** La guía usa `max_new_tokens` de hasta 8192: 10 × 5 × 2 = 100 generaciones. Se mide el tiempo de la
  primera antes de lanzar el lote; truncar a top-K cambia la lista, y si se trunca se hace igual en las dos precisiones.

### 4b. R6 — Techo de VRAM y réplicas truncadas (medido, 2026-12-10)

**Medido** `[repo]` en la RTX 5070, NF4, un knockdown de MYC con `max_new_tokens=8192`:

| Réplica | Tiempo | Palabras de la salida |
|---|---|---|
| semilla 0 | 69.7 s | 461 |
| semilla 1 | 437.4 s | 4097 |
| semilla 2 | > 4 h, sin terminar | — |

Durante la semilla 2: `nvidia-smi` da 11 738 MiB de 12 227 usados (96 %) y la GPU al **43 %** de utilización. Una GPU
al 43 % con la memoria llena no está limitada por cómputo: está esperando transferencias. En Windows (WDDM) el
asignador no falla cuando se agota la VRAM, desborda a RAM del host, así que el único síntoma es que el *throughput* se
hunde (de ~6.6 palabras/s en la semilla 0 a menos de 0.6 tokens/s en la semilla 2, **≥ 12×** más lento).

Lo que crece entre réplicas no son los pesos (3.26 GiB, medidos en la primera carga) sino la **caché KV**: el prompt
del contrato lleva dos listas de 1000 genes y la salida puede llegar a 8192 tokens.

Consecuencias de diseño, ya implementadas en `scripts/calibrate_precision.py`:

1. **Una réplica que acaba por tope de tokens y no por EOS se descarta.** Sus genes no emitidos no significan "este
   gen no cambia": el decoder les pondría residual 0, es decir la línea base del dataset. Eso es imputar en silencio y
   lo prohíbe la regla cero. El informe lista `truncated_replicas` y avisa si quedan menos de `MIN_SAMPLES_CLEAN`
   réplicas usables.
2. **Cada réplica informa de lo que de verdad generó:** tokens reales (no palabras), si paró en EOS, tokens/s, pico de
   VRAM asignada, VRAM libre al terminar, y número de genes, repeticiones y genes fuera del vocabulario. Un bucle
   degenerado se distingue así de un cuello de memoria, que en el tiempo de pared se parecen.
3. **Agrupar réplicas en una sola pasada (`--batch`) no sirve en NF4 con esta GPU:** multiplica la caché KV, que es
   justamente lo que está al límite. Queda disponible porque sí tiene sentido con un tope de tokens bajo.

**Criterio de parada, derivado del contrato y no de un tope arbitrario.** El propietario decidió (2026-12-11) medir
la distribución real de longitudes hasta EOS y descartar toda réplica truncada. Medir esa distribución con
generaciones de 8192 tokens es justo lo caro, así que el tope se acota por donde el contrato ya lo acota:
`[paper Ec. M.8, Tabla M.3]` la secuencia residual es una lista **rankeada de genes distintos**, alternando subidos y
bajados por |residual|, *de longitud variable determinada por el número de desplazamientos diferenciales con
respuesta*. El informe no fija una longitud máxima; lo que sí fija es que **ningún gen se repite**. Para Nadig &
Replogle, el dataset del decoder `k562`, los genes que entran en la secuencia objetivo son los que pasan un puntaje
de Wilcoxon ≥ 3.7 `[paper Tabla M.4]`.

De ahí el criterio implementado: `cellgemma.repeated_gene_stopper` corta la generación en el **primer gen repetido**,
y la réplica queda marcada con `off_contract_repeat`. Una salida que repite un gen ya no es una lista del contrato,
así que cortarla no pierde información; y al cortarla en el momento, la caché KV no llega al tope de tokens, que es
el origen de R6.

**Por qué este criterio no sesga, y qué queda por medir.** Un tope fijo de tokens sí sesgaría: truncaría antes las
perturbaciones con muchos efectos reales, y como la réplica truncada se descarta, el dataset perdería precisamente
los genes más activos. El corte por repetición no tiene ese efecto, porque una lista legítima, por larga que sea, no
repite genes y sigue hasta su EOS. Lo que queda por medir, y es la primera salida del informe de calibración
(`eos_token_length`: mediana, IQR, mínimo y máximo): si alguna réplica legítima llega a 8192 tokens **sin** repetir
ningún gen. Si eso pasa, el tope sí está cortando listas válidas y entonces sí hay sesgo que tratar. Hasta medirlo,
queda como riesgo abierto.


### 4c. R7 — Ninguna réplica termina en EOS (medido, 2026-12-11)

Primera corrida instrumentada en la RTX 5070, NF4, knockdown de MYC, `max_new_tokens=8192`, M = 5.
R6 queda resuelto: 9–31 s por réplica, 9–18 tokens/s, pico de 9.62 GiB. Pero:

| Semilla | Tiempo | Tokens | Genes | Primer repetido | ¿EOS? |
|---|---|---|---|---|---|
| 0 | 31.1 s | 302 | 151 | GYPB | no |
| 1 | 8.9 s | 158 | 79 | PRDX5 | no |
| 2 | 16.6 s | 292 | 146 | POLR3G | no |
| 3 | 27.3 s | 464 | 232 | RPL14 | no |
| 4 | 17.0 s | 278 | 139 | FAXDC2 | no |

Las cinco repiten un gen y **ninguna** emite EOS, así que con el criterio del PR #19 se descartan las
cinco y quedan 0 de 5 réplicas usables. Con ese criterio no hay dataset.

**Lo que la medida no distingue, y es la pregunta.** La parada cortó la generación en el primer gen
repetido, así que no sabemos qué venía después. Dos lecturas compatibles con estos datos:

1. La lista acabó de verdad en 79–232 genes y el modelo, en vez de emitir EOS, siguió hablando y
   repitió. Entonces los genes previos son la lista completa y **descartarlos es nuestro error**.
2. La repetición es el comienzo de un bucle degenerado. Entonces descartar es correcto, y hay que
   averiguar por qué degenera.

A favor de la primera: 79–232 genes es una longitud plausible para un knockdown, porque la secuencia
objetivo de Nadig & Replogle solo admite los genes con puntaje de Wilcoxon ≥ 3.7 `[paper Tabla M.4]`,
no los 18 238 del dataset. A favor de la segunda: la corrida de ayer, sin parada, llegó a 4097
palabras, y la sonda de `gpu_first_load` mostró repeticiones de genes ribosomales y mitocondriales.

**Verificado `[docs]`:** nuestro manejo de la parada es exactamente el de la guía oficial
(`eos_token_id=[tokenizer.eos_token_id, convert_tokens_to_ids("<turn|>")]`), la guía no aplica ningún
corte top-K a la salida y dice que el modelo para por sí mismo. Que no pare es, por tanto, una
desviación del comportamiento documentado, no un descuido de nuestra llamada.

**RESUELTO (medido, 2026-12-11): era nuestro error.** Con `--max-new-tokens 1024` y sin cortar:

| Semilla | Tiempo | Tokens | Genes | 1er repetido | Cola (50 últimos) | ¿EOS? |
|---|---|---|---|---|---|---|
| 0 | 53.9 s | 923 | 461 | #151 | 0.00 | **sí** |
| 1 | 56.5 s | 1024 | 511 | #79 | 0.04 | no, tope |
| 2 | 54.8 s | 1024 | 511 | #146 | 0.04 | no, tope |
| 3 | 55.3 s | 1024 | 512 | #232 | 0.00 | no, tope |
| 4 | 55.7 s | 1024 | 512 | #139 | 0.00 | no, tope |

La fracción de repetidos entre los últimos 50 genes es 0.00–0.04: **no hay bucle**, son deslices
aislados, 5 a 7 repetidos en ~500 genes (≈ 1 %). Y la semilla 0 **sí cerró con EOS**, a 923 tokens y
461 genes, cuando el primer repetido había caído en el gen #151. Es decir: la lista legítima seguía
300 genes más allá del punto donde la parada del PR #19 la cortaba. Cortar en el primer gen repetido
mutilaba listas válidas, y descartarlas después borraba el 100 % de las réplicas. Corregido: la
parada pasa a ser opcional (`--stop-on-repeat`, solo diagnóstico) y por defecto no se corta.

**Qué se hace con los repetidos (regla blindada, confirmada por el propietario el 2026-12-12).** El contrato no lo dice, porque las secuencias de entrenamiento no
los tienen `[paper Ec. M.8]`, y el código de la guía tampoco deduplica `[docs]`: al escribir el
residual por índice, la última aparición sobreescribe a la primera sin avisar. `dedupe_keep_first`
conserva la **primera** aparición, porque la posición *es* el rango y la primera es la mejor
rankeada; la segunda mención es el artefacto. Los rangos y los tamaños `len(up)`/`len(down)` que
recibe el decoder se calculan ya sobre la lista deduplicada. El recuento va al informe: si algún día
sube de ese ~1 %, deja de ser un desliz. El mismo gen con los dos signos se cuenta aparte, porque es
una contradicción, no un duplicado.

Cómo queda blindada, a pedido del propietario:

- **Un solo camino.** La regla vive en `cellgemma.dedupe_keep_first`, la llama `decoder_features` y de
  ahí sale todo. `calibrate_precision.py` no la reimplementa: llama a la misma función. `decode_lfc`
  devuelve un `DecodedResidual` con campos nombrados, así que añadir trazabilidad no rompe a quien
  llama ni invita a indexar por posición.
- **Seguro, no confianza.** `decoder_features` lanza `DecoderContractViolation` si al decoder llegan
  índices repetidos o si el número de filas de rasgos no coincide con el de índices. Si alguien quita
  o invierte la deduplicación, eso salta en vez de escribir dos veces el mismo residual.
- **Tests de regresión.** Uno sustituye `dedupe_keep_first` por una versión que no deduplica y exige
  que el seguro salte; otro fija que se conserva la primera aparición y no la última; otro, que
  `decode_lfc` registre los duplicados y sus posiciones.
- **Trazabilidad por fila.** Cada réplica registra cuántos duplicados tenía, en qué posiciones y qué
  genes eran, y cuántos genes traían los dos signos. Así se puede revisar la regla más adelante sin
  regenerar nada.

**Desviación deliberada del código oficial.** `[docs]` El `parse_output_sentence` de la guía no
deduplica, y al escribir el residual por índice la última aparición sobreescribe a la primera sin
avisar: el pipeline oficial se queda, en silencio, con la mención peor rankeada. Nos apartamos de eso
a propósito. La regla es `[hipotesis]`: es la lectura coherente con que la posición sea el rango
`[paper Ec. M.8]`, pero no está verificada contra datos. Queda por falsar en el paso 3, comparando
las dos reglas (primera frente a última aparición) contra el conjunto de validación de K562; con ~1 %
de genes afectados, la diferencia esperada es pequeña, y eso también hay que decirlo.

Esto todavía no cambia ninguna distribución de salidas, porque `biolab/inference.py` aún no usa este
módulo. **Decidido:** el PR que conecte el módulo al Parquet añade las columnas de trazabilidad
(`n_duplicates`, `duplicate_positions`) y sube `DATASET_VERSION` ahí, no antes.

**Lo que queda por medir.** Solo conocemos una longitud real hasta EOS (923 tokens): a las otras
cuatro las cortó el tope de 1024 que se puso a propósito. Hasta tener las cinco no se puede fijar el
tope con margen. A 18.4 tokens/s medidos, una corrida con `--max-new-tokens 4096` cuesta como mucho
~3.7 min por réplica, unos 19 min las cinco. Con listas que cierren alrededor de 1000 tokens, una
fila limpia (M = 5) sale por ~5 min en NF4; bf16 con descarga a CPU sigue sin medir.

**Medición que lo decide, y es barata.** `--allow-repeats` desactiva la parada y mide, sobre el texto
completo, dónde cae cada repetición y qué fracción de los últimos 50 genes son repetidos
(`tail_repeat_fraction`): cerca de 1 es bucle, cerca de 0 son deslices aislados. Con
`--max-new-tokens 1024` cuesta un minuto por réplica. Las réplicas así generadas son diagnóstico, no
datos limpios: el tope las trunca a propósito.

### 4d. R8 — El residual depende de qué genes cubre cada réplica

`decode_lfc` pone residual 0 a todo gen que la réplica no nombra, es decir, deja ese gen en la línea
base del dataset. Eso es correcto por réplica: es lo que significa "residual". Deja de serlo al
agregar M réplicas que cubren conjuntos distintos de genes.

Un gen nombrado en *m* de las *M* réplicas tiene su media arrastrada hacia la línea base en una
proporción (M − m)/M, y una varianza entre réplicas que mide **cobertura**, no biología. Con las
longitudes medidas arriba (79 frente a 232 genes, un factor 3), los genes del final de la lista
rankeada quedan sistemáticamente atenuados, y el `snr_median` de la fila depende de cuántas veces
cada gen entró en la lista.

Dos consecuencias que hay que mirar antes de fiarse de una fila `is_clean`:

- El panel del juego son 29 genes `[repo]`. Si la lista de un knockdown no los incluye, esos 29 genes
  se quedan en la línea base y la fila no lleva señal donde el juego mide, aunque pase la puerta.
- La puerta de SNR puede aprobar o rechazar por cobertura. Hay que reportar, por gen, en cuántas
  réplicas apareció, y no agregar genes con cobertura parcial sin decirlo.

### 4e. R11 — El panel del juego no está enriquecido en la respuesta del modelo (medido, 2026-12-12)

Hallazgo bloqueante, anterior al paso 3. No es un problema del modelo ni de la perturbación elegida:
es un error de interfaz entre el motor y el contrato de CellGemma.

**Medido** sobre la corrida MYC / NF4 / M=5 del 2026-12-11, con
`scripts/analyze_repeat_profile.py` sobre los prefijos no degenerados `[repo]`:

| Conjunto | Genes | Fracción de los 18.238 del dataset | Aciertos esperados al azar en 29 | Observados | p(≥ obs) |
|---|---|---|---|---|---|
| Unión de las 5 réplicas | 1.065 | 5,8 % | 1,69 | 4 | 0,086 |
| Intersección de las 5 | 198 | 1,1 % | 0,31 | 1 | 0,272 |

Prueba hipergeométrica con N = 18.238. **Ninguno de los dos es significativo: el panel de 29 genes se
comporta como una muestra al azar del transcriptoma, sin enriquecimiento en el programa de respuesta a
la caída de MYC.** El único gen de la intersección es `MT-CO1`, mitocondrial y de los más expresados de
cualquier célula, que entra en casi toda lista de DEG por efecto techo de expresión y no por biología
de la perturbación.

**Causa raíz.** Los 29 genes de `shared_data/basal_profiles.json` son genes canónicos de libro de
texto (`EGFR`, `IL6`, `TNF`, `GSTM1`, `BRCA1`…), no derivados de la biología de K562. Varios no se
expresan de forma apreciable en una eritroleucemia, y `GSTM1` está delecionado en línea germinal en
una fracción grande de la población `[hipotesis: no verificado en una fuente primaria en este repo]`.
Un gen que no se expresa no puede estar diferencialmente expresado, así que el modelo no lo nombra
nunca: **eso es una respuesta correcta, no un hueco de cobertura.** CellGemma emite una lista rankeada
de los genes que **sí** cambian de forma significativa, con un umbral de entrada de Wilcoxon ≥ 3,7 en
Nadig & Replogle `[paper Tabla M.4]`. Pedirle 29 genes nominales a un predictor de listas DEG es
erróneo por construcción.

**Por qué es una puerta dura y no solo una pérdida semántica.** Camino verificado en el código:
`game_backend/adapter_v2.py:374` toma `genes = list(single_sets[0].deltas[0])`, que es el panel que
devuelve `ReplicateSampler.gene_panel` (`biolab/inference.py:349`); sobre **ese** conjunto se calculan
`residual_degs`, `epistasis_index`, el encuentro de boss y
`snr_median = np.median([g.snr for g in residuals])` (`adapter_v2.py:629`). Con 25 de los 29 genes sin
nombrar, su residual y su dispersión entre réplicas son ≈ 0, la mediana cae por debajo de 2,0 y
`biolab/dataset.py:554` rechaza la fila con `"snr_bajo"`. **El primer lote científico en K562 saldría
vacío con el modelo funcionando bien.** R11 es la misma raíz que R8 vista desde el otro extremo: R8
dice que la cobertura contamina la varianza, R11 dice que donde el juego mide no hay cobertura.

**Mitigación (decisión del propietario, pendiente).** Leer **módulos** sobre el vector completo de
18.238 genes que ya produce el decoder, en lugar de genes nominales. Los módulos del motor ya son
agregados y no genes sueltos: `mito_capacity` y `antiox_capacity` se calculan en
`biolab/homeostasis.py:339` como expresión media del panel dividida por la mediana del perfil, hoy con
3 genes cada uno (`MITO_GENES`, `ANTIOX_GENES`, `HORMONE_RECEPTORS`). Ampliar cada módulo a un conjunto
de genes definido y presente en K562 conserva la semántica fisiológica, usa la salida que el modelo da
de verdad y mide el SNR sobre genes que se mueven. Alternativas descartadas por peores: rederivar el
panel desde la intersección de 198 genes ata el motor a una sola perturbación, y cambiar el menú de
perturbaciones para que peguen al panel es ajustar la biología al código. Cualquiera de las tres sube
`DATASET_VERSION`.

**Medida que falta.** `plan.panel_genes_in_dataset` del informe (`scripts/calibrate_precision.py:444`):
cuántos de los 29 están en el vocabulario del dataset k562. Si son 29, el panel está presente y el
modelo no lo mueve; si son menos, parte del panel no es ni direccionable.

### 4f. Corrección del criterio de cola degenerada (medido, 2026-12-12)

El criterio del PR #25 (primera ventana de 50 genes con densidad de repetidos ≥ 8 %) **recortaba listas
limpias**, que es el sesgo que se había quitado al retirar la parada por primer gen repetido. Medido:
la réplica nf4/3 tiene 8 repetidos en 649 genes (tasa 0,012) y cerró con EOS, y el criterio le marcaba
degeneración en el gen 351, descartando 299 genes válidos. Con 8 repetidos sueltos basta que 4 caigan
por azar en la misma ventana.

Tasas de repetidos de la **cola** a partir del punto que marcaba ese criterio `[repo]`:

| Réplica | Genes | Repetidos | Tasa global | Corte viejo | Tasa de la cola |
|---|---|---|---|---|---|
| nf4/0 | 461 | 6 | 0,013 | — | — |
| nf4/3 | 649 | 8 | 0,012 | 351 | **0,020** |
| nf4/4 | 1.345 | 93 | 0,069 | 551 | 0,109 |
| nf4/1 | 2.048 | 312 | 0,152 | 501 | 0,199 |
| nf4/2 | 2.048 | 362 | 0,177 | 701 | 0,260 |

La separación es de un orden de magnitud, así que el umbral del 5 % cae en el hueco. El criterio nuevo
exige un **escalón**, no solo una cola sucia: se corta en la posición que maximiza (tasa de la cola −
tasa del prefijo) entre las que tienen la cola ≥ 5 % y el prefijo por debajo, con al menos 100 genes a
cada lado. Pedir el escalón es lo que evita el fallo opuesto: una lista degenerada de principio a fin
(tasa global 0,177 en nf4/2) se cortaría en el gen 1 y se perdería entera. Tres tests de regresión fijan
las dos direcciones del error. El 5 % y los 100 genes siguen siendo **provisionales, sin fuente**, y se
fijan con más perturbaciones.

### 4g. R12 — El residual no existe en una perturbación simple (medido, 2026-12-12)

Camino verificado en el código. `game_backend/adapter_v2.py` pone `combo_k = add_k` cuando no hay combo,
así que `resid_matrix` es **idénticamente cero en todas las réplicas**; `replicate_snr`
(`biolab/inference.py`) calcula 0/0, lo pasa por `nan_to_num` y devuelve 0.0 para todos los genes;
`snr_median` sale 0.0 y `biolab/dataset.py` rechaza la fila con `"snr_bajo"`.

**Una fila de knockdown simple no podía ser `is_clean=True` con el modelo funcionando bien**, y eso es
independiente de R11 y de la GPU. La cantidad científica del motor era el residual de epistasia
`r = Δ(AB) − [Δ(A) + Δ(B)]`, que no está definido para una jugada de un solo brazo.

Corregido en v3.0.0: `z = 0` se mantiene porque es **exacto** y no una degeneración, pero el SNR se
mide sobre la dispersión del propio delta. La columna nueva `snr_basis` (`residual_combo` |
`delta_simple`) viaja en el Parquet para que las dos clases no se agreguen juntas: comparar una
dispersión de residuales con una de deltas no es comparar lo mismo.

### 4h. R13 — El estimador de capacidad lo domina el gen más expresado (medido, 2026-12-12)

`biolab/homeostasis.py` calcula `mito_capacity` y `antiox_capacity` como la **media de la expresión
absoluta** de los miembros del panel dividida por la mediana del perfil. Una media de expresión
absoluta la domina aritméticamente el miembro más expresado, así que el conjunto deja de medir el
conjunto. Con tres genes elegidos a mano no se notaba; es decisivo en cuanto el conjunto crece.

Dos casos concretos:

- `MT-CO1` está entre los genes más expresados de cualquier célula, así que `mito_capacity` está
  fijada de hecho por ese gen y los otros dos del panel son decorativos.
- El conjunto GOMF de actividad antioxidante (GO:0016209) incluye `HBA1`, `HBA2`, `HBB` y `MB`, y K562
  es una eritroleucemia: la media leería diferenciación eritroide y la llamaríamos capacidad
  antioxidante `[hipotesis: la dominancia de las globinas no está medida en este repo]`.

**Afecta a toda fila ya generada** con las columnas `mito_capacity` y `antiox_capacity`, de cualquier
`DATASET_VERSION` anterior a la corrección: esas dos columnas no miden lo que dice su nombre.

El estimador correcto, implementado en `biolab.modules.module_capacity`, es la **mediana de los
cocientes** gen a gen, que ignora por construcción a una minoría de miembros extremos. No se aplica a
`homeostasis.py` todavía: por decisión del propietario del 2026-12-12 el foco es el núcleo científico
y las capacidades quedan **aparcadas, no abandonadas** (ver `TODO.md`).

### 4i. La degeneración no es artefacto de la cuantización (medido en la nube, 2026-12-12)

Corrida real en Colab Pro sobre NVIDIA L4 de 23 GB, CUDA 13.0, sin offload, MYC y TP53, 5 réplicas,
20 generaciones:

| Precisión | Velocidad | Pico VRAM | Réplicas con cola degenerada |
|---|---|---|---|
| bf16 nativo | 10.0 tok/s | 15.12 GiB | MYC 1/5 (cola 0.60), TP53 4/5 (0.30–0.54) |
| NF4 | 7.85 tok/s | 9.63 GiB | MYC 2/5 (0.54, 0.74), TP53 3/5 (0.32–0.40) |

Longitud hasta EOS (n = 17/20): mediana 1495 tokens, IQR 2222, mín 970, máx 5922. Truncadas en 8192:
3 de 20.

Tres consecuencias:

1. **bf16 también degenera**, así que la hipótesis de que la degeneración a `T = 0.7` fuera un
   artefacto de NF4 queda descartada. La comparación NF4 frente a bf16 deja de ser puerta de calidad y
   pasa a ser elección de precisión **por máquina**: bf16 donde quepan 15.12 GiB (es 28 % más rápida),
   NF4 en la RTX 5070 de 12 GB. La discrepancia entre precisiones sigue mereciendo una medida de
   validación, pero no es Go/No-Go.
2. **El tope de 8192 no es lo que corta.** El máximo legítimo observado son 5922 tokens, y las 3
   truncadas traen colas de 0.30 a 0.54, o sea que estaban degenerando y no terminando. Bajar el tope
   empezaría a cortar listas válidas y subirlo solo paga más cola. Lo que ahorra GPU es parar por
   **densidad** de repetidos en una ventana móvil durante la generación: la separación medida es de un
   orden de magnitud (colas limpias 0.00–0.02 frente a degeneradas 0.30–0.74), así que una lista
   legítima no lo dispara. A 10 tok/s, cada réplica que corre hasta 8192 son casi 14 minutos tirados.
3. **`usable_replicas` cuenta réplicas con EOS, y EOS no es criterio de calidad.** Ya estaba medido
   (una réplica cerró con EOS y traía 93 duplicados) y ahora se ve el otro lado: una réplica truncada
   puede llevar un prefijo limpio largo. Por eso TP53/bf16 contó 3 y MYC/NF4 contó 4, por debajo de
   `MIN_SAMPLES_CLEAN`. El recuento tiene que ser de **prefijos usables**, no de EOS.

### §4j — El criterio de cola y el recuento de réplicas, en un solo sitio (2026-12-12)

El criterio de cola degenerada vivía en `scripts/analyze_repeat_profile.py` y la generación contaba
réplicas con EOS. Eran dos cosas incompatibles: el informe decía qué parte de cada réplica sirve y el
recuento de `usable_replicas` decidía con otro criterio cuántas filas hay. Medido el 2026-12-12 en la
L4: contar EOS dejó MYC/nf4 en 4 y TP53/bf16 en 3, por debajo de `MIN_SAMPLES_CLEAN`, con prefijos que
sí servían; y una réplica cerró con EOS trayendo 93 genes repetidos de 1344.

Ahora el criterio vive en `biolab/degeneration.py` (`usable_prefix` es la puerta única) y lo usan el
analizador y `scripts/calibrate_precision.py`, que cuenta prefijos aprovechables con `count_usable` y
registra en `unusable_replicas` por qué cae cada réplica, distinguiendo el tope de tokens de la
degeneración. Mismo motivo que la regla de deduplicación: una regla, un sitio.

`THRESHOLD = 0.05` y `MIN_SEGMENT = 100` siguen siendo **provisionales y sin fuente**: salen del hueco
entre lo medido el 2026-12-11 (colas limpias 0.000-0.020, degeneradas 0.109-0.260) y se fijan con más
perturbaciones.

### §4k — Parada por densidad durante la generación (2026-12-12)

Medido el 2026-12-12 en una L4: con `T=0.7` la mitad de las réplicas degeneran, también en bf16 nativo,
y siguen generando hasta el tope de 8192 tokens. A 10 tok/s eso son ~14 minutos de GPU por réplica que
`biolab.degeneration` descarta después de todos modos.

`cellgemma.density_stopper` (activo por defecto, se apaga con `--no-stop-on-density`) corta exigiendo el
**mismo escalón** que el criterio posterior: ventana móvil de `MIN_SEGMENT` genes sucia **y** prefijo
anterior limpio. Al exigir el escalón, lo que se deja de generar es justo lo que se iba a descartar.
Cortar por densidad **sin** escalón sería repetir el error de la primera versión del criterio: una lista
legítima con deslices aislados (medido: 8 repetidos en 649 genes) puede juntar varios por azar en una
ventana. El umbral de la ventana es el doble del del sufijo, porque `MIN_SEGMENT` genes son una muestra
pequeña y su tasa es más ruidosa; las colas degeneradas medidas van de 0.109 a 0.74.

Límites conocidos, los dos sin medir todavía:

1. Una réplica **sucia de principio a fin** no tiene escalón, así que el cortador no la toca y sigue
   hasta el tope. No se puede arreglar sin cortar también listas legítimas, y la réplica se descarta
   igual por `degenerate_throughout`.
2. Si la degeneración fuese **gradual** (la tasa subiendo poco a poco en vez de un escalón), la ventana
   podría no ver nunca un prefijo limpio y el cortador no actuaría. Las réplicas medidas tienen escalón,
   pero son dos perturbaciones.

Cada réplica registra `stopped_by_density`, para no confundir en el análisis una réplica cortada por
densidad con una cortada por el tope de tokens: la primera perdió solo la cola que se iba a tirar.

### §4l — El techo de la puerta Go/No-Go (2026-12-12)

`Normalized Recovery` [paper Ec. M.13] es un cociente entre dos cosas medidas: el suelo es el control sin
perturbar (predecir cambio cero, se mapea a 0) y el techo es el **límite de réplica por mitades**
[paper M.3.1], la concordancia entre dos mitades al azar de las células perturbadas **observadas**
(no de nuestras generaciones). Sin el techo medido no hay puerta, solo un número crudo.

`biolab/split_half.py` lo mide, con la métrica pasada como función para que el techo se calcule con
exactamente la misma métrica que la predicción: una métrica distinta a cada lado daría un cociente sin
sentido. Tres decisiones declaradas, no escondidas:

1. **Varias particiones.** Una sola es una muestra de tamaño 1 del techo; se repiten `N_REPEATS = 25` y
   se reportan mediana e IQR.
2. **Número impar de células:** se descarta una **al azar**, no la última, porque el orden de las células
   en una matriz viene del fichero y no es aleatorio. Queda registrado en `n_dropped`.
3. **Pocas células:** por debajo de `MIN_CELLS = 8` el techo es `None` con el motivo escrito, nunca un
   número inventado. `MIN_CELLS` es **provisional y sin fuente**: el informe no fija mínimo, y con
   mitades pequeñas el techo baja por ruido de muestreo, lo que vuelve la puerta optimista.

Riesgo abierto: una partición al azar mezcla células de lotes o pocillos distintos si los hubiera, y
entonces el techo incluye variación técnica que el modelo no puede predecir. Al elegir el conjunto
retenido hay que mirar si la verdad trae esa información y, si la trae, partir por lote.

### §4m — Calibración NF4 vs bf16: cerrada, con tres cosas abiertas (2026-12-12)

Corrida en una NVIDIA L4 de 23 GB, MYC y TP53, 5 réplicas, 20 generaciones, `T = 0.7`,
`max_new_tokens = 8192`, dataset `k562`, sin offload. **El JSON del informe se perdió** porque Colab
recicló `/content` al terminar la sesión; la salida estándar completa, réplica por réplica, está en
`informes/calibracion_nf4_vs_bf16_L4_2026-12-12.md` de la carpeta compartida del proyecto.

Medianas por tipo de pareja:

| pareja | sign_agreement | jaccard_topk | rank_spearman | lfc_spearman |
|---|---|---|---|---|
| intra_bf16 | 0.9966 | 0.3819 | 0.8116 | 0.8858 |
| intra_nf4 | 0.9940 | 0.3860 | 0.8393 | 0.8901 |
| inter | 0.9954 | 0.4526 | 0.8510 | 0.9273 |

Wilcoxon con corrección FDR: ninguna diferencia significativa; la más baja es `jaccard_topk`
(p = 0.078, q = 0.3125).

**Veredicto: NF4 es aceptable**, por el criterio acordado de antemano, que era comparar la discrepancia
inter-precisión contra el ruido intra-precisión y no un umbral fijo. La discrepancia inter
(`lfc_spearman` 0.927) no supera el ruido intra (0.886 y 0.890): las dos precisiones no se separan más
entre sí que una precisión de sí misma. Velocidad medida: bf16 9.8 tok/s con 15.1 GiB de pico, NF4
7.7 tok/s con 9.6 GiB, o sea bf16 un 28 % más rápido donde la VRAM da. La elección de precisión es por
máquina, no de calidad.

Lo que **no** se puede concluir, y queda abierto:

1. **Wilcoxon no significativo no prueba equivalencia.** Con tan pocas parejas la prueba no tiene
   potencia, y ausencia de evidencia no es evidencia de ausencia. Afirmar equivalencia exige un margen
   definido de antemano (TOST) o un intervalo de confianza bootstrap de inter − intra.
2. **Las métricas se calcularon con las colas degeneradas dentro**, antes de §4j y §4k. Hay que
   recalcularlas sobre prefijos aprovechables antes de usarlas como línea base de nada.
3. **`inter > intra` en `jaccard_topk` y `lfc_spearman`** debería ser al revés o igual. [hipotesis] La
   explicación más simple es el reparto de réplicas degeneradas entre los conjuntos de parejas, más el
   distinto número de parejas de cada conjunto; se falsa recalculando sobre prefijos, o sea con (2).

Dato aprovechable de paso: `jaccard_topk` intra ≈ 0.38 mide el ruido de muestreo a `T = 0.7`. Dos
réplicas de la misma perturbación y la misma precisión comparten poco más de un tercio del top-K, y eso
es lo que justifica exigir `MIN_SAMPLES_CLEAN` réplicas en vez de fiarse de una.


### 4n. R14 — "truncada" confundia el tope de tokens con el corte por densidad (corregido)

**Medido** el 2026-12-12 en el piloto de 20 dianas retenidas (120 replicas, L4 bf16): el 70 % de las
replicas salian marcadas `truncada` con 1500-2900 tokens generados, muy por debajo del tope de 8192.

**Causa.** `truncated` se calculaba como `not stopped_at_eos`. El cortador de densidad
(`cellgemma.density_stopper`) es un `StoppingCriteria`: para la generacion sin emitir token de parada,
asi que su corte era indistinguible del tope de tokens.

**Por que importa.** Son dos cosas opuestas. El tope mutila una lista legitima y por eso
`calibrate_precision.compare` descarta esas replicas; el cortador corta justo la cola que el criterio
de `biolab/degeneration.py` iba a descartar, y su prefijo es valido. Con la etiqueta mezclada,
`compare` descartaba replicas buenas y `eos_token_length` se calculaba sobre listas que nunca vieron
un EOS.

**Corregido.** Cada replica trae `stop_reason` en `{eos, density, max_tokens, other}`; `truncated`
significa ahora solo `max_tokens`. `compare` descarta unicamente `max_tokens` y `eos_token_length`
usa `stopped_at_eos`.

**Riesgo abierto.** Los informes de calibracion anteriores al 2026-12-12 llevan el recuento viejo:
sus `truncated_replicas` mezclan los dos motivos y hay que releerlos con eso en mente.
### 4o. R15 — SNR fabricado para los genes que el modelo no nombra (corregido)

**Hallazgo** del hilo del transcrito el 2026-12-12, verificado en `main` 3817975.

`cellgemma.decode_lfc` deja en la linea base del dataset todo gen que la respuesta no nombra. Ese
valor es el MISMO en todas las replicas, asi que su desviacion es exactamente cero y su media no lo
es. `inference.replicate_snr` acotaba el cociente en 100 (`posinf=100.0`), de modo que un gen del que
no existe ninguna medida de dispersion recibia el SNR **maximo** del estimador.

**Por que es grave.** En el camino `delta_simple` (R12) el modelo nombra unos cientos de genes de
18.238, asi que la gran mayoria caia en ese caso y `snr_median` se iba al tope. Una fila con
procedencia real (`cellgemma`, M>=5, T=0.7) pasaba la puerta `snr_median < 2.0` sin que el numero
midiera nada. La procedencia, que es la regla cero, no protege de esto: la fila SI venia de muestreo
estocastico real.

**Segundo fallo del mismo camino.** En perturbacion simple `robust_z` es cero para todos los genes
(el residual lo es por construccion), y `adapter_v2` ordenaba el top-K por `abs(robust_z)`: devolvia
los primeros `top_k` genes en su orden de entrada, no los de mayor efecto.

**Corregido.** `replicate_snr` devuelve NaN donde la desviacion es exactamente cero, nunca 100; los
genes con SNR indefinido no forman fila, asi que no entran en el top-K ni en `snr_median`; y en
perturbacion simple el top-K se ordena por `abs(delta_combo)`. `DATASET_VERSION` sube a 3.1.0.

**Riesgo abierto.** Con menos de dos replicas `replicate_snr` sigue devolviendo ceros en vez de NaN.
No afecta a la puerta (esas filas se rechazan por `MIN_SAMPLES_CLEAN`), pero es el mismo tipo de valor
inventado y conviene unificarlo.

### 4p. R16 — se generaba fuera del territorio evaluado por el informe (corregido)

`max_new_tokens = 8192` le pedia al modelo entre 8 y 10 veces mas lista de la que el informe evalua:
"both autoregressive models are evaluated at 1,000 generated gene slots" [paper A.3.1, Tabla A.3]. La
secuencia objetivo de entrenamiento es corta por construccion: longitud variable segun el numero de
desplazamientos respondientes [paper Ec. M.8], con umbral de entrada Wilcoxon >= 3.7 en Nadig &
Replogle [paper Tabla M.4].

**Lo que eso explica.** En el piloto del 2026-12-12 la degeneracion empieza en el gen 926 (mediana de
20 dianas, IQR 312) y el prefijo util mediano es de 804 genes. La cola no aparece a los 100 ni a los
300 genes: aparece justo donde se acaba el territorio evaluado. El 70 % de replicas con cola no es
patologia del modelo, es que se le pedia generar fuera de contrato.

**Corregido.** `cellgemma.OFFICIAL_GENE_SLOTS = 1000` y `cellgemma.gene_count_stopper`, un tope en
GENES y no en tokens (un tope en tokens corta a mitad de gen y depende de como tokenice cada simbolo).
Se aplica en `CellGemmaSampler.sample_delta` y en los dos scripts de generacion. El cortador de
densidad se queda como red de seguridad para lo que degenere antes del tope, y `max_new_tokens` como
ultima red.

**Segundo arreglo del mismo PR.** `CellGemmaSampler.sample_delta` decodificaba el texto ENTERO,
cola degenerada incluida, mientras el lote decodifica solo el prefijo aprovechable. Dos puertas
distintas para el mismo contrato. Ahora usa `degeneration.prefix_text`, la misma, y una replica
degenerada de principio a fin lanza `InferenceUnavailable` en vez de colar su cola en el residual.

`DATASET_VERSION` sube a 3.2.0: las dos cosas cambian la distribucion de salida.

**Riesgo abierto.** 1.000 es el numero al que el informe EVALUA, no un parametro de inferencia que
declare: no hay en el informe ningun `max_new_tokens` ni criterio de parada [paper, ausencia]. Si una
replica legitima quisiera nombrar mas de 1.000 genes, este tope la corta; el motivo `gene_cap` queda
registrado por replica para poder medir con que frecuencia pasa.

### 4q. R17 — la verdad y la predicción estaban en escalas distintas, y el lote no está en la verdad (2026-12-12)

**Medido**, primera corrida del Normalized Recovery sobre el piloto de 20 dianas contra
`de/K562.parquet` de `arcinstitute/PIE_replogle_nadig_essential`:

- Solo **3 de las 20 dianas** del piloto están en ese archivo (COASY, PGAM1, SBDS), sobre 6.083 genes
  compartidos. Las 20 salen del conjunto de test de VCC 2025, que el informe evalúa en células madre
  embrionarias humanas con sus propios splits [paper M.2.1], no en K562. La casilla "Unseen Gene: K562"
  se mide sobre los cribados genome-scale de Nadig & Replogle [paper M.2.1, Tabla A.3], y el archivo que
  bajamos es solo la librería esencial.
- Pearson Δ mediana: modelo 0.043, **mean-shift −0.030**. El informe publica mean-shift 0.337 para esta
  casilla. Que el competidor más simple, que es solo el prior, saque ~0 es la prueba de que lo roto no es
  el modelo: es la comparación.

**Causa de lo segundo.** El informe define Δ como una **diferencia de expresiones log1p** sobre pseudobulk
normalizado, `δ = ȳ_real − x̄_ctrl` [paper Ec. M.3, M.2.2, M.3.3.2], y la verdad de Arc viene como
`log2_fold_change`, que es un **cociente**. No se diferencian en un factor constante: la diferencia de
log1p la dominan los genes muy expresados y el cociente los poco expresados. Correlacionar las dos no mide
fidelidad biológica.

**Mitigación implementada.** Camino bueno primero: el parquet de Arc trae `target_mean` y `ref_mean`, las
medias absolutas del grupo perturbado y del control, así que `recovery.delta_from_means` calcula el delta de
la verdad en la escala del informe y con SU control, que es la media de las células `non-targeting` de la
línea. La profundidad de la librería se infiere de la suma de `ref_mean` (`recovery.infer_mean_scale`:
CPM, profundidad del informe o fracción) y la etiqueta se registra en el informe de salida; una suma que no
se parece a ninguna de las tres no inventa conversión. Como respaldo, cuando la verdad no trae medias,
`recovery.truth_delta` convierte con el control que ya tenemos del contrato,
`δ = log1p(expm1(x_ctrl)·2^log2FC) − x_ctrl`, y `scripts/normalized_recovery.py` guarda las dos escalas
(`pearson_delta` convertida y `pearson_delta_log2fc_crudo`) para que el efecto de la conversión se vea.
El informe de salida trae un bloque `cobertura` y el script grita cuando hay menos de
`MIN_TARGETS_FOR_MEDIAN` dianas evaluables, en vez de publicar una mediana de tres.

**Abierto, y es decisión del propietario.** La conversión no arregla la cobertura. Hay que elegir la verdad:
una tabla de DE de K562 a escala genómica que cubra las dianas retenidas, o rederivar el conjunto retenido
desde la verdad que tengamos, con el riesgo de que el modelo haya entrenado con esas perturbaciones.
Límites declarados de la conversión: donde el control vale 0 el delta convertido es 0 por construcción, y
nuestro `x_ctrl` es UNA célula control del contrato, no la media de pseudobulks emparejados por OT.

### 4r. R18 — la verdad genome-wide de Replogle no es el archivo del benchmark (2026-12-12)

Decisión del propietario (tarjeta del 2026-12-12 20:52Z): la verdad del Go/No-Go sale de
`K562_gwps_raw_bulk_01.h5ad` (figshare 20029387, Replogle et al. 2022), que **sí** cubre las dianas
retenidas. **Medido** por el propietario: 20 de 20 dianas del piloto y 93 de las 96 retenidas, contra
3 de 20 de la tabla de DE de la librería esencial (RISK §4q).

Formato medido: 11.258 perturbaciones × 8.248 genes; diana en el índice de `obs`
(`<id>_<GEN>_<P1|P1P2>_<ENSG>`, varias filas por gen); controles
`<id>_non-targeting_non-targeting_non-targeting`, 514 con `core_control`; `X` sin negativos, máximo
350, sumas por fila entre 11.621 y 13.062, es decir media de UMI por célula y **no** profundidad fija.
`biolab/truth_bulk.py` normaliza cada fila a 12.142 y aplica `log1p` [paper M.2.2, Tabla M.4], toma
como control la media de las filas non-targeting ya en log1p [paper Ec. M.3] y promedia los deltas de
las filas de una misma diana, no sus expresiones. Con valores negativos aborta con `TruthBulkError`
en vez de inventar una conversión.

**Riesgos que esto abre, los dos declarados en el informe de salida:**

1. No es el archivo exacto que usó el benchmark, que evalúa los cribados de Nadig & Replogle filtrados
   por Score ≥ 3.7 [paper Tabla A.3]. La comparación con el 0.453 publicado es **aproximada**; lo que
   sí es comparable, y es el criterio real, es el margen contra el mean-shift calculado por nosotros
   sobre los mismos genes.
2. El archivo no trae `p_adj`, así que el conjunto de DEG significativos del informe (FDR < 0.05,
   Wilcoxon) **no se puede reproducir**. `de_spearman_lfc` queda en `None` y en su lugar se reporta
   `spearman_top100_magnitud`, con `TOP_K_MAGNITUD = 100` tomado del mayor K que publica el informe
   para las métricas restringidas a DEG [paper M.3.3.1]. Es otra métrica y no se compara con la
   publicada.

### 4s. R19 — el Go/No-Go se leía con la diferencia de las medianas, que invierte el signo (2026-12-12)

**Medido**, primer NR contra la verdad genome-wide (20 de 20 dianas, 7.389 genes compartidos,
control = media de 585 filas non-targeting):

- Mediana de Pearson Δ: modelo 0.0007, mean-shift 0.0045. Leído así, el modelo **pierde**.
- Margen pareado, diana por diana: mediana **+0.0145** (IQR 0.0475, de −0.052 a +0.070), gana en 12,
  pierde en 7, empata en 1, prueba de signos exacta **p = 0.359**. Leído así, el modelo gana, sin
  significación.

La diferencia de las medianas no es la mediana de las diferencias, y con 20 dianas de dificultad muy
distinta la discrepancia cambia el signo de la conclusión. El Go/No-Go compara el mismo par de
predicciones sobre la misma verdad, así que la cantidad con sentido es la pareada:
`recovery.paired_margin` y `recovery.sign_test_p` (exacta, sin scipy, y alineada con la tasa de
victorias que el propio informe usa para resumir sus comparaciones).

**Lo que este resultado dice y lo que no.** PGAM1 da mean-shift 0.303 y modelo 0.341, contra 0.337 y
0.453 publicados: en una diana con efecto transcripcional real, el arnés reproduce el orden de magnitud
del informe. Las otras 19 dan |Pearson Δ| por debajo de 0.18 para los dos competidores, lo que es
coherente con que el delta verdadero sea casi ruido. El benchmark filtra las perturbaciones por
Score ≥ 3.7 de Wilcoxon [paper Tabla A.3]; nosotros no filtramos. Por eso el informe de salida reporta
también el subconjunto `con_efecto_detectado`, con el p del test de energía de **la verdad**
(`truth_bulk.EFFECT_P_COL`, umbral `--effect-p`, por defecto 0.05) y nunca con nada derivado del
modelo, que sería seleccionar para ganar. Es un proxy del Score del informe, no la misma cantidad, y se
declara como tal.

### 4t. R20 — reproducibilidad y acierto son dos preguntas distintas (2026-12-13)

Pregunta del propietario, literal: si el modelo nos sirve para deducir nuestras propias variables.
Eso necesita dos cosas, y confundirlas es el error que este apartado previene.

1. **Reproducibilidad.** Dos réplicas de la misma diana a T=0.7 tienen que parecerse más entre sí que
   dos réplicas de dianas distintas. Si no, lo que el modelo emite es ruido de muestreo y cualquier
   variable que se lea encima mide la semilla. Lo mide `scripts/replicate_consistency.py` sobre los
   JSON ya generados, **sin GPU**, con las cuatro métricas de `biolab/agreement.py` (acuerdo de signo,
   Jaccard del top-100, Spearman del rango con signo y Spearman del LFC decodificado). El criterio es
   que la separación intra − inter sea **positiva en las cuatro**.
2. **Acierto.** Que lo reproducible sea además correcto: un modelo puede repetir el mismo error seis
   veces. Solo lo dice la verdad, en `scripts/normalized_recovery.py`. **Con el piloto actual esto
   tiene n = 1**: PGAM1 es la única diana con efecto transcripcional fuerte en la verdad (modelo 0.341,
   mean-shift 0.303, contra 0.453 y 0.337 publicados). Las otras 19 dan |Pearson Δ| < 0.18 para los dos
   competidores, así que no informan ni a favor ni en contra.

**Límite declarado de (1).** Es una cota OPTIMISTA del ruido: las réplicas del piloto comparten célula
control (`Source:` idéntico), así que su dispersión mide muestreo a T=0.7 y no variación de estado
celular. Si la señal no separa ahí, separa aún peor con células distintas.

**Lo que falta para cerrar (2)**, y es decisión del propietario: un lote de 8-10 dianas esenciales del
split oficial de K562 con efecto fuerte en la verdad, 1-2 h de L4, con criterio "modelo ≥ mean-shift en
la mayoría". Mientras eso no exista, en ningún documento se escribe "tubería validada" sin añadir que
el acierto se apoya en una sola diana.

### §4u — R21: el número de dianas del lote decide el poder, y 8-10 no bastan

**Medido** (prueba de signos bilateral exacta, α = 0.05, `math.comb`, 2026-12-13):

| dianas | victorias que exige | α real | poder si p=0.7 | p=0.8 | p=0.9 |
|---|---|---|---|---|---|
| 10 | 9 de 10 | 0.021 | 15 % | 38 % | 74 % |
| 15 | 12 de 15 | 0.035 | 30 % | 65 % | 94 % |
| 20 | 15 de 20 | 0.041 | 42 % | 80 % | 99 % |
| 25 | 18 de 25 | 0.043 | 51 % | 89 % | 100 % |
| 30 | 21 de 30 | 0.043 | 59 % | 94 % | 100 % |

donde *p* es la probabilidad real de que el modelo gane al mean-shift en una diana. La recomendación
anterior de §4t (8-10 dianas) queda **superada**: con 10 dianas hay que ganar 9 para alcanzar
significación, lo que deja el poder en 38 % incluso si el modelo gana 4 de cada 5 veces.

**Corrección a un criterio que se propuso y no se usa.** "Modelo ≥ mean-shift en ≥ 7 de 10" no es una
prueba: bajo la hipótesis de que los dos competidores valen exactamente lo mismo, pasa el **17,2 %** de
las veces. Uno de cada seis lotes daría un Go falso. Con 20 dianas, "≥ 14 de 20" baja el falso positivo
al 5,8 %. El criterio que se usa es el `margen` de `scripts/normalized_recovery.py`, con su `p` de
signos exacta, no un recuento con umbral elegido a ojo.

**Palanca de poder sin más GPU**: el Wilcoxon de rangos con signo aprovecha el tamaño del margen y no
solo quién gana. Sobre el piloto da p = 0.084 donde la prueba de signos da 0.359. No se adopta como
criterio primario sin declararlo antes de ver el lote nuevo.

### §4v — R22: las dianas del piloto se eligieron sin mirar si hay algo que recuperar

`scripts/select_pilot_targets.py` filtra por detección del gen diana en el control y estratifica por
expresión, lo que es correcto pero insuficiente: no mira si **silenciar** ese gen produce respuesta
transcripcional en K562. De ahí que 19 de 20 dianas del piloto den |Pearson Δ| < 0.18 para los dos
competidores. El benchmark del informe sí filtra, por Score ≥ 3.7 de Wilcoxon [paper Tabla A.3].

`scripts/select_effect_targets.py` añade ese paso con un criterio declarado antes de generar: dianas
del conjunto retenido, presentes en la verdad genome-wide, con `energy_test_p_value` por debajo de
`--effect-p` (proxy declarado del Score), ordenadas por norma L2 del delta verdadero. Si ninguna pasa,
**falla** con código 6 en vez de aflojar el umbral, porque subirlo al ver que no salen dianas es elegir
el criterio por el resultado.

**Sesgo que sí introduce, y por qué se acepta**: quedarse con los efectos grandes sube las dos
correlaciones, la del modelo y la del mean-shift, porque se miden sobre las mismas dianas. Lo que se
compara es el margen entre ellas, que no se infla. Es lo que hace el benchmark.

**Lo que no resuelve**: el lote nuevo va en su propio directorio. El cálculo del Normalized Recovery
lee todos los JSON de `--run-dir`, así que mezclarlo con el piloto volvería a meter en la mediana las
dianas sin efecto. `--stage-into` copia al directorio nuevo solo los JSON de las dianas elegidas que ya
existen.

### §4w — R23: el piloto y el lote nuevo no comparten contrato, así que no se mezclan

El piloto de 20 dianas se generó **antes** del PR 50, es decir sin el tope de 1.000 ranuras de gen
[paper Tabla A.3]. `generate_holdout_batch.py` compara el contrato completo (`model_id`, `dataset`,
`temperature`, `max_new_tokens`, `max_genes`, `cell_idx`, `stop_on_density`) y **salta** con aviso una
diana cuyo fichero sea de otro contrato: no la regenera ni la mezcla dentro de sí misma.

El fallo que eso deja abierto está **entre** dianas, no dentro de una: si el lote nuevo reutiliza las
dianas del piloto, el análisis compara dianas de dos contratos distintos, y el margen modelo vs
mean-shift es precisamente una comparación entre dianas. Es un confusor, no un detalle de forma.

**Decidido**: el lote de 25 se genera entero bajo el contrato vigente. `--stage-into` lleva ahora una
guardia (`contract_mismatch`) que se niega a copiar un fichero cuyo `max_genes` o `max_new_tokens`
guardados no sean los oficiales, y nombra cuáles rechazó. Copiar esos ficheros no los reparaba:
`generate_holdout_batch.py` los saltaba después y la diana se quedaba con datos viejos sin regenerar.
La guardia solo comprueba los dos campos que este script puede ver sin cargar el modelo; el contrato
completo lo compara el generador.

**Coste aceptado**: ninguna de las 20 dianas del piloto se reutiliza, así que el lote son 25 dianas
desde cero, unas 6 h de L4 en vez de 5. La alternativa (aplicar el tope de 1.000 genes en postproceso a
las viejas y declararlo) ahorra una hora a cambio de una ruta de análisis distinta para parte de las
dianas; no se toma.

### §4x — Prerregistro del lote de 25 (escrito ANTES de generar)

Escrito el 2026-12-13 ~02:05Z, con `main` en c7a1138 y **cero** réplicas del lote generadas. Si cualquiera
de estas líneas se cambia después de que existan resultados, el lote deja de ser una prueba y pasa a
ser una ilustración, así que el cambio se escribe aquí abajo con su fecha y su motivo, nunca
reescribiendo esta sección.

**Hipótesis.** Sobre dianas retenidas de K562 con efecto transcripcional detectable en la verdad,
CellGemma recupera el delta mejor que el competidor mean-shift (Δ̄cell), como publica el informe para la
casilla "Unseen Gene: K562" (Pearson Δ .453 vs .337, [paper Tabla A.9]).

**Unidad de análisis.** La diana. Para cada una se calcula Pearson Δ del modelo y del mean-shift contra
la misma verdad y sobre los mismos genes, y el margen es la diferencia **pareada** modelo − mean-shift.

**Métrica primaria.** Pearson Δ sobre todos los genes compartidos [paper M.3.3.2, que dice "across all
𝐺 measured genes"], no sobre un top-N.

**Prueba primaria: Wilcoxon de rangos con signo, bilateral, α = 0.05**, sobre los márgenes pareados.
Se elige antes de ver el lote y por una razón declarada: aprovecha el tamaño del margen y no solo quién
gana, lo que con n ≈ 25 vale del orden de 3 a 5 dianas de poder equivalente frente a la prueba de
signos. La prueba de signos exacta se reporta **siempre** al lado, como respaldo no paramétrico que no
asume simetría de la distribución de márgenes. Si las dos discrepan, manda Wilcoxon y la discrepancia
se reporta, que es justo lo que pasó en el piloto (p = 0.084 frente a 0.359).

**Poder.** Con 25 dianas, la prueba de signos exige 18 victorias (α real 0.043) y da 51 / 89 / 100 % de
poder si el modelo gana el 70 / 80 / 90 % de las veces (RISK §4u). Wilcoxon queda por encima.

**Secundarias, descriptivas, sin decidir nada**: `spearman_top100_magnitud`, la mediana por competidor,
el recuento victorias-derrotas-empates y el subconjunto `con_efecto_detectado`.

**Lo que NO se hará**: elegir la prueba después de ver los números; filtrar dianas por nada derivado
del modelo; quitar una diana del cálculo por quedar lejos de las demás; ni repetir el lote con otra
semilla y quedarse con el mejor. Si el margen sale a favor del mean-shift, eso es el resultado.

**Límites declarados de este lote**, ya medidos y no corregibles aquí: `cell_idx` fijo en las réplicas
(RISK §4w y TODO), techo y suelo del Normalized Recovery prestados de las tablas publicadas, y
`energy_test_p_value` como proxy del filtro Score ≥ 3.7 del benchmark.

### §4y — RESULTADO del lote de 25: reproducibilidad sí, acierto No-Go en NUESTRA configuración

Medido el 2026-12-13 sobre `holdout_k562_efecto25` (25 dianas, 150 réplicas, L4 bf16, `--batch 2`,
`--offload ""`), con el criterio prerregistrado en §4x y sin desviarse de él.

**Alcance del titular, y es importante que esté en la primera línea.** Lo que se mide aquí es *nuestra
configuración* de CellGemma, no CellGemma. Son los mismos pesos que el informe, pero el prompt que les
mandamos difiere de forma documentada (ver el apartado de diferencias al final de esta sección), y de
los números publicados sólo hemos reproducido el del **mean-shift** (0,337 publicado, 0,30-0,35
medido), que es un vector constante y no requiere generar un solo token. El 0,453 del modelo no lo
hemos visto: nuestra mejor diana da 0,341. Así que esta sección sostiene "nuestra configuración no bate
al prior", y NO sostiene "el modelo no bate al prior". Escribir la segunda frase sería un error
atribuible, no una simplificación.

**Generación.** 25 de 25 dianas completas, **150 de 150 réplicas aprovechables**. Paradas: 42 EOS,
53 por el tope de 1.000 genes, 55 por densidad. Prefijo mediano 750 genes (425-1000).

**R15 cerrado: el cortador de densidad no amputa.** Razón entre el prefijo cortado por densidad y el
cerrado por EOS: mediana 1,20 (IQR 0,46), y solo 3 de 16 dianas comparables por debajo de 1. El
cortador corta donde la lista ya se había acabado.

**Reproducibilidad: pasa.** Separación intra − inter positiva en las cuatro métricas, con 375 parejas
internas y 400 entre dianas: acuerdo de signo +0,064, Jaccard top-100 **+0,283**, Spearman de rango
**+0,217**, Spearman del LFC +0,009. El modelo responde a la diana, no a la semilla.

**Acierto: No-Go.** Margen pareado mediana **+0,0156** (IQR 0,061; min −0,064; max +0,120), 15
victorias y 10 derrotas, **Wilcoxon bilateral p = 0,578**, prueba de signos p = 0,424. Con 25 dianas el
poder era del 89 % frente a una ventaja de 8 de cada 10 (§4u), así que esto no es falta de muestra para
un efecto grande: es que el efecto grande no está. El informe publica un margen de 0,116 (0,453 contra
0,337); el nuestro es siete veces menor.

**Lo que el lote sí valida.** En las dianas de efecto fuerte el **mean-shift** da 0,30-0,35, que es el
0,337 publicado. El mean-shift es determinista: no se genera ni se muestrea. Que reproduzca la cifra
publicada acredita la escala, el control, la alineación de genes y la métrica. MED19 0,674, RNF40
0,355, CTNNB1 0,328, PGAM1 0,303, CYCS 0,302, MLLT1 0,302, HMGCS1 0,300.

**Hallazgo principal, y es contrario a lo esperado.** Spearman entre el margen y la fuerza del efecto
verdadero: **−0,484, p = 0,014**. Cuanto más fuerte la perturbación real, peor le va al modelo frente a
la línea base; en las 7 dianas con mean-shift ≥ 0,25 pierde 5 de 7 (mediana −0,028). La explicación
más simple es estructural: el modelo nombra unos 750 genes de los 7.389 medidos y al resto les asigna
el prior, de modo que su vector **es** el mean-shift modificado en torno al 10 % de las posiciones.
Donde el prior ya acierta la dirección global, lo que el modelo añade pesa poco y puede restar.

**Secundaria, descriptiva, que NO decide nada** (§4x prohíbe cambiar de métrica después de ver los
números): en `spearman_top100_magnitud` el modelo gana 18 de 25 con Wilcoxon p = 0,012 y margen mediano
+0,033. Señala dónde está la señal del modelo: en los genes que nombra, no en el vector completo. Es
coherente con que la separación del Jaccard sea +0,283 y la del Spearman del LFC +0,009.

**Consecuencia de diseño.** Las variables propias no pueden leerse sobre el vector completo de 18.238
genes, donde el modelo es casi indistinguible de una constante. Tienen que leerse sobre los genes
nombrados o sobre el residual delta − prior.

**Diferencias conocidas con el informe que podrían explicar el margen siete veces menor, ninguna
medida todavía**: (1) nuestro prompt no incluye las descripciones funcionales de gen ni de línea
celular [paper M.1.1, Tabla M.3]; (2) la etiqueta del prior sigue siendo `Mean Global prediction:` en
vez de `Mean Cell Line prediction:`, y el one-hot de tarea va con ella; (3) `cell_idx` fijo entre
réplicas; (4) el tope de 1.000 genes mordió en 53 de 150 réplicas.

Sobre ese cuarto punto, una precisión que corrige una lectura anterior: el tope **no es una constante
nuestra**. El informe evalúa a 1.000 ranuras de gen, literal en Tabla A.3 ("Both autoregressive models
are evaluated at 1,000 generated gene slots") [paper Tabla A.3], y `cg.OFFICIAL_GENE_SLOTS` lo cita. Lo
que queda abierto no es el valor del tope sino si las 53 réplicas que lo tocaron tenían lista pendiente;
el ratio densidad/eos de 1,20 medido arriba dice que en general no.

### §4z — Prerregistro de la SEGUNDA pregunta: ¿acierta el modelo en los genes que nombra?

Escrito el 2026-12-13, **antes de calcular nada** sobre esta pregunta. Es una pregunta nueva, no una
reinterpretación de §4y: aquella preguntaba si el vector completo correlaciona mejor que el prior, y la
respuesta medida fue que no (Wilcoxon p = 0,578). Esta pregunta otra cosa, y la razón de preguntarla
está medida, no supuesta: el modelo nombra unos 750 genes de los 7.389 medidos y al resto les asigna el
prior, así que la métrica de §4y es insensible por construcción a lo único que el modelo aporta.

**Por qué importa.** Las variables propias del propietario se leerán sobre lo que el modelo aporta. Si
los genes que nombra no son los que de verdad responden, no hay nada sobre lo que construir, y da igual
lo reproducible que sea. Si lo son, hay señal aunque el vector completo no gane.

**Hipótesis.** Los genes que CellGemma nombra para una diana están enriquecidos en los genes que de
verdad responden a esa diana, y ese enriquecimiento es mayor que el de un conjunto del mismo tamaño
elegido por el prior, que es el mismo para todas las dianas.

**Datos.** Los 150 ficheros ya generados de `holdout_k562_efecto25` y la verdad genome-wide de Replogle
2022. **Cero horas de GPU**: no se genera nada nuevo. Cualquier resultado que exija regenerar deja de
pertenecer a este prerregistro.

**Definiciones, fijadas aquí.**
- *Genes nombrados*: la unión de los genes del prefijo aprovechable de las 6 réplicas de la diana,
  intersecada con los genes medidos de la verdad. Se usa la unión y no un umbral de "nombrado en k de
  6" porque cualquier k sería una constante inventada (§1 de CLAUDE.md).
- *Fondo*: los genes medidos de la verdad, los mismos para los dos competidores.
- *Conjunto verdadero de respuesta*: los **top-200 por |δ| verdadero**. El informe define Overlap@𝑁 con
  𝑁 ∈ {50, 100, 200, 500} contra los DEG significativos (FDR < 0,05) [paper M.3.3.1]; el archivo de
  Replogle 2022 no trae p ajustado, así que **se sustituye el criterio de significación por el de
  magnitud y se declara la sustitución**. 𝑁 = 200 es el valor primario, por estar dentro del conjunto
  del informe y ser bastante grande para que el hipergeométrico sea estable con una sola fila de verdad
  por diana.

**Métrica primaria.** Enriquecimiento del conjunto nombrado en los top-200 verdaderos, como razón entre
el solapamiento observado y el esperado por el hipergeométrico, calculada por diana.

**Prueba primaria: Wilcoxon de rangos con signo, bilateral, α = 0,05**, sobre el log2 del
enriquecimiento de las 25 dianas contra 0. Misma prueba que §4x, por la misma razón.

**La pregunta se da por contestada que SÍ solo si se cumplen las dos cosas**, y se declara en este
orden:
1. La mediana del enriquecimiento es mayor que 1 con p < 0,05. Por sí sola no bastaría: nombrar genes
   muy expresados ya produce solapamiento.
2. El modelo supera al competidor del prior en la comparación pareada por diana, también con p < 0,05.
   El competidor es el conjunto de los 200 genes de mayor |δ| del prior, que es **el mismo para todas
   las dianas**: ésa es justamente la propiedad que el modelo tiene que batir, porque su selección sí
   es específica de la diana.

**Secundarias, descriptivas, que no deciden**: Overlap@𝑁 de Jaccard para 𝑁 ∈ {50, 100, 200, 500} frente
al mismo competidor; y la fracción de acierto de signo sobre los nombrados que caen en los top-200.

**Lo que NO se hará**: mover 𝑁 después de ver los números; cambiar la definición de "nombrado"; quitar
dianas; usar nada derivado del modelo para elegir el conjunto verdadero; ni presentar las secundarias
como resultado si la primaria no pasa.

**Límites que ya se conocen y se declaran**: la verdad tiene una sola fila por diana, así que su
top-200 lleva ruido de muestreo; las 6 réplicas comparten célula control; y las dianas vienen filtradas
por efecto (§4v), lo que sube el enriquecimiento de los dos competidores por igual.

#### §4z.1 — Enmienda del 2026-12-13, antes de calcular nada

Al implementar §4z salió una ambigüedad en la condición 2: fija el competidor (los 200 genes de mayor
|δ| del prior) pero no dice con qué conjunto del modelo se compara. Leída al pie de la letra, podía
enfrentar la **unión de los nombrados** (del orden de 2.000 genes en 6 réplicas) contra **200 del
prior**, y un conjunto diez veces más grande solapa más por tamaño, no por acierto: el Jaccard
castigaría al modelo y la razón de enriquecimiento lo premiaría, y la condición no mediría nada.

Se fija, con la misma autoridad que §4z y antes de tener cualquier número: **la condición 2 es
equiparada en tamaño**. El lado del modelo son sus **top-200 por |δ| *predicho*** (tras el decoder),
frente a los **top-200 del prior**, los dos contra los top-200 verdaderos, y el estadístico pareado es
la **diferencia de Jaccard**. Eso es literalmente Overlap@𝑁 del informe [paper M.3.3.1], que es una
comparación entre conjuntos del mismo tamaño 𝑁, así que la enmienda acerca la condición al informe en
vez de alejarla.

La condición 1 **no cambia**: sigue siendo la razón de enriquecimiento del conjunto nombrado completo,
porque allí el hipergeométrico ya corrige el tamaño del conjunto (el esperado es proporcional a él) y
la pregunta es si el modelo mira donde hay que mirar, sin obligarle a un presupuesto de 200 genes.

Nada más de §4z se toca. Lo implementan `biolab/named_genes.py` y `scripts/named_gene_enrichment.py`.

#### §4z.2 — Robustez del resultado de §4z, medida el 2026-12-13 después de tenerlo

Esto se mide y se escribe **después** de los números, y por eso no cambia nada del prerregistro: no
toca la prueba, el umbral ni el conjunto. Es lo que un revisor preguntaría primero, así que va escrito
antes de que lo pregunte.

**La condición 2 se sostiene sobre un puñado de dianas.** Con las 25, Wilcoxon bilateral p = 0,0199.
Quitando una sola diana de entre {TAF11, MED19, INO80B, PGAM1, ZBTB39}, p = 0,0345. Quitando **dos** de
ellas (TAF11 y MED19), **p = 0,0593: deja de ser significativa**.

Las cinco dan exactamente el mismo p al quitarlas, y el mecanismo es explicable, no una casualidad: sus
márgenes positivos son todos mayores que el mayor margen negativo (−0,0176), así que al retirar
cualquiera de ellas los ocho márgenes negativos bajan un puesto de rango cada uno y la suma de rangos
negativos cae en exactamente 8. El estadístico depende de pocas posiciones de rango, que es otra forma
de decir que la condición 2 no está sobredeterminada por los datos.

**La condición 1, en cambio, es insensible a esto**: las 25 dianas tienen enriquecimiento positivo con
p hipergeométrico individual por debajo de 2e-3, así que ninguna exclusión razonable la mueve.

**Multiplicidad.** La familia real de pruebas del 2026-12-13 son cinco: margen de Pearson Δ (§4y,
p = 0,578), enriquecimiento de los nombrados (§4z C1, p = 6e-8), Overlap@200 contra el prior (§4z C2,
p = 0,0199), `spearman_top100_magnitud` (§4y, p = 0,0115) y la correlación margen contra fuerza del
efecto (§4y, p = 0,0143). Con Benjamini-Hochberg sobre esas cinco sobreviven cuatro, incluida la
condición 2 con q = 0,025. La multiplicidad **no** tumba el resultado, y conviene decirlo con los q
delante en vez de dejar la duda abierta.

## 5. Limitaciones declaradas de todo lo medido hasta el 2026-12-13

Enumeradas para que ninguna sea un hallazgo de un revisor. Cada una dice qué invalidaría y qué haría
falta para cerrarla. Lo que no se puede cerrar con los datos disponibles se dice, no se maquilla.

1. **Sólo se ha reproducido la línea base publicada, no el modelo.** Medido: mean-shift 0,30-0,35
   frente al 0,337 publicado; modelo 0,341 como máximo frente al 0,453 publicado. Eso valida la escala,
   el control y la alineación de genes, es decir el arnés, y no valida el régimen del modelo.
   Cierra con: el prompt completo (punto 2) y, si entonces el margen sube hacia el 0,116 publicado, el
   arnés queda validado de punta a punta.
2. **El prompt difiere del de entrenamiento.** Faltan las descripciones funcionales de gen y de línea
   celular [paper M.1.1, Tabla M.3]. Cierra con: añadirlas, declarando la fuente de cada texto, y
   regenerar (~6 h de L4 para 25 dianas, medido).
3. **El régimen del prior está mal etiquetado y no se puede arreglar honestamente hoy.** Mandamos
   `Mean Global prediction:` donde la Tabla M.3 pone `Mean Cell Line prediction:`, y el one-hot de tarea
   va con la etiqueta. El informe describe las 8 dimensiones pero **no publica el orden de las
   posiciones** (M.1.3: "an 8-dimensional one-hot encoding of the conditioning task type ... such as
   perturbation mean, cell-line mean, or global mean"), así que el índice de Mean Cell Line no se
   deduce. Cierra con: el orden documentado en la guía oficial. **Prohibido** probar las 8 posiciones y
   quedarse con la que mejor salga: eso es elegir el resultado.
4. **La verdad es una sola fila por diana, sin p ajustado.** El conjunto verdadero de respuesta son los
   top-N por magnitud y no los DEG significativos a FDR < 0,05 del informe [paper M.3.3.1]; la
   sustitución está declarada en §4z. Riesgo concreto: en un pseudobulk de una sola observación los
   genes de mayor |δ| tienden a ser los de baja expresión y alta varianza, así que parte del conjunto
   verdadero puede ser cola de ruido. Cierra con: `de/K562.parquet` de la librería esencial de Arc, que
   **sí** trae `p_adj`, `target_ncells` y `ref_ncells`, para las dianas que cubra.
5. **Las dianas se eligieron con la misma verdad que las juzga.** `select_effect_targets.py` toma las
   que pasan `energy_test_p < 0,05` y de ésas las de mayor norma: son las 25 más favorables de 93
   (§4v). El resultado no se generaliza a las 93 ni al conjunto retenido completo. Cierra con: el split
   oficial `replogle_wdataset/unseen_pert/k562/test.json` de `arcinstitute/PIE_splits`, que es el
   conjunto retenido que el informe usa en la casilla "Unseen Gene: K562", en vez de las dianas del test
   de VCC 2025 (que el informe evalúa en hESC [paper M.2.1]).
6. **La reproducibilidad medida es ruido de muestreo, no variación de estado celular.** Las 6 réplicas
   comparten `cell_idx`, así que la separación intra − inter de §4y está medida con la célula control
   congelada. Cierra con: variar `cell_idx` entre réplicas en el lote siguiente, lo que cambia el
   contrato del fichero y por tanto obliga a regenerar.
7. **El techo del Normalized Recovery es prestado.** Se usa el 0,902 split-half publicado porque el
   nuestro exige las células individuales, en un bucket de pago por petición. Declarado como prestado en
   todos los informes. No cierra sin ese acceso.
8. **La ventaja del modelo no está en la punta del ranking.** Overlap@50 margen mediana 0,0000, 10
   victorias de 25; aparece a N = 200 y N = 500. Esto no es una limitación del método sino un hallazgo,
   y condiciona dónde se pueden leer variables propias: sobre el conjunto amplio de nombrados, no sobre
   un top-50.
9. **Paneles del motor sin lectura posible en K562.** Medido sobre los 25 ficheros del lote: de los
   genes nombrados (mediana 1.913 por diana), `ANTIOX_GENES` aparece en 5 de 25 dianas con mediana 0
   (GSTM1 0/25, SOD2 0/25) y `CYTOKINE_GENES` en 7 de 25 con mediana 0 (TNF 0/25, NFKB1 1/25), mientras
   los tres mitocondriales salen en 22 de 25 cada uno y HALLMARK ROS resuelve 11 genes de mediana.
   Cualquier variable leída sobre los dos primeros paneles es ruido por construcción, porque a los genes
   no nombrados se les asigna el prior y el prior es idéntico entre dianas. Confirma R11 con el lote
   bueno. `NR3C1` sale en 1 de 25: el eje de cortisol no tiene lectura transcripcional aquí.

#### §5.1 — Regla del propietario: las cuantizaciones nunca se mezclan (2026-12-13)

Literal del propietario: *"los resultados de las diferentes cuantizaciones deben de estar separadas, la
información en este proyecto nunca debe mezclarse, siempre debe ser independiente para poder tener
control sobre cada cosa"*.

`generate_holdout_batch.py` ya se protegía al **generar**: un fichero de otra precisión, o de otro
contrato, se salta con su motivo. Lo que no estaba protegido era el **análisis**:
`normalized_recovery.py`, `replicate_consistency.py` y `named_gene_enrichment.py` leen todos los JSON
de su `--run-dir` y no miraban ni `precision` ni `contract`, así que una carpeta con NF4 y bf16 entraba
en la misma mediana sin avisar. Una mediana contaminada no se distingue a ojo de una buena, y el error
sólo aparecería al intentar reproducir el número semanas después.

La regla vive en un solo sitio, `biolab/run_dir.assert_homogeneous`, y los tres scripts la llaman antes
de leer nada. Abortan con código 7 y un mensaje que dice cuántos ficheros hay de cada precisión. Cuando
pasa, los scripts imprimen con qué precisión y cuántos ficheros calcularon, para que el informe lo
declare en vez de dejarlo implícito.

Consecuencia operativa: cada cuantización en su propio directorio, y el nombre del directorio lo dice.
NF4 y bf16 del mismo lote son dos experimentos, no más muestra del mismo.

## 6. Prerregistro del barrido de truncado y de la convención de rango (2026-12-13)

Escrito **antes de calcular nada** sobre esta pregunta. Responde al eje 2 del plan de alcance: ¿la
magnitud está descartada, o la rompimos nosotros? El propietario decidió que no se declare nula sin
prueba, y esto es la prueba.

### 6.1. Las dos cosas que se tocan, y por qué no son la misma

**Primera, una corrección del contrato, no una búsqueda.** El informe define el rasgo de rango del
decoder como **`𝑟𝑔 ∈ {1, 2, . . . }`** `[paper M.1.3, literal]`, sobre "the residual response sequence
s_res". Nuestro `cellgemma.decoder_features` lo calcula con `enumerate`, es decir **empezando en 0**, y
además **reinicia la numeración** para la lista de bajados, de modo que el primer gen bajado recibe el
mismo rango que el primer gen subido. Las dos cosas se apartan de lo que dice el informe.

Esto importa porque el rango entra en un `BatchNorm1d` cuyos pesos vienen entrenados: un desplazamiento
de uno en una entrada normalizada mueve **todos** los deltas a la vez, no unos pocos. Es decir, afecta a
la magnitud y no a la selección, que es exactamente la asimetría que medimos en §4y y §4z.

Se corrige **porque el informe lo dice**, no porque mejore ninguna métrica, y su efecto se reporta sea
cual sea. Si empeora el resultado, se reporta que empeora y se deja corregido igualmente: un contrato no
se elige por su resultado. El informe no aclara si la numeración es global sobre la secuencia o por
lista, así que se miden las dos lecturas y se declara cuál se adopta y con qué argumento.

**Segunda, el truncado, que sí es una búsqueda declarada.** Hipótesis: los recuentos `N_up` y `N_down`
son rasgos entrenados del decoder `[paper M.1.3]` y las secuencias de entrenamiento de Nadig & Replogle
solo admiten DEGs con Wilcoxon Score ≥ 3,7 `[paper Tabla M.4]`, o sea listas cortas. Nuestras listas
tienen mediana 750 genes y solo 42 de 150 réplicas cerraron solas `[repo]`. Si `N_up` y `N_down` caen
fuera del rango de entrenamiento, el `BatchNorm1d` desplaza todos los deltas. Probar varios topes es
buscar, y buscar sin declararlo es elegir el resultado.

### 6.2. Cómo se separa buscar de confirmar

Las 25 dianas se parten en dos mitades **por una regla fijada aquí y antes de ver nada**:
`sha256(nombre_de_la_diana)` y el bit de paridad. La mitad par es la de **exploración** y la impar la de
**confirmación**. No se usa el orden alfabético, que podría correlacionar con algo, ni el orden de
selección, que correlaciona con la fuerza del efecto.

- **En la mitad de exploración** se calcula el margen pareado para cada combinación de tope
  𝐾 ∈ {50, 100, 200, 400, todos} y de las tres convenciones de rango (la actual, 1-based por lista,
  1-based global). Son 15 combinaciones y **ninguna lleva prueba estadística**: es una búsqueda, y sus
  números se reportan como descriptivos.
- Se elige **una sola combinación**, la de mayor mediana del margen en esa mitad.
- **En la mitad de confirmación** se calcula el margen únicamente con esa combinación y se aplica
  **Wilcoxon de rangos con signo bilateral, α = 0,05**, con la prueba de signos exacta al lado. **Ésa es
  la única prueba inferencial de todo el ejercicio.**

Con unas 12 o 13 dianas por mitad el poder es bajo y hay que decirlo: esto no puede *demostrar* que el
truncado arregla la magnitud. Lo que puede hacer es descartar la hipótesis si el margen no se mueve, o
justificar que merece la pena regenerar y medir en condiciones.

### 6.3. Métrica y datos

Métrica primaria la misma que §4x, para que los números sean comparables: **Pearson Δ sobre todos los
genes compartidos** `[paper M.3.3.2]`, y la unidad es el margen pareado modelo menos mean-shift por
diana. Datos: los 150 ficheros ya generados de `holdout_k562_efecto25`. **Cero GPU y cero generación
nueva**: solo se vuelve a decodificar texto ya guardado.

### 6.4. Lo que NO se hará

Mover los valores de 𝐾 después de ver los números. Cambiar la regla de partición. Aplicar la prueba a
la mitad de exploración. Probar las 15 combinaciones en la mitad de confirmación. Elegir la convención
de rango por su resultado en vez de por lo que dice el informe. Y, si el barrido no mueve el margen, no
se buscará una tercera explicación hasta haber escrito que éstas dos quedaron descartadas.

### 6.5. Qué se concluye con cada desenlace

- **El margen sube y la confirmación da p < 0,05**: la magnitud no estaba descartada, estaba rota por
  nuestro lado. Se corrige, se sube `DATASET_VERSION` y se rehace §4y con el contrato corregido.
- **El margen sube en exploración pero la confirmación no replica**: queda como indicio, no como
  resultado, y la decisión pasa a ser si vale la pena regenerar con listas cortas para medirlo con
  potencia.
- **El margen no se mueve**: las explicaciones A y B del eje 2 quedan descartadas y la magnitud se
  declara no utilizable **con fundamento**, que era justo lo que el propietario pedía antes de aceptarlo.

### 6.6. RESULTADO del barrido, medido el 2026-12-13 (CPU, cero GPU)

Corrido sobre `holdout_k562_efecto25`: precisión `bf16`, 150 ficheros, guardia de homogeneidad pasada.
JSON en Drive, `informes_efecto25/truncation_sweep.json`.

**El arnés se autoverifica.** `None|cero_por_lista` sobre las 25 dianas da mediana del margen
**+0,015557** y 15 ganadas, que es exactamente el §4y (+0,0156, 15-10). El re-decodificador reproduce el
cálculo original, así que lo que sigue no es un artefacto del código nuevo.

**La hipótesis del truncado corto queda falsada en su forma fuerte.** Truncar empeora de forma
monótona. Mediana del margen sobre las 25, convención actual, por tope: 50 → **−0,0075** (gana 2/25),
100 → −0,0032 (2/25), 200 → +0,0016 (18/25), 400 → +0,0121 (20/25), sin tope → +0,0156 (15/25). Mandar
listas cortas al decoder no acerca `N_up`/`N_down` a su distribución de entrenamiento de un modo que
mejore la magnitud: la empeora.

**La convención de rango queda resuelta por medición, y el código NO se toca.** `cero_por_lista` y
`uno_por_lista` difieren en el cuarto decimal: el `BatchNorm1d` absorbe el desplazamiento de uno, así
que la desviación frente a `𝑟𝑔 ∈ {1, 2, . . . }` `[paper M.1.3]` es inocua en la práctica. En cambio
`uno_global` es destructiva y empeora con la longitud de la lista: sin tope la mediana cae a **−0,163**,
con MED19 en −0,98 y TAF11 en −0,28. Lectura: **el decoder espera los rangos numerados por lista**, no
corridos entre subidos y bajados. El informe no publica ese detalle, y "corregir" el contrato al rango
global habría destruido el resultado. `biolab/cellgemma.py` se queda como está, ahora con una medición
detrás en vez de con una suposición.

**Discrepancia de criterio, declarada porque nos perjudica.** El §6.2 elige la combinación por mayor
mediana, y eso señala "sin tope", cuya confirmación da 6-6, Wilcoxon exacta **p = 0,677**: nada. Pero
por **tasa de acierto** el ganador habría sido el **tope 400**, que gana 10 de 13 en exploración y 10 de
12 en la mitad de confirmación (signos p = 0,039, mediana +0,0109). Es el único número del día que se
sostiene en las dos mitades. Cambiar de criterio después de ver los números es exactamente lo que
prohíbe el §6.4, así que **esto no es un resultado, es una hipótesis**. Agravante que también se
declara: al imprimir los márgenes por diana, la mitad de confirmación dejó de ser ciega para el tope
400, de modo que ya no se puede volver a usar para probarlo. El único camino limpio es un conjunto
nuevo, y eso es lo que prerregistra la sección 7.

## 7. Prerregistro de la confirmación del tope 400 en 36 dianas nuevas (2026-12-13)

Escrito **antes de generar nada**. Nace de una debilidad conocida: la combinación que se va a probar
salió de un criterio distinto al que fijaba el §6.2, después de ver los números. Eso está en el papel
porque es el primer ataque que recibirá, y la única defensa honesta es que la confirmación se haga
sobre dianas que nadie ha mirado.

### 7.1. La hipótesis, en una frase

Decodificar solo los primeros 400 genes nombrados, en vez de la lista completa de ~750-1.000, mejora el
margen pareado de Pearson Δ del modelo frente al mean-shift en dianas con efecto verdadero detectable.

### 7.2. El conjunto, el contrato y la prueba

**Conjunto.** Las 36 dianas que completan las 61 con efecto: `select_effect_targets.py` con el mismo
criterio de siempre (retenidas ∩ verdad ∩ `energy_test_p < 0,05`, orden por norma del delta verdadero) y
`--already-dir` apuntando al lote de 25, de modo que ninguna se repite. No se ha mirado ninguna de las
36 y no se mirarán los márgenes individuales antes de la prueba.

**Contrato.** Idéntico al de las 25, campo por campo: `model_id` de los ajustes, `dataset=k562`,
temperatura oficial, `max_new_tokens` oficial, `max_genes` = 1.000 `[paper Tabla A.3]`, `cell_idx=0`,
`stop_on_density` activo, precisión `bf16`, 6 réplicas por diana, `--batch 2`, `--offload ""`. En
directorio propio, `holdout_k562_efecto36`, nunca mezclado con el de 25 (§5.1). La igualdad **se
comprueba con un programa, no a ojo**: `scripts/contract_diff.py` compara los dos directorios y falla
ruidosamente si difieren en un solo campo. Si falla, el lote nuevo **no entra** en ninguna prueba.

**Prueba.** Una sola: prueba de signos **bilateral** α = 0,05 sobre el margen pareado de las 36 dianas,
con la combinación `tope 400, cero_por_lista` frente al mean-shift. Se exigen 25 aciertos de 36. El
poder, calculado antes: 99 % si la tasa real es el 83 % observado, 96 % al 80 %, 83 % al 75 %, 61 % al
70 % y 36 % al 65 %. Se reporta además la Wilcoxon como secundaria y la discrepancia entre ambas si la
hay, como en §4z.

### 7.3. Por qué nuestro número NO se compara con el 0,453 publicado

Este apartado existe para que nadie, nosotros incluidos, ponga las dos cifras una al lado de la otra.
Las dos se llaman "Pearson Δ en Unseen Gene: K562" y miden cosas distintas en cinco puntos:

| | El informe | Nosotros |
|---|---|---|
| **Denominador** | todo el pool retenido de K562 en Nadig & Replogle `[paper M.2.3]` | 61 dianas elegidas por tener efecto verdadero detectable |
| **Verdad** | pseudobulks con réplicas y control emparejado por OT `[paper Ec. M.3]` | una fila de pseudobulk por diana en Replogle 2022 GWPS, control = media de las non-targeting, sin `p_adj` |
| **Significación** | perturbaciones filtradas por Score de Wilcoxon ≥ 3,7 `[paper Tabla M.4]` | proxy nuestro, `energy_test_p < 0,05` de `obs`, declarado como proxy |
| **Réplicas** | número no publicado; su único M explícito es 10, y es del cribado de GPNMB `[paper M.4.1]` | 6 por diana, con `cell_idx` fijo, así que miden ruido de muestreo y no variación de estado celular |
| **Techo** | split-half propio, 0,902, calculado con células | el mismo 0,902, **prestado** y declarado como tal |

La consecuencia práctica, escrita para que se cite tal cual: **el 0,453 y el margen de 0,116 del informe
son la referencia de su montaje, no la nuestra.** Lo único de ellos que hemos reproducido es el
mean-shift, que en nuestras dianas fuertes da 0,30-0,35 frente al 0,337 publicado, y eso valida la
escala, el control y la métrica, es decir el arnés. No valida al modelo. Por eso todo titular nuestro
dice **"en nuestra configuración"** y por eso la sección 5 lista nueve limitaciones numeradas. Comparar
nuestro margen con el suyo de frente es un error de lectura, y quien lo haga está comparando dos
denominadores distintos sobre dos verdades distintas.

### 7.4. Lo que NO se hará

Mover el tope después de ver los números de las 36. Probar las otras catorce combinaciones sobre ellas.
Juntar las 36 con las 25 para una sola prueba, porque las 25 ya eligieron la hipótesis. Filtrar las 36
por nada derivado del modelo. Regenerar con otra semilla si el resultado no gusta. Y si la prueba sale
negativa, no se buscará un sexto tope: la magnitud se declara no utilizable con fundamento y el trabajo
sigue sobre los genes nombrados, que es donde el §4z sí encontró señal.

## 8. Enmienda del 2026-12-13: el lote pasa al conjunto retenido OFICIAL

Escrita **antes de generar nada**, después de medir la cobertura del split oficial y antes de gastar GPU.
Sustituye al conjunto de la sección 7, no a su hipótesis ni a su prueba.

### 8.1. Por qué se cambia el conjunto

Antigravity bajó las listas oficiales de `replogle.k562` de `arcinstitute/PIE_splits`
(`replogle_wdataset/unseen_pert/{hepg2,jurkat,rpe1}/test.json`, que es la casilla "gen no visto en línea
vista" `[paper Tabla M.2, casilla 3]`): 838 genes en la unión, 387/393/377 por fold, 33 en la
intersección. Están en `shared_data/gene_sets/`.

Medido: **solo 7 de nuestras 25 dianas están en esas 838**, y ninguna en la intersección de los tres
folds. Nuestras 96 retenidas salen del test de VCC 2025 y Arc muestrea otras perturbaciones, así que el
`.453` publicado se promedia sobre un conjunto que casi no solapa con el nuestro. Eso es exactamente la
limitación 5 de la sección 5, y con las 838 en la mano se puede cerrar sin inventar nada.

### 8.2. Por qué se muestrea al azar y no se cogen las de mayor efecto

Medido el 2026-12-13: de las 838, **837 están en la verdad y 768 pasan `energy_test_p < 0,05`**. Con una
tasa del 92 % el filtro de efecto ya no selecciona efecto, y quien selecciona de verdad es el orden por
magnitud. Las 61 primeras por ese orden son RPS6, RPS27A, RPL17, RPL36, RPS4X, cinco EXOSC, cuatro MED,
dos POLR, FBL, NOP2, PES1, RRS1: ribosoma, exosoma y maquinaria basal de transcripción. En un
knockdown de un gen esencial, buena parte del delta verdadero es muerte celular y parada de
crecimiento, no el programa transcripcional que el modelo predice.

Dos razones para no hacerlo, ambas con respaldo. El margen del modelo **cae** con la fuerza del efecto
(Spearman −0,484, p = 0,014, §4y), así que un lote de efecto máximo es el peor terreno posible. Y el
informe excluye dianas esenciales en su propio cribado `[paper M.4.1]`, de modo que su denominador no es
un conjunto así.

Decisión del propietario (2026-12-13, en tarjeta): **muestreo al azar con semilla fija** entre las 768.
Implementado en `select_effect_targets.elegir(..., seed=...)`, que ordena por nombre antes de sortear
para que la misma semilla dé el mismo conjunto en cualquier máquina, e imprime la mediana de `delta_l2`
de la muestra junto a la de las 768 para que se vea si salió representativa. La semilla se fija **antes**
de generar y se escribe aquí: **`--sample-seed 20261213`**. No se vuelve a sortear. Si el resultado no
gusta, no se cambia la semilla: eso sería elegir el conjunto por su resultado.

### 8.3. Qué se conserva de la sección 7 y qué cambia

Se conserva la hipótesis (el tope 400 mejora el margen), la prueba (signos bilateral α = 0,05), el
contrato campo por campo y la comprobación por programa con `scripts/contract_diff.py`. Cambia el
conjunto (61 dianas sorteadas de las 768 oficiales, no 36 de las nuestras), el directorio
(`holdout_k562_oficial`) y el umbral de la prueba: con n = 61 hacen falta **39 aciertos**, y el poder es
88 % si la tasa real es el 70 %, 63 % al 65 % y 31 % al 60 %.

Lo que se gana: el conjunto deja de estar elegido por nosotros, se alinea con el denominador del informe
y cierra las limitaciones 4 y 5. Lo que se pierde, y se declara: la confirmación ya no es sobre la misma
población que la exploración, así que **un resultado negativo no distinguirá** entre "el tope 400 no
sirve" y "estas dianas son otras". Un resultado positivo, en cambio, es más fuerte que el que buscaba la
sección 7, porque generaliza a otro conjunto.

### 8.4. Lo que NO se hará

Cambiar la semilla. Volver a sortear. Mezclar este lote con el de 25 en una sola prueba. Filtrar las 61
por nada derivado del modelo. Sustituir una diana que falle por otra del sorteo: si una no se genera, se
reporta como ausente y n baja, porque reemplazarla rompería el muestreo.

### 8.5. Por qué `cell_idx` sigue fijo en este lote, y qué cuesta

La limitación 6 de la sección 5 sigue viva a propósito. Este lote se genera con `cell_idx = 0`, la misma
célula control que el de 25, porque el contrato tiene que ser idéntico campo por campo: cambiar la
célula a la vez que se prueba el tope 400 haría que un resultado malo no distinguiera entre "el tope no
sirve" y "cambió el contrato". No se pueden probar dos cosas en la misma corrida.

El precio, declarado: con la célula fija las seis réplicas miden ruido de muestreo y no variación de
estado celular, así que el valor predicho no estima la media poblacional que pide la métrica
`[paper Ec. M.3]`. Variar `cell_idx` merece su propio lote, y es el mejor candidato para el siguiente
gasto de GPU una vez cerrada la pregunta del tope.

### 8.6. Dianas caídas por no tener frase en `kg_sentences.json`

Al lanzar la generación, el contrato paró en CD3EAP, VARS, WDR61 y FGFR1OP: no tienen frase en
`kg_sentences.json` y el pipeline oficial la exige `[docs]`. Son nombres antiguos (VARS es hoy VARS1,
FGFR1OP es CEP43), así que el fichero del modelo usa la nomenclatura nueva y la verdad de Replogle la
vieja.

No se mapean a mano: un diccionario de alias improvisado a mitad de corrida no se puede defender
después. Se aplica el §8.4 y se reportan como ausentes, de modo que **n baja de 61 a 57** y el umbral de
la prueba de signos pasa de 39 a **37 aciertos** (poder 84 % si la tasa real es el 70 %, 57 % al 65 %).
Quedan escritas en el propio fichero de selección, bajo `excluidas_sin_frase`.

Esta caída no sesga la prueba en ninguna dirección: depende de un fichero de nomenclatura y no de nada
que el modelo prediga. Queda pendiente medir cuántos de los 838 genes del split oficial carecen de
frase: si fueran decenas, dejaría de ser una anécdota y habría que declararlo como sesgo del conjunto.

### 8.7. Enmienda del 2026-12-13: las dianas con alias antiguo se recuperan

La §8.6 daba la caída de cuatro dianas por inocua, "depende de un fichero de nomenclatura y no de nada
que el modelo prediga". **Eso era incorrecto**, y la auditoría lo demuestra.

Medido (`shared_data/gene_sets/kg_sentences_k562_alias_audit.json`, API de HGNC): de las 838 dianas del
split oficial, 817 coinciden exacto con `kg_sentences.json`, **21 faltan y las 21 son alias antiguos
cuyo símbolo aprobado sí está** en el fichero. Cero ausencias reales. Y la pérdida no es al azar: **11
de 21 son tRNA sintetasas** (DARS, EPRS, HARS, IARS, KARS, LARS, QARS, RARS, TARS, VARS, WARS) y **2 son
subunidades de Pol I** (CD3EAP → POLR1G, ZNRD1 → POLR1H), es decir dianas muy esenciales. Como el margen
del modelo cae con la fuerza del efecto (§4y), perderlas **le pone las cosas más fáciles**: el sesgo va
a favor de la hipótesis que queremos probar, que es la dirección en la que nunca se puede dejar un sesgo.

Decisión del propietario (2026-12-13, en tarjeta): **mapear el alias y recuperarlas**. No es improvisar:
el mapa es un fichero versionado con la auditoría completa al lado, y `cellgemma.load_alias_map` lo lee
de ahí en vez de llevar el diccionario escrito en el código. `resolve_symbol` solo aplica el alias
cuando el símbolo exacto **no** tiene frase, así que un gen con frase propia nunca se renombra, y
`generate_holdout_batch` imprime cada alias aplicado: sustituir el nombre de una diana en silencio sería
cambiar el experimento sin que se note.

El conjunto vuelve a ser el sorteado: **n = 61**, umbral **39 aciertos**, los mismos de la §8.3. Las
cuatro que faltan se generan al final de la corrida, unos 50 minutos, con el mismo contrato.

---

## 9. RESULTADO del lote OFICIAL de 61 dianas, medido el 2026-12-14 (CPU, cero GPU)

Generación en Colab L4, bf16, `--batch 2`, `--offload ""`, `--cell-idx 0`, `max_genes 1000`, de las
15:50Z a las 23:53Z del 2026-12-13 (57 dianas) más una pasada de 50 minutos para las cuatro de alias
de la §8.7. Directorio `holdout_k562_oficial`. Medición con `scripts/confirm_truncation.py`, que
comprobó primero con `scripts/contract_diff.py` que el contrato es **idéntico** al de
`holdout_k562_efecto25`; si hubiera diferido en un campo, no habría medido nada.

### 9.1. Estado del lote

- **61 de 61 dianas completas, 366 de 366 réplicas aprovechables.** Ninguna diana caída, así que la n
  es la sorteada y el umbral es el prerregistrado en la §8.3: **39 aciertos**.
- Paradas: `eos` 146, `density` 131, `gene_cap` 89 de 366. El tope de 1.000 genes muerde en el **24 %**
  de las réplicas, frente al 35 % (53 de 150) de efecto25.
- Prefijo aprovechable, mediana por diana **671,5 genes** (IQR 275, min 300, max 1.000), algo más corto
  que los 750 de efecto25. **Queda anotado que la lectura previa de que este lote tenía listas más
  largas era errónea**: se había leído el log por nombres de diana y no por proporciones.
- Cola degenerada detectada en 59 de 61 dianas (OPA1 y ROMO1 no).
- R15 sigue cerrado también aquí: razón densidad/eos mediana **1,244** (n = 34 dianas comparables, 12
  por debajo de 1), el mismo patrón que el 1,20 de efecto25. El cortador corta donde la lista ya se
  había acabado.
- LSM7 da prefijo 400 en las seis réplicas, con dispersión cero. Es anómalo y está anotado para
  mirarlo **después**; mirarlo antes de la prueba y decidir en función de lo visto es justo lo que
  prohíbe la §6.4.

### 9.2. La prueba prerregistrada

Combinación fijada antes de generar: tope **400**, convención **`cero_por_lista`**, constantes del
script y no banderas de línea de comandos.

| | |
|---|---|
| Primaria: prueba de signos bilateral, α 0,05 | **41 aciertos de 61**, umbral 39, **p = 0,0099** |
| Mediana del margen pareado | **+0,0144** |
| Secundaria: Wilcoxon de rangos con signo (exacta) | **p < 1e-4** |
| Discrepancia entre las dos | ninguna: las dos rechazan |

**Veredicto: se rechaza la nula.** En el conjunto retenido oficial de Arc, con una configuración
escrita antes de ver un número y una sola prueba, nuestra configuración de CellGemma **bate al prior
de línea celular** en Pearson Δ sobre todos los genes compartidos [paper M.3.3.2].

### 9.3. Qué queda demostrado y qué NO

Lo medido es el margen **modelo menos mean-shift con el tope 400 puesto**. En estas 61 dianas **no se
comparó tope 400 contra sin tope**. Por tanto:

- SÍ queda demostrado: «nuestra configuración con tope 400 bate al prior en el split oficial».
- NO queda demostrado: «el tope 400 es la causa de que lo bata». Para eso falta el margen sin tope
  sobre las mismas 61, que es gratis en CPU (`scripts/truncation_sweep.py` sobre el directorio nuevo)
  pero es una **segunda** medición: se declara descriptiva, nunca como la prueba prerregistrada, que
  ya se gastó.

### 9.4. Tamaño del efecto, dicho sin adornos

Mediana +0,0144 frente al margen publicado de **0,116** en la casilla «Unseen Gene: K562» [Tabla A.9]:
unas **ocho veces menor**. El titular correcto es «nuestra configuración de CellGemma bate al prior de
línea celular en el split oficial, con un margen muy inferior al publicado», y nunca «reproducimos el
informe». Las cinco razones por las que nuestro número no se compara con el 0,453 siguen siendo las de
la §7.3, sin que ninguna se haya cerrado: denominador, verdad de una fila, significación, réplicas y
techo.

### 9.5. Derrotas, y la pregunta que reabren

Pierden 20 dianas: CD3EAP, CDK9, COPS8, CTNNBL1, CYCS, DPH6, FGFR1OP, FNBP4, MANF, MIS18BP1, MRPL38,
MRPL39, MRPL49, PPP1R15B, RAB18, RBM48, SETD2, SLC35B1, TCERG1 y WDR61. Las **tres** mitorribosomales
del lote están entre ellas. El cruce con DepMap sobre efecto25 salió negativo (Spearman +0,077,
p = 0,719) pero con n = 24, que es «no hay evidencia» y no «no hay efecto»; con n = 61 y un conjunto
mucho más esencial la pregunta vuelve a estar abierta y se repite el cruce sobre
`confirmacion_tope400.json`.

### 9.6. Limitaciones que este resultado NO cierra

De las nueve de la sección 5 siguen vivas, íntegras, la 1 (del informe solo hemos reproducido el
mean-shift), la 3 (orden del one-hot no publicado), la 4 (verdad de una fila sin `p_adj`), la 6
(`cell_idx` fijo, así que las réplicas miden ruido de muestreo y no variación de estado celular), la 7
(techo prestado) y la 9 (paneles muertos en K562). Lo que sí cierra es la **5**: las dianas ya no se
eligen con la misma verdad que las juzga, salen del split retenido del propio informe y se sortearon
con semilla fijada por escrito antes de generar.

---

## 10. El tope NO es la causa: barrido sobre las 61 oficiales (2026-12-14, CPU, cero GPU)

`scripts/truncation_sweep.py` sobre `holdout_k562_oficial`, directorio homogéneo bf16, 61 ficheros,
partición sha256 en 39 de exploración y 22 de confirmación.

### 10.1. Medianas medidas, convención `cero_por_lista`, mitad de exploración (n = 39)

| tope | 50 | 100 | 200 | 400 | sin tope |
|---|---|---|---|---|---|
| mediana del margen | −0,0116 | −0,0062 | +0,0015 | +0,0031 | **+0,0064** |
| gana | 6/39 | 5/39 | 26/39 | 26/39 | 23/39 |

**Monótona creciente con la longitud, igual que en efecto25** (§6.6). Sin tope es igual o mejor que con
tope en los dos lotes, con dos conjuntos de dianas distintos y dos sorteos distintos.

**Conclusión: la hipótesis del tope queda falsada también en su forma débil.** No solo truncar corto
empeora (§6.6): truncar a 400 tampoco aporta nada. El positivo de la §9 **no se debe al tope**, y no
hay ninguna razón para regenerar nada con listas cortas. `uno_global` vuelve a ser catastrófico
(−0,3335 sin tope, 1 acierto de 39) y empeorando con la longitud, lo que confirma por tercera vez que
el decoder espera rangos **por lista**.

### 10.2. Comprobación de consistencia entre los dos scripts

El barrido daba +0,0031 con tope 400 sobre 39 dianas y `confirm_truncation` +0,0144 sobre las 61, así
que se comprobó diana por diana antes de escribir nada:

```
dianas comunes 61 | solo barrido [] | solo confirmacion []
mediana barrido   0.014431
mediana confirmac 0.014431
diferencias > 1e-9: 0 de 61
```

**Idénticos bit a bit.** La diferencia era solo que la mitad de exploración de 39 dianas quedó sesgada
a la baja por el sorteo. Queda como aviso de lectura: **la mediana de una mitad sorteada puede quedar
muy lejos de la del conjunto entero**, así que una mediana de media muestra no se compara con una de
muestra completa sin decirlo.

### 10.3. La hipótesis del conjunto de dianas, FALSADA el mismo día

Si la configuración no explica la diferencia entre el No-Go de la §4y y el Go de la §9, lo que quedaba
era **el conjunto de dianas**:

- §4y: las **25 de mayor ‖delta‖** de un conjunto derivado del test de VCC 2025. Margen +0,0156,
  15 de 25, p = 0,578.
- §9: **61 sorteadas al azar** del split retenido oficial de Arc. Margen +0,0144, 41 de 61, p = 0,0099.

Las medianas son casi iguales; lo que cambia es la tasa de acierto. La explicación candidata era el
Spearman **−0,484** de la §4y (cuanto más fuerte la perturbación verdadera, peor le va al modelo): el
modelo batiría al prior en un conjunto representativo y perdería en las perturbaciones fuertes, que
son justo las que se seleccionaron en efecto25.

**Medido sobre las 61, y sale al revés.** Spearman(‖delta verdadero‖, margen) = **+0,2813**,
p = 0,0307 por permutación bilateral con 20.000 barajados y semilla 20261213. Fuerza mediana de las
41 victorias 4,713 frente a 4,422 en las 20 derrotas. Rango de fuerza de la muestra: mediana 4,631,
min 1,984, max 12,002.

Es decir: **el signo del Spearman de la §4y no generaliza**. En un conjunto representativo la relación
es nula o ligeramente positiva, no negativa. La hipótesis queda falsada y con ella la lectura cómoda
de «el modelo solo aporta donde la perturbación es débil», que no se sostiene.

Candidata más parsimoniosa para explicar los dos números a la vez, **sin medir todavía**
[hipotesis]: **restricción de rango**. Las 25 de la §4y se eligieron por mayor ‖delta‖, es decir
seleccionando sobre la propia variable que luego se correlaciona, así que cubren solo la cola alta de
la distribución; dentro de un rango truncado una correlación puede invertir de signo. Diagnóstico
barato: repetir el Spearman en las 61 restringido a las 25 de mayor ‖delta‖. Si ahí sale negativo, un
solo mecanismo explica los dos resultados. Ese subconjunto se elige **sobre el predictor y después de
ver los números**, así que es un diagnóstico de artefacto conocido y nunca una prueba.

Queda abierto, por tanto, qué separa de verdad la §4y de la §9. Los dos candidatos vivos son el origen
del pool (test de VCC 2025 frente al split retenido del propio informe) y el propio criterio de
selección por magnitud. Ninguno está medido.

### 10.4. Qué NO cambia de la sección 9

El veredicto de la §9 se mantiene entero: la prueba prerregistrada se aplicó a la combinación escrita
antes de generar, y que esa combinación resulte no ser la mejor **no invalida su resultado**, porque
lo que se probó fue «el modelo bate al prior con esta configuración», no «esta configuración es
óptima». Lo que sí queda retirado es cualquier lectura de que el tope 400 aporte algo.

---

## 11. Prerregistro del lote con célula control variable (escrito ANTES de generar)

Cierra la limitación **6** de la sección 5: en todos los lotes hasta hoy las réplicas comparten
`cell_idx`, así que miden ruido de muestreo del modelo y **cero** variación de estado celular, y la
media de la predicción no estima la media poblacional que pide la métrica [paper M.3.3.2].

### 11.1. Diseño: tres células, dos réplicas por célula

`controls_sample.json` trae **100 células** para `k562`, con `cell_id`, `expression` y
`prompt_sentence`, y la lista de 18.238 genes es del dataset, no de la célula.

Seis réplicas repartidas en **tres células, dos por célula**. El reparto es
`celdas[seed % len(celdas)]`, determinista, así que una semilla reanudada tras una desconexión cae
siempre en la misma célula.

Por qué tres y no seis, que es la pregunta obvia: con **seis células y una réplica cada una no hay
ningún par dentro de la misma célula** (0 intra, 15 inter), y sin pares intra los dos términos de
varianza no se separan. Con tres células y dos réplicas hay **3 pares intra y 12 inter**, que es el
mismo esquema de la calibración NF4 contra bf16 (§4m). Seis células **con** pares intra exigirían 12
réplicas, el doble de tiempo.

Por qué dos réplicas por célula y no una: las réplicas de un grupo comparten el prompt, y el prompt
depende de la célula, así que una célula por réplica obliga a `--batch 1`. En la L4 eso es 9,4 tok/s
contra 18,3 de grupo, es decir el mismo diseño al doble de coste. Agrupando las semillas por célula el
`--batch 2` se conserva.

Coste: **unas 8,5 h en L4 bf16** (8,4 min/diana medidos en el lote oficial) y **unas 12,2 h en la
RTX 5070 en NF4** (61 × 6 × 120 s/réplica medidos en la 5070; estimado derivado de un tiempo por
réplica, no de una corrida de 61).

### 11.2. Qué NO es este lote

- **No repite la prueba de la §9 ni la sustituye.** El contrato cambia a propósito, así que
  `scripts/contract_diff.py` se negará a compararlo con `holdout_k562_oficial`, y eso es lo correcto.
- Lleva el contrato nuevo de la **§12**, es decir la línea `Source:` del fichero oficial, así que
  tampoco por eso se mezcla con nada anterior.
- Va en su **propio directorio** y, si se corre en NF4, con su propio informe: resultados de
  precisiones distintas nunca comparten `--run-dir` (§5.1).
- No se mide ninguna hipótesis nueva sobre el acierto del modelo. Mezclar dos preguntas en una corrida
  es lo que ya se evitó en la §8.5.

### 11.3. Lo que sí se prueba, prerregistrado aquí

Sobre las cuatro métricas de `scripts/replicate_consistency.py` (`sign`, `jaccard_topk`, `rank_rho`,
`lfc_rho`), comparar los pares **intra célula** contra los pares **inter célula** con Mann-Whitney
bilateral y corrección FDR de Benjamini-Hochberg sobre esas cuatro pruebas, α 0,05.

- Si los pares inter son **menos** parecidos que los intra, la variación de estado celular existe y
  todo lo medido con `cell_idx` fijo subestima el ruido real.
- Si no se distinguen, la célula control no aporta variación en esta configuración y la limitación 6
  queda cerrada por medición en vez de por supuesto.
- Con 3 pares intra por diana el poder por diana es nulo: la comparación se hace **agregando los pares
  de las 61 dianas**, no diana por diana, y se dice en el resultado.

### 11.4. Lo que NO se hará

No se cambiará el número de células ni el reparto después de ver los números. No se elegirá la métrica
que salga significativa: las cuatro se reportan siempre, con su FDR. No se usará este lote para volver
a medir el margen contra el prior, porque su contrato es otro.

---

## 12. DESVIACIÓN DE CONTRATO hallada el 2026-12-14: la línea `Source:` no era la del fichero oficial

`controls_sample.json` trae, para cada una de sus 100 células de `k562`, un campo **`prompt_sentence`**
que es la línea `Source:` tal cual. Nunca lo usamos: `build_prompt` la reconstruía con
`build_source_sentence` a partir de `expression`. **No coinciden.**

### 12.1. Qué se midió

Sobre la célula 0, con el fichero del modelo:

- Las dos frases llevan **1.000 genes** (`SOURCE_TOP_K`), de 6.219 con expresión positiva, y las dos
  están ordenadas de mayor a menor. La ordenación no es el problema.
- El problema son los **empates**. En la posición 24 hay tres genes a 3,878202: el fichero pone
  `MT-ND2 RPL18A RPL11` y nosotros el orden inverso.
- Como el corte en 1.000 cae dentro de una zona de empates, el desempate decide qué genes entran:
  **16 genes de 1.000 difieren** entre nuestra frase y la oficial.

### 12.2. El orden de los empates NO se deduce de lo que publica el fichero

Se probaron las dos reglas obvias, cada una contra las 100 células:

| regla | células que coinciden exacto |
|---|---|
| `np.argsort(-e, kind="stable")` (empates por índice creciente) | **0 de 100** |
| `np.argsort(e, kind="stable")[::-1]` (empates por índice decreciente) | **0 de 100** |

Y se contradicen entre células: en la célula 0 el fichero pone primero el gen de índice **mayor**
(MT-ND2, 18225, antes que RPL11, 258), y en la célula 1 pone primero el de índice **menor**
(RPS12 antes que MT-CYB). Es decir, el orden no es función de (expresión, índice): lo más probable es
que se ordenara sobre un valor anterior al redondeo, donde esos empates no lo eran. **Con los datos
publicados no es reproducible, así que se deja de adivinar.**

### 12.3. Lo que se hace

- `ControlCell` gana `source_sentence`, que `load_control_cell` rellena con el `prompt_sentence` del
  fichero, y `build_prompt` usa esa frase para la línea `Source:`. Es **dato del contrato**, no una
  regla inferida.
- `build_source_sentence` se queda, porque la línea `Mean Global prediction:` se **calcula** sobre la
  línea base y no viene en ningún fichero. Ahora ordena con `kind="stable"`: el `argsort` por defecto
  es quicksort, que **no es estable**, así que hasta hoy el orden de los genes empatados era el que
  saliera, no reproducible y dependiente de la versión de numpy. Eso era un fallo por sí solo.
- El contrato del lote gana la clave `source_sentence: "oficial_si_existe"`, y `contract_diff` la
  compara. Un lote anterior no la lleva, así que **no se reanuda ni se compara** con los nuevos: son
  otro prompt, y mezclarlos sería mezclar dos entradas distintas en la misma diana.

### 12.4. Qué significa para lo ya medido

**No invalida la §9.** El arnés es coherente consigo mismo, y el competidor que reproduce el número
publicado (el mean-shift, 0,30-0,35 contra 0,337) es determinista y **no depende del prompt en
absoluto**, así que la escala, el control y la métrica siguen validados.

Lo que sí es: una desviación de contrato **real, nueva y documentada**, que se suma a la lista de la
sección 5 como limitación **10**, y un candidato más para el margen ocho veces menor que el publicado.
Afecta al 1,6 % de los genes de la frase de entrada, así que no se promete nada: se mide. Prueba
barata, cuando haya GPU: regenerar un puñado de dianas del lote oficial con la frase del fichero y
comparar el margen contra las mismas dianas del lote actual, declarándolo descriptivo.

## 13. El análisis vuelve a casar con el lote: un control por réplica (2026-12-14, CPU)

El lote de la sección 11 genera cada réplica con la célula que le toca (`--cell-idx 0,1,2`),
pero los dos scripts de análisis cargaban **un solo** control, el de `--cell-idx` (defecto 0),
y re-decodificaban con él las seis réplicas. Medido así, el lote de tres células daría un
número sin sentido: dos tercios de las réplicas se decodificarían contra un `x_base` y un
`x_ctrl` que no son los que vieron al generarse. Esto no es una hipótesis: es un desajuste
entre generador y analizador, y había que cerrarlo antes de mirar ningún resultado de ese lote.

### 13.1 Qué cambia

- `truncation_sweep.celda_de(replica, defecto)` lee `cell_idx` de la fila. Los lotes anteriores
  al PR 80 no lo escriben: ahí vale el `defecto`, que es el `--cell-idx` de la línea de comandos,
  y por eso **los números de las secciones 9 y 10 no se mueven**.
- `celdas_del_lote` recoge las células de las réplicas **aprovechables** (una réplica descartada
  no obliga a cargar su control).
- `cargar_controles` carga un control por célula y **aborta** si dos no comparten la lista de
  genes: `gene_to_idx` es único en todo el cálculo y, si las listas difiriesen, los índices que
  llegan al decoder apuntarían a genes distintos según la réplica.
- `shifts_por_celula` calcula un mean-shift por célula. El prior Δ̄ es el mismo, pero `x_ctrl` no,
  así que el competidor determinista cambia con la célula exactamente igual que el modelo.
- `shift_medio(listas, shifts)` promedia el mean-shift **sobre las mismas réplicas** que el
  modelo, no sobre las células distintas. Con una sola célula devuelve su propio vector, así que
  la comparación pareada de los lotes de una célula es idéntica bit a bit a la de antes.
- `listas_de` devuelve `(célula, up, down)` por réplica y es ahora la única puerta de entrada a
  las listas generadas, en los dos scripts.
- El JSON de salida de los dos scripts gana `celdas`, para que al leerlo dentro de un mes se vea
  con cuántas células se midió sin abrir el lote.

### 13.2 Qué NO cambia

No cambia la combinación prerregistrada (tope 400, `cero_por_lista`), ni el umbral de signos, ni
la partición por `sha256`, ni qué réplicas son aprovechables. No es una búsqueda de configuración:
es hacer que el analizador lea el contrato que el generador escribió.

### 13.3 Consecuencia al leer el lote de células

El mean-shift de una diana depende ahora de **qué** células aportaron réplicas aprovechables. Si
una diana pierde las dos réplicas de una célula, su competidor no es el mismo que el de las demás.
Al informar hay que decir, por diana, cuántas células entraron; con 3 × 2 réplicas basta perder
dos para quedarse con dos células. Esto es una limitación del diseño de 6 réplicas, no del código.

### 13.4 Dos arreglos de usabilidad que venían del lanzamiento de anoche

- `generate_holdout_batch.replicas_minimas`: el defecto `MIN_SAMPLES_CLEAN=5` no es múltiplo de 3
  células y abortaba el lanzamiento. Ahora el **defecto** sube al siguiente múltiplo (6 con 3
  células, 8 con 4) e imprime que lo ha hecho. Un `--replicates` explícito NO se toca: cambiar en
  silencio lo que el propietario escribió sería generar un contrato distinto del que pidió.
- `read_targets` lee con `utf-8-sig`. `Out-File -Encoding utf8` de PowerShell 5.1 escribe BOM y
  `json.loads` lo rechaza con `Unexpected UTF-8 BOM`; el fichero de las 4 dianas de alias se creó
  así y falló.

### 13.5 FALLO DEL REPARTO DE CÉLULAS, medido el 2026-12-14 sobre los dos lotes

El lote de la sección 11 pedía 3 células × 2 réplicas. **Salió 4 + 2 + 0.** Medido sobre
`holdout_k562_cellidx` (bf16, L4): 61 ficheros, 366 réplicas aprovechables, 244 de la célula 0,
122 de la célula 1, **ninguna de la célula 2**, y el reparto es `(0: 4, 1: 2)` en las 61 dianas
sin excepción. El lote NF4 de la 5070 muestra el mismo patrón en su registro (semillas 0, 3, 6, 9
→ célula 0; semillas 1, 4 → célula 1).

Causa, en el código del PR 80: `grupos_por_celula` agrupa las semillas por célula y las recorre en
orden, pero la condición de parada era **global** (`n_ok >= min_usable`). Con 12 semillas, la
célula 0 se lleva 0, 3, 6, 9 y la 1 se lleva 1, 4, 7, 10; al completarse la sexta réplica
aprovechable el bucle corta antes de llegar a ninguna semilla de la célula 2. No es azar ni una
diana rara: es determinista y le pasa a las 61.

Arreglo (mismo PR): `cuota_por_celula(min_usable, n_celdas)` y `usables_por_celula(rows, celdas)`.
La cuenta pasa a ser por célula, tanto al decidir si una diana está completa (`plan_target`) como
al parar el bucle de generación, y una célula que ya llegó a su cuota se salta. Con una sola célula
el comportamiento es idéntico al de siempre. El plan impreso añade `cuota_por_celula`.

Consecuencia práctica: volver a lanzar el mismo comando sobre el mismo `--out-dir` ya no da las
dianas por completas y **genera solo lo que falta de la célula 2**, sin repetir ninguna semilla
(`plan_target` sigue arrancando en `max(semilla) + 1`). Conviene subir `--max-attempts` a 18 en esa
pasada, porque de las 6 semillas restantes solo 2 caen en la célula 2; `max_attempts` no está en
el contrato que compara `contract_diff`, así que no rompe la comparabilidad.

Qué se puede medir mientras tanto, y con qué honestidad: con 2 células y 4 + 2 réplicas la prueba
prerregistrada de §11 (intra contra inter) **sí se puede correr**, da 7 pares intra y 8 inter por
diana, y es la misma prueba. Lo que NO se puede es presentarla como el diseño de §11: hay que decir
que fueron 2 células de 3 y que el reparto es desigual. Si se completa la célula 2, el reparto
queda 4 + 2 + 2 y el análisis debe quedarse con las **dos primeras réplicas aprovechables de cada
célula por orden de semilla** —regla fijada aquí, antes de mirar ningún margen— para no promediar
un número desigual de réplicas por célula.

### 13.6 El script de la prueba de §11: `scripts/cell_consistency.py`

`scripts/replicate_consistency.py` contesta otra pregunta (misma diana contra dianas
distintas) y no sirve para §11. El script nuevo compara, **dentro de cada diana**, las parejas
intra célula contra las inter célula, agrega las parejas sobre las 61 dianas y aplica una sola
prueba por métrica, Mann-Whitney bilateral, con FDR de Benjamini-Hochberg sobre la familia de
las cuatro (`sign_agreement`, `jaccard_topk`, `rank_spearman`, `lfc_spearman`).

- `biolab.recovery.mann_whitney_u`: aproximación normal con corrección por empates, sin scipy
  (que vive en el grupo opcional `analytics` y no está en el entorno de Colab). Devuelve `p=None`
  si un grupo está vacío o la varianza nula es cero, nunca un número inventado.
- La primaria usa `equilibrar(filas, 2)`: las dos primeras réplicas aprovechables de cada célula
  **por orden de semilla**, no por orden de fichero, que depende de en qué pasada se generó cada
  una. Con 2 × 3 células cada célula aporta un par intra (3 intra, 12 inter por diana).
- La sensibilidad usa las 4 + 2 + 2 completas (8 intra, 20 inter por diana). Si las dos lecturas
  discrepan, manda la primaria y la discrepancia se reporta.
- El `lfc` de cada réplica se decodifica con el control de **su** célula, igual que en §13.
- `--no-decoder` salta `lfc_spearman` y deja las otras tres, que no necesitan el decoder.

Lo que este diseño NO puede concluir: que la célula no influya. Un Mann-Whitney no significativo
no es una prueba de equivalencia, y eso se imprime en la propia salida del script.

## 14. RESULTADO de la prueba de células, medido el 2026-12-15 (CPU, cero GPU)

La prueba prerregistrada en §11 y rematada en §13.5 se corrió sobre los dos lotes, que son
**independientes entre sí** (bf16 en L4 y NF4 en la 5070, directorios e informes separados como
exige §5.1). Las dos dan lo mismo.

### 14.1 Lo medido

61 dianas, reparto `4 + 2 + 2` en las 61. Primaria equilibrada a 2 réplicas por célula: 183 pares
intra célula y 732 inter. Sensibilidad con todas: 488 intra y 1.220 inter.

| métrica | bf16 intra | bf16 inter | dif | NF4 intra | NF4 inter | dif |
|---|---|---|---|---|---|---|
| `sign_agreement` | 1,0000 | 0,9975 | +0,0025 | 1,0000 | 1,0000 | +0,0000 |
| `jaccard_topk` | 0,3356 | 0,2595 | **+0,0761** | 0,3378 | 0,2548 | **+0,0831** |
| `rank_spearman` | 0,8592 | 0,8129 | **+0,0463** | 0,8643 | 0,8005 | **+0,0639** |
| `lfc_spearman` | 0,9500 | 0,9416 | **+0,0083** | 0,9539 | 0,9485 | **+0,0054** |

En negrita, las tres que pasan el FDR con q < 0,0001 en las dos precisiones y en las dos lecturas
(primaria y sensibilidad). `sign_agreement` no separa en ninguna (bf16 q = 0,16 primaria y 0,11
sensibilidad; NF4 q = 0,46 y 0,06): está saturada en 1,0 y no tiene recorrido para distinguir nada.

### 14.2 Qué significa

**La célula control sí cambia lo que genera el modelo.** Dos réplicas de la misma célula se
parecen más entre sí que dos de células distintas, y la diferencia no es marginal en la métrica
que mide qué genes se nombran: el Jaccard sube de 0,26 a 0,34, un 30 % relativo.

Eso **confirma la limitación 6 de §5** con números: las réplicas de célula fija de todos los lotes
anteriores (§4y, §9) miden solo ruido de muestreo a T=0,7 y **subestiman** la variabilidad real.
La advertencia que lleva el docstring de `replicate_consistency.py` desde el piloto ("cota
optimista del ruido") queda medida, no supuesta.

El efecto es grande en los genes que se nombran (`jaccard_topk`, `rank_spearman`) y pequeño en el
vector decodificado (`lfc_spearman`, +0,008 y +0,005 sobre 0,95). La explicación es la misma que
viene desde §4y: el modelo nombra del orden de 750 genes de 18.238 y al resto les pone el prior,
así que dos vectores completos se parecen aunque las listas difieran. Es coherente con todo lo
anterior, no es un hallazgo nuevo.

### 14.3 Qué NO prueba, y qué abre

- No dice que el modelo acierte más o menos con una célula que con otra: mide acuerdo entre
  réplicas, no acierto contra la verdad. Para eso hace falta el margen por célula.
- No separa qué parte del efecto viene de la frase `Source:` del prompt y qué parte del `x_ctrl` y
  el `x_base` con los que se decodifica. Las dos cambian a la vez con la célula, y este diseño no
  las distingue. Separarlas exigiría generar con el prompt de una célula y decodificar con el
  control de otra, que es una configuración fuera de contrato.
- Abre una pregunta medible y barata, sin GPU: **¿cambia el margen contra el mean-shift según la
  célula?** Con el lote actual se puede calcular el margen de §9 usando solo las réplicas de cada
  célula y comparar las tres. Si el margen se mueve con la célula, el número de §9 depende de una
  elección arbitraria (`cell_idx 0`) y hay que reportarlo como tal.
- Que las dos precisiones coincidan en dirección y en tamaño sobre lotes independientes es la
  réplica más limpia que tiene este proyecto hasta ahora, y de paso refuerza el veredicto de la
  calibración NF4 vs bf16.

### 14.4 `scripts/margin_by_cell.py`: el margen de §9, célula a célula (descriptivo)

Lo abre §14.3 y **no está prerregistrado**: se calcula después de haber visto que la célula cambia
lo que el modelo nombra, así que no decide nada y no toca el veredicto de §9, que ya está
publicado. El script lo imprime en su propia cabecera para que nadie lo lea como una prueba.

Calcula, por diana y por célula, `Pearson(δ del modelo con esa célula, verdad) −
Pearson(mean-shift de esa célula, verdad)`, con el tope 400 y `cero_por_lista` de §7.2 (los
importa de `confirm_truncation.py`, no los redefine: si se pudieran mover aquí sería otra búsqueda
contra la misma verdad). Después compara las células entre sí con Wilcoxon de rangos con signo
sobre las diferencias pareadas por diana, con FDR sobre las tres parejas.

Aviso que va antes que los números, y también en la salida del script: cada célula aporta 2
réplicas contra las 6 que promedia §9. Menos promedio es más ruido, así que estos márgenes se
comparan **entre sí** y nunca con el +0,0144 publicado.

---

## 15. Cierre de la fase de validación en K562 (2026-12-15)

Cierra los cuatro puntos pendientes de validación en `ESTADO_Y_TRASPASO_2026-12-15.md` (§7.1–§7.4),
todos medidos en CPU contra `K562_gwps_raw_bulk_01.h5ad` (respaldado en
`MyDrive/cellgemma/verdad/`) y sin mezclar precisiones. Todos los informes JSON quedan archivados
en `MyDrive/cellgemma/informes_efecto25/` y `D:\AI\stuffforai\runs\informes_nf4\`.

### 15.1 Margen por célula (`scripts/margin_by_cell.py`, descriptivo, `n = 61`)

2 réplicas por célula, tope 400, `cero_por_lista` (`margin_by_cell_bf16.json` y
`margin_by_cell_nf4.json`):

| Célula | `bf16` mediana margen (gana) | `nf4` mediana margen (gana) |
| :---: | :---: | :---: |
| `0` | `+0.0066` (`41/61`) | `+0.0059` (`36/61`) |
| `1` | `+0.0039` (`40/61`) | `+0.0057` (`39/61`) |
| `2` | `+0.0062` (`42/61`) | `+0.0033` (`39/61`) |

Comparaciones pareadas entre células (Wilcoxon con signo + BH):
- **`bf16`:** `[0, 1]` dif `+0.0030` (`35/61`, `p = 0.0888`, `q = 0.1332`); `[0, 2]` dif `-0.0013`
  (`25/61`, `p = 0.5068`, `q = 0.5068`); `[1, 2]` dif `-0.0009` (`25/61`, `p = 0.0538`, `q = 0.1332`).
- **`nf4`:** `[0, 1]` dif `+0.0014` (`33/61`, `p = 0.7591`, `q = 0.9602`); `[0, 2]` dif `-0.0017`
  (`30/61`, `p = 0.9602`, `q = 0.9602`); `[1, 2]` dif `-0.0021` (`24/61`, `p = 0.4074`, `q = 0.9602`).

**Lectura:** aunque `cell_idx` cambia qué genes nombra el modelo (§14), **el margen contra
`mean-shift` no depende de haber elegido `cell_idx 0`** en ninguna de las dos precisiones
(`q >= 0.133` en `bf16`, `q = 0.960` en `nf4`). El veredicto de §9 (`41/61`) no es un artefacto de
la célula elegida.

### 15.2 Métrica secundaria DEG $R^2$ con $k = 20$ (`scripts/deg_r2.py`, PR #87)

Medida sobre `holdout_k562_oficial` (`bf16`, `n = 61/61`, `deg_r2_oficial.json`) sobre **perfiles
absolutos** normalizados a `12.142 + log1p` (`x_ctrl + delta`), seleccionando los top-20 genes
compartidos por `|y_true_abs - x_ctrl|` (sustitución declarada de Wilcoxon FDR < 0.05 porque el
pseudobulk no trae `p_adj`):

- **`model_r2`:** mediana `0.8684` (Q25 `0.7837`, Q75 `0.9201`, IQR `0.1363`).
- **`mean_shift_r2`:** mediana `0.8427` (Q25 `0.7542`, Q75 `0.9260`, IQR `0.1718`).
- **Margen pareado (`model - mean_shift`):** mediana `+0.0061` (Q25 `-0.0142`, Q75 `+0.0642`, IQR
  `0.0784`), `36/61` victorias, Wilcoxon `p = 0.0303`.
- Referencia del informe `[paper Tabla M.2, casilla 3]`: `0.948` CellGemma frente a `0.924`
  mean-shift (diferencia `+0.024`; aquí la diferencia entre medianas es `+0.0257`, en un nivel
  absoluto más bajo por las diferencias de denominador y selección de DEGs declaradas).

### 15.3 Efecto de la frase `Source:` oficial en célula 0 (`scripts/source_phrase_effect.py`, PR #88)

Comparación descriptiva en `cell_idx = 0` entre `holdout_k562_cellidx` (`Source:` oficial del PR
81) y `holdout_k562_oficial` (frase anterior, `M = 6`), tope 400, `cero_por_lista`
(`source_phrase_effect_bf16.json`, `n = 61`):

- **Primaria (`M = 2 vs M = 6`, lectura débil):** `new_med = +0.0066` (`41/61`) vs `old_med =
  +0.0144` (`41/61`), `diff_med = -0.0024`, Wilcoxon `p = 0.0445`.
- **Sensibilidad (`M = 4 todas c0 vs M = 6`):** `new_med = +0.0119` (`44/61`) vs `old_med =
  +0.0144` (`41/61`), `diff_med = +0.0000`, Wilcoxon `p = 0.7001`.

**Lectura:** la caída en `M = 2` es ruido por promediar menos réplicas; con `M = 4` la diferencia
pareada desaparece (`diff_med = +0.0000`, `p = 0.7001`). Los 16/1.000 genes distintos de la frase
`Source:` oficial no alteran el margen en célula 0.

### 15.4 Calibración pareada `bf16` vs `NF4` (`scripts/nf4_vs_bf16_paired.py`, PR #89)

Cierra el ABIERTO 2 de calibración de precisión comparando `margin_by_cell_bf16.json` y
`margin_by_cell_nf4.json` sobre las 61 dianas y 3 células (`nf4_vs_bf16_paired.json`):

| Bloque (`n = 61`) | `bf16` med | `nf4` med | `dif (bf16 − nf4)` | `bf16 > nf4` | `p` | `q (BH)` | Spearman `rho` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Célula `0` | `+0.0066` | `+0.0059` | `+0.0036` | `36/61` | `0.2052` | `0.6155` | `0.7376` |
| Célula `1` | `+0.0039` | `+0.0057` | `+0.0005` | `32/61` | `0.7754` | `0.7754` | `0.8111` |
| Célula `2` | `+0.0062` | `+0.0033` | `-0.0005` | `29/61` | `0.4578` | `0.6867` | `0.6079` |
| **Media 3 células** | **`+0.0060`** | **`+0.0056`** | **`+0.0010`** | **`33/61`** | **`0.1378`** | — | **`0.8473`** |

**Lectura:** no hay diferencia estadísticamente significativa entre `bf16` y `NF4` en ninguna célula
(`q >= 0.615`) ni en la media (`dif = +0.0010`, `p = 0.1378`), y el ordenamiento entre dianas es
fuertemente concordante (`Spearman rho = 0.8473`). `NF4` en la RTX 5070 local es estadísticamente
equivalente a `bf16` en L4 para este régimen, manteniendo la regla de no mezclar directorios ni
informes.

### 15.5 Conclusión de la fase de validación y transición a §7.5

1. **Qué queda validado con medida:** CellGemma en K562 supera de forma reproducible al `mean-shift`
   tanto en Pearson $\Delta$ (§9: `41/61`, `p = 0.0099`) como en DEG $R^2$ ($k = 20$: `36/61`,
   `p = 0.0303`). El margen no depende de la célula control elegida (§15.1), ni de la frase
   `Source:` anterior (§15.3), ni de la esencialidad en DepMap (PR #78), ni se degrada en `NF4`
   frente a `bf16` (§15.4).
2. **Qué sigue acotando el uso:** la señal específica del modelo es real pero pequeña sobre el
   vector completo de 18.238 genes porque ~17.500 genes reciben el prior global; la variabilidad
   entre células vive sobre todo en los genes nombrados (`jaccard_topk`, §14).
3. **Implicación directa para §7.5:** cualquier variable científica o heurística construida encima
   de CellGemma debe operar sobre los **genes nombrados** o sobre el **residual $\delta - \text{prior}$**,
   nunca sobre el vector decodificado completo de 18.238 genes.

### 15.6 Alcance científico vigente (`b5f8044`)

El repositorio opera exclusivamente sobre el pipeline científico de inferencia y evaluación
transcriptómica (`467 passed` en la suite científica). El único límite de alcance vigente en la
matriz de riesgos es **R2** (dominio validado: K562).

---

## 16. Prerregistro §7.5 — Variable 1: respuesta de módulos biológicos sobre el residual (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre las 61 dianas de `holdout_k562_oficial`
(RISK §6.4):

- **Módulos con fuente (`biolab/modules.py`):**
  1. **`mito`:** `MITOCHONDRIAL_DNA` (genes codificados en el ADN mitocondrial).
  2. **`antiox`:** `HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY` (Liberzon et al. 2015, *Cell Syst*
     1:417-425; `shared_data/gene_sets/hallmark_reactive_oxygen_species_pathway.tsv`).
- **Puntuación competitiva no paramétrica por diana y módulo $M$:**
  $$\text{score}(v, M) = \text{median}(v[M]) - \text{median}(v[\text{fondo}])$$
  sobre los genes compartidos entre el decoder y `K562_gwps_raw_bulk_01.h5ad`, usando `TOPE=400` y
  `CONVENCION="cero_por_lista"` (`confirm_truncation.py`).
- **Dos pruebas primarias (sobre `n = 61`, FDR Benjamini-Hochberg sobre los 2 módulos):**
  1. **Señal en el residual específico ($\delta - \text{prior}$):**
     `Spearman(score(delta_model - delta_ms, M), score(delta_true - delta_ms, M)) > 0`,
     p-valor bilateral por permutación (10.000 permutaciones, semilla 0), `q (BH) <= 0.05`.
  2. **Mejora en error absoluto frente a `mean-shift`:**
     `|score(delta_model, M) - score(delta_true, M)| < |score(delta_ms, M) - score(delta_true, M)|`,
     Wilcoxon pareado (`biolab.recovery.wilcoxon_signed_rank`), `q (BH) <= 0.05`.

### 16.1 Resultados medidos (`holdout_k562_oficial`, `bf16`, `n = 61`)

Informe archivado en `MyDrive/cellgemma/informes_efecto25/module_response_eval_bf16.json`:

| Módulo (`n = 61`) | Residual Spearman `rho` (`p` / `q BH`) | Error abs. med (`model` vs `mean-shift`) | Victorias | Wilcoxon (`p` / `q BH`) | Veredicto |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mito` (`MT-*`)** | **`+0.4774`** (`0.0002` / **`0.0004`**) | **`0.0604`** vs `0.0671` | **`40/61`** | `0.0070` / **`0.0140`** | **Pasa ambas** |
| **`antiox` (Hallmark ROS)** | `+0.0807` (`0.5369` / `0.5369`) | `0.0087` vs `0.0090` | `35/61` | `0.1690` / `0.1690` | **No pasa (nulo)** |

**Lectura:** sobre el residual $\delta - \text{prior}$, CellGemma captura de forma fuerte y
estadísticamente significativa la respuesta del módulo **mitocondrial (`MT-*`)** (`rho = +0.477`,
`q = 0.0004`) y reduce el error absoluto frente a `mean-shift` en `40/61` dianas (`q = 0.014`).
En cambio, para **Hallmark ROS (`antiox`)** no hay señal medible sobre el residual en este lote
(`q = 0.537`), por lo que no se debe usar `antiox` como variable predictiva en K562 sin nueva
evidencia.

---

## 17. Prerregistro §7.5 — Variable 2: precisión direccional en genes nombrados (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre las 61 dianas de `holdout_k562_oficial`
(RISK §6.4):

- **Subconjuntos de genes nombrados por diana** (desde los prefijos truncados a `TOPE = 400`,
  `CONVENCION = "cero_por_lista"`, intersección con `K562_gwps_raw_bulk_01.h5ad`):
  1. **`all_named`:** todos los genes nombrados en al menos una réplica.
  2. **`top50_named`:** los 50 genes más consistentemente nombrados (ordenados por número de
     réplicas que los nombran y, en empate, por magnitud `|delta_model - delta_ms|`).
- **Dos pruebas primarias (sobre `n = 61`, FDR Benjamini-Hochberg sobre los 2 subconjuntos):**
  1. **Exactitud direccional total (`sign(delta_model) == sign(delta_true)` vs `mean-shift`):**
     evaluada sobre los **mismos** genes nombrados con Wilcoxon pareado
     (`biolab.recovery.wilcoxon_signed_rank`), `q (BH) <= 0.05`.
  2. **Exactitud direccional del residual específico (`sign(delta_model - delta_ms) ==
     sign(delta_true - delta_ms)`):** evaluada contra el azar (`0.50`) con Wilcoxon pareado
     (`acc - 0.50`), `q (BH) <= 0.05`.

### 17.1 Resultados medidos (`holdout_k562_oficial`, `bf16`, `n = 61`)

Informe archivado en `MyDrive/cellgemma/informes_efecto25/named_genes_accuracy_bf16.json`:

| Subconjunto (`n = 61`) | Genes/diana (med) | Exactitud signo (`model` vs `mean-shift`) | Victorias (`p` / `q BH`) | Residual `>50 %` (med, victorias, `p` / `q BH`) |
| :--- | :---: | :---: | :---: | :---: |
| **`all_named`** | `570` | `64.73 %` vs `64.36 %` | `36/61` (`0.2211` / `0.2211`, NS) | **`52.64 %`**, **`39/61`** (`0.0010` / **`0.0019`**) |
| **`top50_named`** | `50` | **`72.00 %`** vs `68.00 %` | **`36/61`** (`0.0002` / **`0.0003`**) | `44.00 %`, `23/61` (`0.7431` / `0.7431`, NS) |

**Lectura:**
- En los **50 genes más consistentemente nombrados (`top50_named`)**, CellGemma sube la exactitud
  direccional total de `68.0 %` (`mean-shift`) a **`72.0 %`** (`+4.0 pp`, `q = 0.0003`).
- En el conjunto completo de genes nombrados (**`all_named`**, med 570 genes), la exactitud
  direccional del **residual específico** ($\delta - \text{prior}$) supera el azar (`52.64 %`,
  `39/61` dianas, `q = 0.0019`), aunque la mejora es modesta en magnitud.

---

## 18. Prerregistro §7.5 — Variable 3: filtro de consenso multicélula (`cell_idx 0, 1, 2`) (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre las 61 dianas de `holdout_k562_cellidx`
(`bf16`, lectura primaria equilibrada de 2 réplicas por célula, `TOPE = 400`,
`CONVENCION = "cero_por_lista"`):

- **Partición por consenso entre células control** (genes nombrados en intersección con
  `K562_gwps_raw_bulk_01.h5ad`):
  1. **`consensus_3cells`:** genes nombrados en las **3 células control** (`{0, 1, 2}`).
  2. **`single_cell_only`:** genes nombrados en **exactamente 1 célula control**.
- **Dos pruebas primarias (sobre `n = 61`, sin `scipy`, Wilcoxon pareado por diana):**
  1. **Efecto del filtro de consenso:** exactitud direccional total (`sign(delta_model) ==
     sign(delta_true)`) en `consensus_3cells` frente a `single_cell_only` (`p <= 0.05`).
  2. **Ganancia sobre `mean-shift` dentro de `consensus_3cells`:** exactitud direccional de
     `delta_model` frente a `delta_ms` sobre los mismos genes de `consensus_3cells` (`p <= 0.05`).

### 18.1 Resultados medidos (`holdout_k562_cellidx`, `bf16`, `n = 60`)

Informe archivado en `MyDrive/cellgemma/informes_efecto25/multicell_consensus_filter_bf16.json`
(1 diana sin genes en `consensus_3cells` reportada ausente, `n = 60` dianas pareadas):

| Comparación (`n = 60`) | Genes/diana (med) | Exactitud signo (med) | Dif. pareada (med) | Victorias | Wilcoxon `p` | Veredicto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`consensus_3cells` vs `single_cell_only`** | `125` vs `302` | **`69.47 %`** vs `62.26 %` | **`+5.22 pp`** | **`44/60`** | **`< 0.0001`** | **Pasa** |
| **`consensus_3cells`: `model` vs `mean-shift`** | `125` | **`69.47 %`** vs `67.78 %` | — | **`36/60`** | **`0.0044`** | **Pasa** |

**Lectura:** el consenso entre las 3 células control (`cell_idx 0, 1, 2`) funciona como un **filtro
heurístico validado** sobre la salida de CellGemma: reduce el ruido de genes nombrados en una sola
célula (`+5.22 pp` de exactitud direccional, `44/60`, `p < 0.0001`) y mantiene una ventaja
significativa sobre `mean-shift` dentro del subconjunto filtrado (`p = 0.0044`).

---

## 19. Prerregistro Paso 1 — Control de confusores en `mito` (`MT-*`) (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre `module_response_eval_bf16.json` (`n = 61`)
y DepMap Public 24Q4 (`CRISPRGeneEffect.csv`, K562 `ACH-000551`):

- **Control 1 (exclusión de dianas mitocondriales y ribosomales directas):**
  - Prefijos/símbolos mitocondriales directos: `MRPL*`, `MRPS*`, `COX*`, `CYCS`, `OPA1`, `ROMO1`,
    `SLC25A*`, `ATP5*`, `NDUF*`, `UQCR*`, `TIMM*`, `TOMM*`.
  - Prefijos ribosomales citosólicos: `RPS*`, `RPL*`.
  - Se calcula `Spearman(pred_resid_score, true_resid_score)` (p-valor bilateral por 10.000
    permutaciones, semilla 0) en: (a) todas las dianas no mitocondriales, y (b) todas las dianas
    ni mitocondriales ni ribosomales.
- **Control 2 (Spearman parcial controlada por esencialidad/viabilidad DepMap):**
  - Se residualizan linealmente los rangos de `pred_resid_score` y `true_resid_score` frente a los
    rangos de `gene_effect` (K562 `ACH-000551`, resolviendo los 4 alias HGNC auditados), y se
    calcula la correlación de rangos parcial con p-valor bilateral por 10.000 permutaciones
    (semilla 0), tanto en el lote completo con DepMap como en el subconjunto no mitocondrial.
- **Criterio Go/No-Go:** **Go** si `rho > 0` y `p_perm <= 0.05` tanto tras excluir dianas
  mitocondriales/ribosomales como en la Spearman parcial controlada por DepMap. Si cae a
  `p_perm > 0.05`, `mito` queda acotada como marcador de daño mitocondrial/estrés directo.

### 19.1 Resultados medidos (`mito_confounder_check_bf16.json`) — Veredicto: **GO**

Excluidas mitocondriales directas (10): `COX5A`, `CYCS`, `MRPL38`, `MRPL39`, `MRPL49`, `MRPS21`,
`MRPS25`, `OPA1`, `ROMO1`, `SLC25A3`. Excluidas ribosomales (3): `RPL30`, `RPS19`, `RPS26`.

| Control | `n` | `rho` / `rho_partial` | `p_perm` (10k, seed 0) |
| :--- | :---: | :---: | :---: |
| Todas las dianas | `61` | `+0.4774` | `0.0002` |
| Sin dianas mitocondriales (`non_mito`) | `51` | **`+0.4936`** | **`0.0005`** |
| Sin mitocondriales ni ribosomales (`non_mito_non_ribo`) | `48` | **`+0.3960`** | **`0.0060`** |
| Parcial DepMap `ACH-000551` (todas) | `60` | **`+0.4714`** | **`0.0004`** |
| Parcial DepMap `ACH-000551` (`non_mito`) | `50` | **`+0.4815`** | **`0.0008`** |
| Parcial DepMap `ACH-000551` (`non_mito_non_ribo`) | `48` | **`+0.4179`** | **`0.0039`** |

**Conclusión (GO):** la señal del residual específico de CellGemma en `MT-*` **no** es un
artefacto de dianas mitocondriales/ribosomales directas ni de esencialidad/viabilidad en DepMap
(`rho_partial = +0.4179`, `p_perm = 0.0039` en las 48 dianas restantes).

---

## 20. Prerregistro Paso 2 — Inversiones de signo frente a `mean-shift` (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre `holdout_k562_oficial` (`all_named` y
`top50_named`) y `holdout_k562_cellidx` (`consensus_3cells`, 2 réplicas/célula), ambos en `bf16`
con `TOPE = 400` y `CONVENCION = "cero_por_lista"`:

- **Dos métricas por diana y subconjunto** (ignorando ceros exactos en `y_true`, `y_mod` o `y_ms`):
  1. **`flip_precision`:** entre los genes donde **CellGemma contradice a `mean-shift`**
     (`sign(y_mod) != sign(y_ms)`), fracción en la que **CellGemma tiene razón**
     (`sign(y_mod) == sign(y_true)`). Se contrasta contra `0.50` con Wilcoxon pareado por diana
     (`biolab.recovery.wilcoxon_signed_rank`, sin `scipy`) y FDR Benjamini-Hochberg sobre los 3
     subconjuntos.
  2. **`discordant_recovery`:** entre los genes donde **la verdad contradice a `mean-shift`**
     (`sign(y_true) != sign(y_ms)`, donde `mean-shift` acierta 0 %), fracción que CellGemma
     invierte correctamente (`sign(y_mod) == sign(y_true)`).
- **Criterio Go/No-Go:** **Go** si `flip_precision > 50 %` con `q (BH) <= 0.05` en al menos uno
  de los subconjuntos priorizados (`top50_named` o `consensus_3cells`), demostrando que cuando el
  modelo contradice al promedio genérico acierta significativamente mejor que el azar.

### 20.1 Resultados medidos (`sign_flip_eval_bf16.json`) — Veredicto: **GO**

| Subconjunto | `n` (con flips) | Flips/diana (med) | `flip_precision` (med) | `>50 %` | Wilcoxon (`p` / `q BH`) | `discordant_recovery` (med) | Veredicto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all_named`** | `61` | `37` | `54.17 %` | `36/61` | `0.0874` / `0.0874` | `10.36 %` | NS |
| **`top50_named`** | `56` | `6` | **`73.21 %`** | **`36/56`** | `0.0011` / **`0.0033`** | **`23.08 %`** | **Pasa** |
| **`consensus_3cells`** | `57` | `14` | **`57.14 %`** | **`36/57`** | `0.0071` / **`0.0106`** | **`14.52 %`** | **Pasa** |

**Conclusión (GO):** dentro de los subconjuntos priorizados, cuando CellGemma **contradice a
`mean-shift`**, acierta significativamente por encima del azar: **`73.21 %`** en `top50_named`
(`q = 0.0033`, rescatando `23.1 %` de los genes donde `mean-shift` falla) y **`57.14 %`** en
`consensus_3cells` (`q = 0.0106`). Sin filtrar (`all_named`), la señal se diluye (`54.2 %`, NS).

---

## 21. Prerregistro Paso 3 — Estratificación por fuerza de perturbación (`delta_l2`) (2026-12-15)

Definición fijada **antes** de ejecutar el cálculo sobre las 61 dianas de `holdout_k562_oficial`:

- **Estratificación por mediana de `delta_l2`** (`effect_targets_oficial.json`):
  - **`lower_half` (`delta_l2 <= mediana`, perturbaciones moderadas/débiles del lote).**
  - **`upper_half` (`delta_l2 > mediana`, perturbaciones fuertes del lote).**
- **Cuatro métricas evaluadas en cada estrato** (reutilizando los JSON ya generados, sin `scipy`):
  1. Margen de Pearson $\Delta$ (`confirmacion_tope400.json`): mediana, victorias `>0`, Wilcoxon `p`.
  2. Módulo `mito` (`module_response_eval_bf16.json`): `Spearman(pred_resid, true_resid)` (10.000 permutaciones, semilla 0).
  3. `top50_named` exactitud direccional vs `mean-shift` (`named_genes_accuracy_bf16.json`): Wilcoxon pareado.
  4. `top50_named` `flip_precision` vs `0.50` (`sign_flip_eval_bf16.json`): Wilcoxon pareado.
- **Criterio Go/No-Go:** **Go (generaliza a moderadas)** si en `lower_half` al menos 2 de las 4
  métricas mantienen dirección positiva y `p <= 0.05`. Si no, el dominio operativo queda acotado a
  perturbaciones de efecto fuerte (`delta_l2 > mediana`).

### 21.1 Resultados medidos (`strength_stratification_bf16.json`) — Veredicto: **GO** (2/4 en `lower_half`, 4/4 en `upper_half`)

Corte por mediana `delta_l2 = 4.631`:

| Métrica | `lower_half` (`n = 31`, `1.98–4.63`) | `upper_half` (`n = 30`, `4.65–12.00`) |
| :--- | :---: | :---: |
| **Margen Pearson $\Delta$** | **`+0.0036`**, `20/31`, **`p = 0.0058`** | **`+0.0230`**, `21/30`, **`p = 0.0008`** |
| **Módulo `mito` residual** | **`rho = +0.3633`**, **`p = 0.0447`** | **`rho = +0.5536`**, **`p = 0.0015`** |
| **`top50_named` exactitud signo** | `62.0 %` vs `62.0 %` (`13/31`, `p = 0.1027`, NS) | **`92.0 %`** vs `72.0 %` (`23/30`, **`p = 0.0006`**) |
| **`top50_named` `flip_precision`** | `54.4 %` (`13/26`, `p = 0.4005`, NS) | **`78.5 %`** (`23/30`, **`p = 0.0003`**) |

**Conclusión:** el régimen operativo queda acotado con precisión: en perturbaciones moderadas
(`delta_l2 <= 4.63`) sobreviven la señal global (`p = 0.0058`) y la respuesta mitocondrial
(`p = 0.0447`), mientras que la alta precisión direccional en `top50_named` (`92 %` vs `72 %`) y
las inversiones de signo fiables (`78.5 %`) pertenecen al régimen de perturbaciones fuertes
(`delta_l2 > 4.63`).

---

## 22. Prerregistro Tahoe — ganancia del filtro de consenso de 3 células (2026-12-15, ANTES de generar)

Escrito con el lote de 95 fármacos de Tahoe (A549, `tahoe.CVCL_0023`, 5 µM) **todavía corriendo en
la RTX 5070** y con los 5 centinelas `bf16` como única evidencia vista. Fija la predicción, el
estadístico, el conjunto de genes, la prueba y los umbrales antes de mirar un solo resultado de los
95, que es lo que exige la §6.4.

### 22.1 De dónde sale la predicción (lo único que se ha mirado)

Medido sobre `holdout_tahoe_centinela5_bf16` (5 fármacos, 30/30 réplicas aprovechables, `bf16`,
3 células × 2 réplicas, `max_genes = 1000`):

- Prefijo aprovechable: mediana **500** genes (IQR 400–612, min 100, max 750).
- **El tope de 1.000 no muerde ninguna vez** (0 de 30), frente al 24 % de las réplicas en
  `holdout_k562_oficial`. En Tahoe el modelo para solo, bastante por debajo del tope.
- Medianas por célula casi iguales (525 / 510 / 450): la variación de longitud es muestreo, no
  célula. La dispersión dentro de un fármaco sí es grande (Acetazolamide, 100 → 750, factor 7,5).
- Consenso de las 3 células: retiene **315–416 genes** por fármaco (mediana ~348) de uniones por
  célula de 450–812. Razón consenso / lista más corta 0,42–0,77. En K562 el consenso retenía **125**
  de 302 (§18.1), es decir descartaba ~60 %; aquí descarta en torno a la mitad de eso.

### 22.2 La predicción

> **La ganancia direccional del filtro de consenso de 3 células en Tahoe será MENOR que los
> +5,22 pp medidos en K562 (§18.1).**

Mecanismo que se está poniendo a prueba: que el beneficio del filtro venga de **cuánto descarta**.
Si descarta la mitad y la ganancia no baja, ese mecanismo es falso y el filtro estará haciendo otra
cosa.

### 22.3 Cómo se mide, fijado aquí

- **Estadístico:** exactitud direccional (`sign(delta_model) == sign(delta_true)`) en
  `consensus_3cells` **menos** la de `single_cell_only`, calculada por fármaco; se reporta la
  **mediana de las diferencias pareadas** y se contrasta con **Wilcoxon pareado de rangos con
  signo** (`biolab.recovery.wilcoxon_signed_rank`, sin `scipy`).
- **Conjunto de genes:** los nombrados, en intersección con la verdad de A549, con `TOPE = 400` y
  `CONVENCION = "cero_por_lista"`, lectura primaria **equilibrada a 2 réplicas por célula** por
  orden de semilla (§13.5).
- **Una sola prueba primaria.** El resto es descriptivo.

### 22.4 Umbrales, con el borde inferior partido

| Mediana pareada | Lectura |
|---|---|
| `> 0` y `<= +3.5 pp` | **CONFIRMA**: el filtro funciona y rinde menos que en K562, que es lo predicho. |
| `> +3.5` y `<= +5.22 pp` | **INDETERMINADO**, se reporta como tal y no se lee en ninguna dirección. |
| `> +5.22 pp` | **FALSA** la predicción: el mecanismo del descarte no explica el filtro. |
| `<= 0` | **RESULTADO DISTINTO, no confirmación**: el filtro de consenso no funciona en Tahoe. Acota el dominio del filtro a perturbaciones génicas y no confirma nada sobre su mecanismo. |

El `+3.5` sale de que el consenso descarta aquí en torno a la mitad de lo que descartaba en K562, y
la mitad de `+5,22` son `+2,6`: deja margen y sigue siendo una predicción que se puede perder. El
borde inferior está partido a propósito: un `<= +3.5` sin más habría dejado que un filtro que no
aporta nada, o que resta, «confirmara» la predicción igual que un `+2,6`.

### 22.5 Lo que NO se hará

No se cambiará el umbral después de ver el número. No se sustituirá la métrica primaria por otra
que salga significativa. No se leerá la exactitud direccional de Tahoe junto a la de K562 como si
estuvieran en la misma escala: son datasets, decoders y verdades distintos, y lo que se compara es
la **ganancia del filtro dentro de cada uno**. Antes de cualquier porcentaje sobre `top50_named` se
publica la distribución de longitudes de prefijo del lote completo, porque con listas de 100 genes
el «top 50» es media lista y no una cola seleccionada.

---

## 23. Auditoría reproducible multi-tejido: HepG2 (`n = 35`) y RPE1 (`n = 39`) (2026-12-15)

Re-evaluación completa y bit-a-bit determinista (`diff = 0`, `missing_truth = 0`, `NaN = 0`) con los
scripts versionados en `main` (`scripts/multicell_consensus_filter.py`,
`scripts/precision_jaccard_paired.py` y `biolab.truth_bulk.read_truth`, PRs #107, #108, #110, #111).
Convención: `TOPE = 400`, `CONVENCION = "cero_por_lista"`, equilibrado a `2` réplicas por célula
(`cell_idx ∈ {0, 1, 2}`), precisión `NF4` para el lote completo y `bf16` para los 5 centinelas.

### 23.1 HepG2 (hepatoblastoma, ATCC HB-8065, `n = 35`, `NF4`)

- **Cobertura:** 35 de 36 dianas de la intersección; `LARS` queda excluida como alias HGNC antiguo
  ausente en `kg_sentences.json` (no es un filtro post-hoc).
- **Consenso de 3 células vs 1 célula sola (`consensus_3cells - single_cell_only`):**
  `83.1 %` vs `68.6 %`, mediana pareada **`+5.85 pp`** (IC95 bootstrap 5.000 remuestras, semilla 0:
  `[-0.51, +8.97]`), `22/35`, `p = 0.0503`, `q_BH = 0.0503` (en el borde de significación).
- **Consenso de 3 células vs `mean-shift`:** `83.1 %` vs `75.8 %`, mediana pareada **`+0.00 pp`**
  (IC95 `[-0.57, +0.48]`), `17/35`, `p = 0.3286`, `q_BH = 0.3286` (NS).
  - Nota: en `Pearson Δ` global sobre los 8.802 genes, el modelo sí supera a `mean-shift`
    (`24/35`, `+0.0109`, `p = 0.0015`; sin mito/ribo `p = 0.0115`).
- **Estratos DepMap (`ACH-000739`, `CRISPRGeneEffect_24Q4.csv`):**
  - Esenciales (`n = 22`): `87.85 %` vs `90.08 %` (NS).
  - No esenciales (`n = 13`): `62.17 %` vs `62.03 %` (NS).
  - `partial_spearman(delta_l2, margen | DepMap) = -0.1006` (`p = 0.617`, NS): no muestra
    dependencia significativa a `n = 35` (nota: no es comparable con el `+0.4179` de K562 §19,
    que corresponde al módulo mitocondrial `MT-*` residual controlando por DepMap).
- **Calibración `NF4 vs bf16` (5 centinelas, `pair_by = cell`):**
  `lfc_spearman = 0.9862`, `sign_agr_named = 99.88 %`; `jaccard_topk` pareado `intra_bf16 = 0.3856`,
  `intra_nf4 = 0.4597`, `inter = 0.3758` (`q = 0.337`, NS).
- **Limitaciones declaradas para v1:**
  1. `nadig24_hepg2_preprocessed.h5ad` viene en `log1p`, por lo que el pseudobulk de diana es media
     de `log1p` (en K562 es `log1p` de media de cuentas); no se comparan valores absolutos de
     `Pearson` entre tejidos.
  2. El contraste `3 células × 2 réplicas` (`M = 6`) vs `1 célula × 2 réplicas` (`M = 2`) confunde
     tamaño muestral con diversidad celular en HepG2; queda declarado como limitación explícita en
     v1.

### 23.2 RPE1 (epitelio pigmentario retiniano sano no tumoral, `n = 39`, `NF4`)

- **Consenso de 3 células vs 1 célula sola:** `94.2 %` vs `84.3 %`, mediana pareada **`+4.34 pp`**
  (IC95 `[+0.55, +8.09]`), `27/39`, **`p = 0.0035`**, **`q_BH = 0.0047`**.
- **Consenso de 3 células vs `mean-shift`:** `94.2 %` vs `91.9 %`, mediana pareada **`+0.24 pp`**
  (IC95 `[+0.00, +1.27]`), `25/39`, **`p = 0.0105`**, **`q_BH = 0.0140`**.
  - Rescata un tejido sano donde el `Pearson Δ` global crudo perdía (`16/39`, `-0.0158`).
- **Estratos DepMap (`ACH-002464`, `CRISPRGeneEffect_24Q4.csv`):**
  - Esenciales (`n = 27`): **`94.79 %` vs `92.62 %`** (`18/27`, **`p = 0.0076`**).
  - No esenciales (`n = 12`): `74.17 %` vs `68.95 %` (`p = 0.594`, NS).
- **Calibración `NF4 vs bf16` (5 centinelas, `pair_by = cell`):**
  `lfc_spearman = 0.9868`, `sign_agr_named = 100.00 %`; `jaccard_topk` pareado `intra_bf16 = 0.3378`,
  `intra_nf4 = 0.3742`, `inter = 0.3681` (`q = 0.827`, NS).
- **Limitación declarada:** igual que en HepG2, `replogle22_rpe1_preprocessed.h5ad` viene en `log1p`
  (media de `log1p`).
- **Reproducibilidad de estas cifras: la vía queda abierta, no cerrada (2026-12-22, hallazgo A5 de la
  auditoría del PR #126).** Los seis scripts que tenían `k562` cableado en `cg.load_decoder` y
  `cg.load_control_cell` (`sign_flip_eval`, `named_genes_accuracy`, `module_response_eval`,
  `source_phrase_effect`, `deg_r2`, `calibrate_precision`) aceptan ya `--dataset` (por defecto `k562`, así
  que ningún comando anterior cambia de resultado) y `--controls-json`. Hasta entonces, un revisor que
  clonara `main` y los apuntara a un lote de HepG2 o RPE1 no obtenía un número peor: obtenía **otro**
  número, decodificado con el decoder y las células de K562.
- **Lo que sigue abierto es el lado de la verdad.** Cuatro de esos seis siguen leyendo la verdad con
  `read_bulk_truth` (`sign_flip_eval:156`, `named_genes_accuracy:148`, `module_response_eval:181`,
  `source_phrase_effect:145`), que asume el pseudobulk de cuentas crudas de K562: una fila por diana, los
  controles reconocibles en `obs_names` y la columna `var["gene_name"]`. Sobre
  `nadig24_hepg2_preprocessed.h5ad` y `replogle22_rpe1_preprocessed.h5ad` falla con `TruthBulkError` por dos
  vías independientes —la diana vive en `obs["gene"]`, así que no encuentra ninguna fila `non-targeting`
  (`truth_bulk.py:107`), y RPE1 no trae `var["gene_name"]` (`truth_bulk.py:97`)—, que es la deuda de
  contrato `read_bulk_truth` vs `read_truth`. Es decir: el lado del decoder ya es correcto, pero los dos
  scripts que están detrás de las precisiones de sign-flip y de Top-50 todavía **no corren de punta a punta**
  en estos dos tejidos.
- **Nadie ha vuelto a correr HepG2 ni RPE1 con estos seis scripts**, así que el `83.1 %` y el `94.2 %` de
  esta sección **siguen sin reconfirmar** desde el repositorio: proceden de la evaluación descrita en
  `§23`, no de una corrida posterior a este parche.
- **La garantía que fallaba:** `tests/test_architecture_invariants.py` vigilaba una lista blanca de tres
  ficheros que dejaba fuera justo a esos seis, así que el test estaba en verde mientras el problema existía.
  Ahora vigila `scripts/` entero y un test comprueba que la cobertura no se quede corta al añadir scripts.

---

## 24. Cierre Tahoe (`n = 95` fármacos unseen en A549) y manifiesto criptográfico SHA-256 (2026-12-15)

Evaluación oficial del lote `holdout_tahoe_a549_cellidx_nf4` (`95/95` fármacos de
`pie_splits_tahoe_a549_unseen_pert.json` a `5.0 µM` en `A549 / CVCL_0023`) contra la verdad DE de
`Tahoe-100M` (`tahoe_a549_5uM_truth.parquet`: `3,179,153` filas extraídas de los shards `00000–00020`,
`95/95` fármacos cubiertos, `missing_truth = 0`, `NaN = 0`).

### 24.1 Distribución de longitudes de prefijo (requisito obligatorio de §22.5)

Sobre `n = 569` réplicas aprovechables del lote completo de 95 fármacos:

- Mediana: **400.0** genes · IQR: **244.0** (`Q25 = 300`, `Q75 = 544`) · mín: **100** · máx: **1.000**.
- `309 / 569` réplicas alcanzan `>= 400` genes (`TOPE = 400`).

### 24.2 Prueba primaria única de §22.3 y veredicto congelado de §22.4

- **`consensus_3cells` vs `single_cell_only` (`TOPE = 400`, equilibrado 2 rep/célula):**
  `74.70 %` vs `63.16 %`, mediana pareada **`+9.41 pp`** (IC95 bootstrap 5.000 remuestras, semilla 0:
  `[+5.88, +12.42]`), `73/95`, **`p = 2.01e-7`**, **`q_BH = 8.05e-7`**.
- **Veredicto prerregistrado (§22.4):** **`FALSA`** (`+9.41 pp > +5.22 pp`).
  La predicción de que el beneficio del consenso era proporcional a la fracción descartada queda
  **refutada**: incluso descartando menos genes que en K562, el filtro de consenso de 3 células
  produce una ganancia mayor en perturbaciones farmacológicas, lo que indica que aísla señal real
  consistente entre estados celulares y no un mero recorte de cola.
- **Contraste `consensus_3cells` vs `mean-shift`:**
  `74.70 %` vs `67.69 %`, mediana pareada **`+1.69 pp`** (IC95 `[+0.64, +3.18]`), `60/95`,
  **`p = 0.0014`**, **`q_BH = 0.0055`**.
- **Sensibilidad por tamaño del consenso (`n_cons`):**
  - `n_cons >= 200` (`n = 61`): `+8.43 pp`, `41/61`, `p = 0.0062`.
  - `n_cons < 200` (`n = 34`): `+13.89 pp`, `32/34`, `p = 1.2e-8`.
- **Calibración `NF4 vs bf16` (5 centinelas, `pair_by = cell`):**
  `lfc_spearman = 0.9661`, `sign_agr_named = 99.88 %`; `jaccard_topk` pareado `intra_bf16 = 0.4842`,
  `intra_nf4 = 0.4440`, `inter = 0.4504` (`q = 0.283 / 0.551`, NS).

### 24.3 Resumen consolidado de los 4 dominios (`n = 229` perturbaciones oficiales, BH-FDR `m = 4`)

| Dominio | Precisión | `n` | `3c` vs `1c` (mediana, IC95) | `p` / `q_BH` | `3c` vs `mean-shift` (mediana, IC95) | `p` / `q_BH` | `NF4 vs bf16` (`sign_agr`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K562** (leucemia, CRISPRi) | `bf16` | 60 | `+5.22 pp` `[+2.14, +8.87]` (`44/60`) | `2.42e-5` / `4.84e-5` | `+1.11 pp` `[+0.00, +2.33]` (`36/60`) | `0.0044` / `0.0087` | `99.54 %` |
| **HepG2** (hepatoblastoma, CRISPRi) | `nf4` | 35 | `+5.85 pp` `[-0.51, +8.97]` (`22/35`) | `0.0503` / `0.0503` | `+0.00 pp` `[-0.57, +0.48]` (`17/35`) | `0.3286` / `0.3286` | `99.88 %` |
| **RPE1** (retina sana, CRISPRi) | `nf4` | 39 | `+4.34 pp` `[+0.55, +8.09]` (`27/39`) | `0.0035` / `0.0047` | `+0.24 pp` `[+0.00, +1.27]` (`25/39`) | `0.0105` / `0.0140` | `100.00 %` |
| **Tahoe A549** (fármacos 5 µM) | `nf4` | 95 | **`+9.41 pp`** `[+5.88, +12.42]` (`73/95`) | `2.01e-7` / `8.05e-7` | **`+1.69 pp`** `[+0.64, +3.18]` (`60/95`) | `0.0014` / `0.0055` | `99.88 %` |

### 24.4 Manifiesto criptográfico SHA-256 (lotes y archivos de verdad auditados)

| Artefacto | SHA-256 |
| :--- | :--- |
| `K562_bf16_3cel` (61) | `673c48b9f91d6b746dbd851c8507deaa8ca0cf84f0aa057fbdce5b9ab5d23543` |
| `HepG2_nf4_3cel` (35) | `fd722e70494f6dbdc78cc3826aed7245985e0d814495a68b0b9eea8bcbdcec38` |
| `HepG2_bf16_cent5` (5) | `dbeefd804fa8c9121d8d66a280c5e1a8178fd001c962baf978ec64bd4b54d96f` |
| `RPE1_nf4_3cel` (39) | `11c1561deafc63de0e340987bced3e40cf9ba7ec2ec38d00c04421c1bf6a2bc5` |
| `RPE1_bf16_cent5` (5) | `c83006f2df1917724b695715922f90a35ee4f9112057bb7a623953d48d2bd58b` |
| `Tahoe_nf4_95` (95) | `1d1d4cce8a101ac44be7812089c31b935806753de8bb41dcb58c96970c6f29e4` |
| `Tahoe_bf16_cent5` (5) | `eab72d36f275c4562416b7cef49144be43bba3627cab1b1114855376a2bc07f2` |
| `Tahoe_A549_5uM_truth.parquet` | `da5dda39db3b66fe6123c64da243f98e1e3816949904131b0761b4400fe0f35d` |
| `CRISPRGeneEffect_24Q4.csv` | `3d8f3ec6dbf2db7ff834b79b508622ec0b226f3518003fe96ecf5a4fcf167e3b` |

---

## 25. Prerregistro v1.1 — Control `M = 6` en 1 célula (`cell_idx = 0`) vs diversidad de 3 células en Tahoe A549 (2026-12-16, EN CURSO)

Escrito con el lote `holdout_tahoe_a549_cell0_m6_nf4` (`95` fármacos unseen en A549 a `5.0 µM`,
`NF4`, **`cell_idx = 0`, `M = 6` réplicas**, `--batch 1`) **todavía corriendo en la RTX 5070**
(fármaco 4/95 al momento de escribir esto, 0 métricas evaluadas). Fija la hipótesis, el estadístico
y los umbrales para separar **diversidad celular (`3 células × 2 réplicas`)** de **reducción de
varianza por tamaño muestral (`1 célula × 6 réplicas`)**.

### 25.1 Pregunta científica y diseño pareado

- **Lote A (ya auditado, §24):** `holdout_tahoe_a549_cellidx_nf4` (`3 células × 2 réplicas`, `M = 6` total).
- **Lote B (control en curso):** `holdout_tahoe_a549_cell0_m6_nf4` (`1 célula × 6 réplicas`, `M = 6` total, `cell_idx = 0`).
- **Conjunto de genes en cada brazo:** genes nombrados en los 3 bloques de 2 réplicas del mismo
  tamaño (`(s0,s1) ∩ (s2,s3) ∩ (s4,s5)` en `cell_idx = 0` vs `c0 ∩ c1 ∩ c2` en 3 células), con
  `TOPE = 400`, `CONVENCION = "cero_por_lista"`, misma verdad `tahoe_a549_5uM_truth.parquet`.
- **Prueba primaria única:** exactitud direccional de **Lote A (`3×2`) menos Lote B (`1×6`)** por
  fármaco (`n = 95`), mediana de diferencias pareadas y **Wilcoxon pareado de rangos con signo**
  (`biolab.recovery.wilcoxon_signed_rank`).

### 25.2 Umbrales de veredicto (fijados antes de ver resultados)

| Mediana pareada (`3×2` − `1×6`) | `p` (Wilcoxon) | Lectura |
|---|---|---|
| `> +1.0 pp` | `< 0.05` | **DIVERSIDAD CELULAR CONFIRMADA:** cruzar 3 células aporta señal adicional sobre 6 réplicas de 1 sola célula. |
| `[-1.0, +1.0] pp` o `p >= 0.05` | cualquiera | **EQUIVALENTE A `M = 6`:** la ganancia del filtro proviene de la reducción de varianza por consenso de 6 réplicas, no de la diversidad entre células de control. |
| `< -1.0 pp` | `< 0.05` | **1 CÉLULA SUPERA A 3:** el consenso intra-célula a `M = 6` es superior; acota el papel de la diversidad celular. |

### 25.3 Resultado oficial y veredicto cerrado (2026-12-16, `scripts/eval_m6_vs_diversity.py`, PR #119)

Evaluado de forma determinista con `scripts/eval_m6_vs_diversity.py` sobre
`holdout_tahoe_a549_cellidx_nf4` (`3×2`) y `holdout_tahoe_a549_cell0_m6_nf4` (`1×6`, `cell_idx = 0`),
contra `tahoe_a549_5uM_truth.parquet` (`missing_in_truth = 0`). `DAIDZIN` tuvo `5/6` réplicas
aprovechables en `1×6` y queda omitida automáticamente por balance estricto, dejando **`n = 94`
fármacos pareados** (`569` réplicas aprovechables en `3×2`, `564` en `1×6`; mediana de longitud de
prefijo `400.0` en ambos brazos).

- **SHA-256 del lote `1×6` (`holdout_tahoe_a549_cell0_m6_nf4`, 95 JSONs):**
  `5cc45e0fb9b3ec5d57927560fe64a9f1ac899433c48bcd040324dc8814b19a06`
  (ZIP SHA-256: `7ac06e2d63e62ee5470dcb7b407366552ca887d8c70e33a5395a465ee09a5118`).
- **Prueba primaria única (§25.1):**
  - `3 células × 2 réplicas` (mediana `239.5` genes): exactitud mediana `74.79 %`.
  - `1 célula × 6 réplicas` (mediana `292.5` genes): exactitud mediana `74.92 %`.
  - **Diferencia pareada (`3×2 − 1×6`):** mediana **`+1.26 pp`** (IC95 bootstrap 5.000 remuestras:
    **`[+0.39, +2.41]`**), **`57 / 94` victorias** (`37` derrotas, `0` empates), Wilcoxon pareado
    **`p = 0.0223`**.
- **Veredicto prerregistrado (§25.2):** **`DIVERSIDAD_CELULAR_CONFIRMADA`** (`+1.26 pp > +1.0 pp` y
  `p = 0.0223 < 0.05`).
- **Contraste descriptivo contra `mean-shift` (mismo `n = 94`, mismo `M = 6`):**
  - **`3 células × 2 réplicas` vs `mean-shift`:** **`+1.68 pp`**, **`59 / 94` victorias**, **`p = 0.0021`** (supera al prior).
  - **`1 célula × 6 réplicas` vs `mean-shift`:** `+0.52 pp`, `50 / 94` victorias, **`p = 0.2152` (NS)** (no supera al prior).
  - *Conclusión:* a igual tamaño muestral (`M = 6`), repetir 6 veces la misma célula **no** basta para superar al `mean-shift`; la diversidad entre 3 estados celulares sí.

---

## 26. Ampliación de centinelas `bf16` en Tahoe A549 (`n = 9`, v1.1, 2026-12-16)

Auditoría pareada ampliada de `n = 5` a **`n = 9` fármacos completos** (`6/6` réplicas `{0:2, 1:2, 2:2}`,
`replicas sin pareja = 0`): `(R)-Verapamil`, `APTO-253`, `AZD-7648`, `Abiraterone acetate`,
`Acetazolamide`, `Arbutin`, `Ataluren`, `BI-3406` y `Belumosudil`.

- **SHA-256 del directorio (`9` JSONs `bf16`):**
  `9e23d821487906064cb67f504ce2f4af5743bca2f2cf9930928b9270d4a6e012`
  (ZIP SHA-256: `00d58bfb6cba32908439879fe46129e0a0c6b5f73114fb1b5b57627fac14e60a`).
- **Acuerdo entre precisiones (`bf16` vs `NF4`):**
  - `lfc_spearman`: mediana **`0.9740`** (`0.9265–0.9790`).
  - Acuerdo de signo en vector completo: **`99.16 %`**; en consenso compartido (`c3_bf16 ∩ c3_nf4`): **`94.44 %`** (`87.1–98.4 %`).
- **`jaccard_topk` pareado (`--pair-by cell`, `TOPE = 400`):**
  - `scripts/precision_jaccard_paired.py` (Mann-Whitney sobre pares): `intra_bf16 = 0.4715` (`n = 27`),
    `intra_nf4 = 0.3806` (`n = 27`), `inter = 0.4072` (`n = 108`), `q = 0.250 / 0.277` (NS).
  - **Wilcoxon pareado a nivel de fármaco (cero pseudorreplicación, `n = 9`):**
    `inter − intra_bf16 = -0.0510` (**`p = 0.0078`**); `inter − intra_nf4 = -0.0465` (`p = 0.2031`, NS).
- **Exactitud biológica contra verdad de laboratorio (`Tahoe-100M`) tras consenso de 3 células:**
  - `bf16`: mediana **`72.06 %`** · `NF4`: mediana **`73.74 %`** · diferencia pareada (`NF4 − bf16`) =
    **`+1.68 pp`** (`6/9` fármacos, Wilcoxon **`p = 0.4961`**, NS).
- **Lectura honesta:** `NF4` introduce una leve deriva a nivel de lista individual (`-0.051` Jaccard
  pareado por fármaco respecto a `bf16`, en línea con Lee 2026), pero **el filtro de consenso de 3
  células absorbe esa deriva sin degradar la exactitud biológica final contra laboratorio húmedo**.

---

## 27. Barrido completo `95/95` en `bf16` vs `NF4` en Tahoe A549 (v1.2, 2026-12-17)

Completados los **95/95 fármacos** de Tahoe-100M A549 en `bf16` puro (`570` réplicas útiles, `0` parciales,
L4 sin CPU offload mediante `--offload ""`), pareados uno a uno contra el lote `NF4` (`RISK §24`).

- **SHA-256 del directorio (`95` JSONs `bf16`):**
  `dee54d87e0e495c0a074cabd164fe62842ebabea06d873481f2ea32a45b032b3`
- **Prefijos aprovechables (`bf16`, `n = 570`):** mediana **`477` genes** (IQR `388–600`, `416/570 >= 400`).
- **Consenso de 3 células en `bf16` puro (`scripts/multicell_consensus_filter.py --dataset tahoe`, `n = 94` evaluables):**
  - `consensus_3cells` vs `single_cell_only`: **`72.36 %` vs `62.57 %`**, mediana pareada **`+6.03 pp`**,
    **`64/94` victorias**, Wilcoxon **`p = 2.00 × 10⁻⁶`** → veredicto prerregistrado **`FALSA`**.
    Confirma de forma rotunda que el filtro de consenso funciona en `bf16` puro y no es un artefacto de 4-bit.
  - `consensus_3cells` vs `mean-shift` en `bf16` (`n = 95`): `72.36 %` vs `67.17 %`, mediana pareada
    **`+0.00 pp`**, `47/95`, **`p = 0.5450` (NS)** (en `bf16` retiene `274` genes de consenso vs `239.5` en `NF4`).
- **`jaccard_topk` pareado (`scripts/precision_jaccard_paired.py --pair-by cell`, `n = 95`, `TOPE = 400`):**
  - `intra_bf16 = 0.5625` (`n = 285`) · `intra_nf4 = 0.5569` (`n = 284`) · **`inter = 0.4898`** (`n = 1,138`).
  - `inter_vs_intra_bf16`: `p = 3.06 × 10⁻⁷`, **`q = 6.12 × 10⁻⁷`** · `inter_vs_intra_nf4`: `p = 2.43 × 10⁻⁵`,
    **`q = 2.43 × 10⁻⁵`** → reproducción independiente a gran escala de Lee (2026) en moléculas pequeñas.
- **Exactitud biológica pareada `NF4 − bf16` contra verdad `Tahoe-100M`:**
  - **Crudo (`1c`, `n = 94`):** `NF4 = 62.96 %` vs `bf16 = 62.57 %` (`+0.91 pp`, `54/94`, **`p = 0.0651`**, NS).
  - **Consenso (`3c`, `n = 95`):** **`NF4 = 74.70 %` vs `bf16 = 72.30 %`** (**`+2.22 pp`**, **`66/95`**,
    Wilcoxon **`p = 3.95 × 10⁻⁶`**). `NF4` no degrada el consenso; al contrario, su ligera poda adicional
    eleva la precisión direccional frente a `bf16`.

---

## 28. Control de invariancia SMILES en Tahoe A549 (HF #35, `n = 10`, `bf16` y `NF4`, v1.2, 2026-12-17)

Ejecutado con `scripts/smiles_invariance_control.py` (`seed = 20261217`, `n = 10` fármacos: `Erlotinib`,
`Bentamapimod`, `Ranolazine`, `TAK-733`, `Ribociclib`, `Elimusertib hydrochloride`,
`Methylprednisolone succinate`, `Quinidine (15% dihydroquinidine)`, `Berbamine (dihydrochloride)`,
`RMC-6236`) comparando el SMILES **`original`** de `Tahoe-100M` (kekulizado, mayúsculas `C=C`) frente a
RDKit **`canonical`** (aromático, minúsculas `c`, `n`) y RDKit **`randomized`** (aromático con orden
de átomos permutado), en lotes separados (`6/6` réplicas útiles por fármaco, `0` parciales):

- **SHA-256 de los 4 lotes (`10` JSONs cada uno):**
  - `bf16_canonical_n10`: `102938309eb565331a078d9bed6d8d68fe67f146e7ee4228b48acddeff4ce48a`
  - `bf16_randomized_n10`: `c925ba2ee5ec9d52257b1aaa3ae54f409a280efed98806a918616d90e0516de9`
  - `nf4_canonical_n10`: `2fc6586b0dcb20f20b69becc7f415b4bd0a6399c0afb10012ba2566a58e21a8f`
  - `nf4_randomized_n10`: `c4ac3e358d821f900713f524874fde2658688e35bcbf21f4e82c43038a47177d`
- **Resultados pareados frente a `original` (`scripts/smiles_invariance_control.py compare`, `n = 10`):**
  - **`bf16` — `canonical` vs `original`:** consenso `3c` sube de **`61.66 %` → `82.43 %`** (**`+16.00 pp`**,
    **`10/10`**, **`p = 0.0020`**); `3c vs mean-shift`: **`8/10`, `p = 0.0098`**; `1c` crudo: `−0.61 pp`, `p = 0.6250` (NS).
  - **`bf16` — `randomized` vs `original`:** consenso `3c` **`79.69 %`** (`+11.80 pp`, `7/10`, `p = 0.0273`); `1c`: `+2.80 pp`, `p = 0.0645`.
  - **`NF4` — `canonical` vs `original`:** consenso `3c` sube de **`68.58 %` → `82.01 %`** (**`+13.63 pp`**,
    **`10/10`**, **`p = 0.0020`**); `3c vs mean-shift`: **`8/10`, `p = 0.0137`**; `1c` crudo: `+0.34 pp`, `p = 0.4922` (NS).
  - **`NF4` — `randomized` vs `original`:** consenso `3c` **`80.94 %`** (`+8.25 pp`, `9/10`, `p = 0.0098`); `1c`: `+1.06 pp`, `p = 0.1934`.
- **Conclusión:** `CellGemma` **no es invariante a la representación SMILES** (confirma HF #35 en `10/10`
  fármacos en ambas precisiones). Convertir los SMILES kekulizados de `Tahoe-100M` a **SMILES aromáticos
  canónicos RDKit** desbloquea `+13.6` a `+16.0 pp` de exactitud direccional **exclusivamente en sinergia
  con el filtro de consenso de 3 células** (`~82 %`, venciendo a `mean-shift` tanto en `bf16` como en `NF4`).
  **Ese «exclusivamente» describe el piloto `n = 10` y solo él**, donde los dos brazos `1c` salieron NS
  (`−0.61 pp`, `p = 0.6250` en `bf16`; `+0.34 pp`, `p = 0.4922` en `NF4`); al escalar a `n = 95` deja de
  valer. La conclusión fechada se conserva tal cual, pero no se cita sin la nota de actualización de
  justo debajo.
- **Nota de actualización (v1.3, tras `RISK §29`):** al escalar a `n = 95`, el brazo `1c` crudo
  también mejora significativamente (`+5.49 pp`, `p = 1.09e-6` en `bf16`; `+6.71 pp`,
  `p = 7.00e-8` en `NF4`). Por tanto, el término «exclusivamente» de la conclusión piloto
  `n = 10` queda superado: el efecto ocurre en `1c` y se amplifica bajo consenso `3c`.
- **`q_BH` de esta sección: `RISK §30`.** Los `p` de arriba son crudos; los `q` de la familia (una por
  precisión, `m = 5`) están en `§30`. Ninguno cambia de veredicto, pero `3c randomized` vs `original` en
  `bf16` queda **dentro por poco** (`q = 0.0455`).

---

## 29. Barrido completo `95/95` con SMILES canónicos RDKit en `bf16` y `NF4` (v1.3, 2026-12-18)

Extensión a escala completa (**95/95 fármacos**, `570` réplicas útiles por precisión, `0` parciales) del
control de invariancia SMILES (`RISK §28`, HF #35), reemplazando los SMILES kekulizados originales de
`Tahoe-100M` por **SMILES aromáticos canónicos RDKit** (`Chem.MolToSmiles(mol, canonical=True)`) en
ambas precisiones (`bf16` en L4 sin offload y `NF4` en RTX 5070), manteniendo lotes estrictamente separados.

- **SHA-256 de los dos lotes completos (`95` JSONs cada uno):**
  - `tahoe_smiles_canonical_n95_bf16`: `f5e39554dfdb45c81567a048280be3c50a09ea921b75f8b65ea9954017430f40`
  - `tahoe_smiles_canonical_n95_nf4`: `818801cffbf2612e5f1f3674c595436a9edc381501033f654f662e571f2f5659`
- **Consenso de 3 células sobre SMILES canónicos RDKit (`scripts/multicell_consensus_filter.py --dataset tahoe`, `n = 95`):**
  - **`bf16` (`n = 95`, prefijos med `450`, `3c = 303` genes, `1c = 118` genes):**
    - `3c` vs `1c`: **`84.96 %` vs `68.94 %`**, mediana pareada **`+11.08 pp`**, **`69/95`**, Wilcoxon **`p = 6.16 × 10⁻⁹`** (veredicto `FALSA`).
    - `3c` vs `mean-shift`: **`84.96 %` vs `73.42 %`**, mediana pareada **`+5.47 pp`**, **`71/95`**, Wilcoxon **`p = 1.02 × 10⁻⁷`** (pasa de empatar `p = 0.545` en kekulizado a vencer rotundamente al prior).
  - **`NF4` (`n = 95`, prefijos med `400`, `3c = 270` genes, `1c = 146` genes):**
    - `3c` vs `1c`: **`86.14 %` vs `70.97 %`**, mediana pareada **`+11.86 pp`**, **`75/95`**, Wilcoxon **`p = 1.27 × 10⁻¹¹`** (veredicto `FALSA`).
    - `3c` vs `mean-shift`: **`86.14 %` vs `72.22 %`**, mediana pareada **`+6.82 pp`**, **`77/95`**, Wilcoxon **`p = 3.69 × 10⁻¹²`**.
- **Comparación pareada `canonical` vs `original` kekulizado (`scripts/smiles_invariance_control.py compare`, `n = 95`):**
  - **`bf16`:** `3c` sube `72.30 % → 84.96 %` (mediana pareada **`+5.38 pp`**, **`72/95`**, **`p = 4.39 × 10⁻⁷`**); `1c` sube **`+5.49 pp`** (**`p = 1.09 × 10⁻⁶`**).
  - **`NF4`:** `3c` sube `74.70 % → 86.14 %` (mediana pareada **`+7.30 pp`**, **`64/95`**, **`p = 3.48 × 10⁻⁶`**); `1c` sube **`+6.71 pp`** (**`p = 7.00 × 10⁻⁸`**).
- **Calibración pareada `bf16` vs `NF4` sobre `95/95` SMILES canónicos:**
  - `precision_jaccard_paired.py --pair-by cell` (`TOPE = 400`, `n = 95`): `intra_bf16 = 0.6627` (`n = 285`),
    `intra_nf4 = 0.6392` (`n = 285`), **`inter = 0.6139`** (`n = 1,140`; `q = 3.75 × 10⁻⁸` vs `bf16`, `q = 0.0659` NS vs `NF4`).
    La autoconsistencia salta `+0.08` a `+0.12` Jaccard respecto a los SMILES kekulizados (`RISK §27`).
  - Exactitud biológica contra verdad `Tahoe-100M` (`NF4 − bf16`): `1c` empata (`+0.62 pp`, `p = 0.0745`, NS);
    en consenso `3c`, `NF4` mantiene una ligera ventaja (`86.14 %` vs `84.96 %`, **`+1.78 pp`**, `64/95`, **`p = 1.42 × 10⁻⁶`**),
    acompañada explícitamente de una cobertura de consenso ligeramente más conservadora (mediana **`270` genes**
    retenidos en `NF4` vs **`303` genes** en `bf16`, trade-off precisión–cobertura).
- **`q_BH` de esta sección: `RISK §30`.** Los `p` de arriba son crudos; los `q` (familias de `m = 4` por
  precisión más la cruzada de `m = 2`) están en `§30` y ningún veredicto cambia. Los dos valores de
  jaccard (`3.75 × 10⁻⁸` y `0.0659`) **ya son `q`** de su propia familia y no se vuelven a corregir.

---

## 30. Corrección FDR de `§28` y `§29` (hallazgo 7 de la auditoría del PR #126, 2026-12-22)

`§28` y `§29` reportaban `p` crudos sin `q_BH` sobre la familia real de pruebas, mientras que `§23` y
`§24` sí aplican la corrección. Esta sección la aplica, **sin tocar ningún `p` ni ninguna cifra medida de
esas dos secciones**: solo añade el `q` que les faltaba.

Reproducible con `uv run python scripts/fdr_smiles_sections.py` (tabla) o `--json`; los `q` están fijados
en `tests/test_fdr_smiles_sections.py`. La función es la del repositorio, `biolab/analytics.py:bh_fdr`,
contrastada contra `scipy.stats.false_discovery_control` en la auditoría del PR #126 (discrepancia máxima
`5.6e-17` sobre 500 vectores).

**Criterio de familia, fijado antes de calcular:**

1. **Una familia por precisión, para las pruebas que viven dentro de una precisión.** Mezclar `bf16` y
   `NF4` rompe el invariante de `§5.1` y además contaría dos veces la misma hipótesis biológica, inflando
   `m` al doble. Los contrastes **entre** precisiones prueban otra cosa —no cómo se comporta una precisión,
   sino si las dos difieren—, así que forman la quinta familia (`m = 2`), que no es la de `bf16` ni la de
   `NF4`.
2. **La familia la definen las hipótesis distintas, no los `p` impresos.** Dos lecturas del mismo
   contraste (signos y Wilcoxon) cuentan una sola vez.
3. **Los dos jaccard de `§29` quedan fuera:** `precision_jaccard_paired.py` ya los imprime como `q` de su
   propia familia (`3.75 × 10⁻⁸` y `0.0659`). Volver a corregirlos sería corregir dos veces.

| Familia | `m` | Hipótesis | `p` | `q_BH` | α = 0.05 |
|---|---|---|---|---|---|
| `§28` `bf16` | 5 | `3c canonical` vs `original` | `0.0020` | **`0.0100`** | sig. |
| | | `3c canonical` vs `mean-shift` | `0.0098` | **`0.0245`** | sig. |
| | | `1c canonical` vs `original` | `0.6250` | `0.6250` | NS |
| | | `3c randomized` vs `original` | `0.0273` | **`0.0455`** | sig., **dentro por poco** |
| | | `1c randomized` vs `original` | `0.0645` | `0.0806` | NS |
| `§28` `NF4` | 5 | `3c canonical` vs `original` | `0.0020` | **`0.0100`** | sig. |
| | | `3c canonical` vs `mean-shift` | `0.0137` | **`0.0228`** | sig. |
| | | `1c canonical` vs `original` | `0.4922` | `0.4922` | NS |
| | | `3c randomized` vs `original` | `0.0098` | **`0.0228`** | sig. |
| | | `1c randomized` vs `original` | `0.1934` | `0.2418` | NS |
| `§29` `bf16` | 4 | `3c` vs `1c` | `6.16 × 10⁻⁹` | **`2.46 × 10⁻⁸`** | sig. |
| | | `3c` vs `mean-shift` | `1.02 × 10⁻⁷` | **`2.04 × 10⁻⁷`** | sig. |
| | | `3c canonical` vs `original` | `4.39 × 10⁻⁷` | **`5.85 × 10⁻⁷`** | sig. |
| | | `1c canonical` vs `original` | `1.09 × 10⁻⁶` | **`1.09 × 10⁻⁶`** | sig. |
| `§29` `NF4` | 4 | `3c` vs `1c` | `1.27 × 10⁻¹¹` | **`2.54 × 10⁻¹¹`** | sig. |
| | | `3c` vs `mean-shift` | `3.69 × 10⁻¹²` | **`1.48 × 10⁻¹¹`** | sig. |
| | | `3c canonical` vs `original` | `3.48 × 10⁻⁶` | **`3.48 × 10⁻⁶`** | sig. |
| | | `1c canonical` vs `original` | `7.00 × 10⁻⁸` | **`9.33 × 10⁻⁸`** | sig. |
| `§29` cruzada | 2 | `1c` `NF4` vs `bf16` (exactitud) | `0.0745` | `0.0745` | NS |
| | | `3c` `NF4` vs `bf16` (exactitud) | `1.42 × 10⁻⁶` | **`2.84 × 10⁻⁶`** | sig. |

**Conclusión: ningún veredicto de `§28` ni de `§29` cambia.** Las ocho pruebas de `§29` por precisión
siguen significativas por tres a once órdenes de magnitud, y las cuatro `NS` de `§28` lo eran ya antes de
corregir. El único valor que se acerca al umbral es **`§28` `bf16`, `3c randomized` vs `original`:
`q = 0.0455`, dentro por poco**; cualquier lectura que se apoye solo en ese contraste tiene que decirlo.
El brazo homólogo en `NF4` (`q = 0.0228`) es holgado, así que la conclusión conjunta de `§28` —que el
modelo no es invariante a la representación SMILES— no depende de ese valor límite.

---

## 31. Prerregistro: ¿explica el suelo de expresión cero del decoder el fallo de RPE1? (2026-12-22)

**Aprobado por el propietario el 2026-12-22 antes de calcular nada.** Motivado por un comentario público
de un tercero cuyo artículo **no está publicado y no tiene DOI**, así que esa afirmación es `[hipotesis]`,
no es citable y **no entra en el manuscrito**. Lo que sí es nuestro y verificable es el mecanismo: está en
nuestro propio código.

### 31.1 Mecanismo, leído del repositorio

En `biolab/cellgemma.py` (`load_control_cell`) la línea base es

```python
np.maximum(0.0, ctrl_expr + mean_delta_global)
```

y la predicción final es `(baseline + residual) − ctrl_expr` (`scripts/truncation_sweep.py`, `delta_con`).
De ahí se sigue sin suponer nada:

- Donde `ctrl_expr + mean_delta_global < 0`, el `max(0, ·)` **recorta** y el prior global pierde su parte
  negativa **exactamente en los genes de expresión de control baja**.
- Con el recorte activo la predicción queda acotada por abajo en `residual − ctrl_expr`: no se puede
  predecir una bajada mayor que el silenciamiento total, mientras que por arriba no hay tope. El recorte
  es **asimétrico** entre genes al alza y a la baja.
- **RPE1 es una línea sana no tumoral**, con otra distribución basal. Si el mecanismo es real, debería
  recortar más que `k562`, `hepg2` o `tahoe`, y eso explicaría que pierda el criterio primario (`16/39`,
  `−0.0158`, RISK §23).

### 31.2 Qué se mide, y con qué (`scripts/decoder_floor_audit.py`)

**Ningún nivel usa la GPU, ni logits, ni estados ocultos, ni genera nada nuevo.**

- **Nivel A (propiedad del dataset).** Solo `controls_sample.json` y
  `decoders/<dataset>/mean_delta_global.json`. Da `frac_clip` y `frac_neg_prior_clipped` (denominador
  honesto: de las entradas que el prior quiere bajar, cuántas acaban en recorte duro), global y
  restringido al conjunto de consenso. **El nivel A no tiene precisión**, y se declara en el informe en
  vez de inventar un reparto: `ctrl_expr` y `mean_delta_global` son **entradas**, idénticas en `bf16` y en
  `NF4`. La regla de §5.1 se aplica donde hay generación, que es el nivel B.
- **Nivel B (asimetría del error).** Sobre los lotes **ya generados**. Separa la exactitud direccional
  entre los genes que la verdad pone al alza y los que pone a la baja (`asimetria = err_down − err_up`),
  y correlaciona el margen por diana con la fracción de genes recortados dentro del consenso de esa diana.
  **Una precisión por corrida y por informe**; el script se niega a escribir dos precisiones en el mismo
  `--out` y a emitir un veredicto que las mezcle.

### 31.3 Criterios sí/no, fijados ANTES de calcular

| # | Pregunta | **SÍ** | **NO** |
|---|---|---|---|
| 1 | ¿RPE1 recorta más que los demás? | `frac_clip(rpe1)` ≥ **1.5×** el máximo de `k562`/`hepg2`/`tahoe` | ≤ **1.1×** ese máximo |
| 2 | ¿El recorte alcanza la escala descrita? | `frac_neg_prior_clipped` ≥ **0.65** en algún dataset | < 0.65 en los cuatro |
| 3 | ¿El error es asimétrico alza/baja? | `asimetria > 0` y Wilcoxon `q < 0.05` tras BH **dentro de cada precisión** | `q ≥ 0.05`, o signo negativo |
| 4 | ¿El recorte explica las derrotas por diana? | `rho_clip ≤ −0.30` con `p < 0.05` en RPE1 | `|rho_clip| ≤ 0.15`, o `p ≥ 0.05` |
| 5 | ¿Replica en los otros dominios? | mismo signo en **3 de 4** datasets | signos mezclados |

**Zona indeterminada declarada por adelantado:** cualquier valor entre los dos umbrales de una fila se
reporta como **`INDETERMINADO`**, no se redondea hacia el resultado que convenga. Los umbrales viven como
constantes del módulo (`C1_SI`, `C1_NO`, `C2_SI`, `C3_ALPHA`, `C4_SI`, `C4_NO`) y
`tests/test_decoder_floor_audit.py` se pone rojo si alguien los mueve.

**Veredicto conjunto:**

- **`SUELO_EXPLICA_RPE1`** si 1 y 4 dan SÍ.
- **`SUELO_CONTRIBUYE`** si 3 da SÍ pero 1 o 4 dan NO: hay asimetría real, pero no es lo que tumba RPE1.
- **`SUELO_DESCARTADO`** si 1 y 4 dan NO. Entonces el fallo de RPE1 se mantiene como heterogeneidad real
  entre dominios (IC de la tasa de victorias `[0.256, 0.579]`, Fisher contra K562 `p = 0.0131`).

**Qué NO hace este prerregistro.** No corrige el suelo, no toca `delta_con`, no sube `DATASET_VERSION` y
no regenera ningún lote. **Mide.** Si sale `SUELO_EXPLICA_RPE1`, corregirlo cambiaría todas las cifras
publicadas: eso sería otra decisión y otro PR.

### 31.4 Precondición medida antes de aprobar (descriptiva, NO es el criterio 1)

Sobre `shared_data/{hepg2,rpe1}_controls_sample.json`, que son los únicos controles versionados en el
repositorio (`main 63879d4`), con `18 238` genes y 3 células cada uno:

| | `hepg2` | `rpe1` | ratio |
|---|---|---|---|
| mediana de `ctrl_expr` | `0.0000` | `0.0000` | — |
| fracción con `ctrl_expr ≤ 0.1` | `0.8017` | `0.8367` | **1.044** |
| fracción con `ctrl_expr ≤ 0.5` | `0.8156` | `0.8506` | **1.043** |

Dos lecturas, y las dos van escritas aquí antes de ver ningún `frac_clip`:

1. La precondición del mecanismo es **enorme en los dos**: en torno al **80 %** de los genes tienen
   `ctrl_expr` exactamente `0`, así que para cualquiera de ellos con `mean_delta_global < 0` el recorte
   está **garantizado**. Es verosímil que `frac_neg_prior_clipped` sea alta en todos los datasets, lo que
   apuntaría a `SUELO_CONTRIBUYE` antes que a `SUELO_EXPLICA_RPE1`.
2. La diferencia entre RPE1 y HepG2 es de **1.04×**, por **debajo** incluso del umbral de NO del criterio 1
   (`1.1×`). Si el `frac_clip` con el prior sigue a la precondición, el criterio 1 saldrá NO o
   INDETERMINADO.

**Esto no cambia ningún criterio.** Se deja escrito porque medir una precondición y callarla hasta ver si
favorece la hipótesis es justo lo que un prerregistro existe para impedir. Faltan `k562` y `tahoe`, cuyos
controles no están versionados, y falta `mean_delta_global.json` en los cuatro: sin él no se puede
calcular `frac_clip` ni, por tanto, el criterio 1.

### §31.5 — RESULTADO del nivel A (2026-12-22, CPU, cero GPU)

Corrido en la máquina del propietario (`main` = `1f31f88`), cuatro corridas de
`scripts/decoder_floor_audit.py level-a`, una por dataset, exit `0` en las cuatro. Entradas:
`mean_delta_global.json` de cada dataset bajado del hub con `cellgemma.load_hub_json` (sin cargar pesos ni
`torch`), células control de `shared_data/{hepg2,rpe1}_controls_sample.json` y, para `k562` y `tahoe`, del
`controls_sample.json` del hub, que es el único que trae esos dos. Salidas en
`data/reports/_floor_level_a_{k562,hepg2,rpe1,tahoe}.json` (no versionadas: `data/` está en `.gitignore`).

Medianas sobre células (`k562` y `tahoe` tienen 100 células; `hepg2` y `rpe1`, 3):

| dataset | `n_genes` | `n_neg_prior` | `frac_clip` | `frac_neg_prior_clipped` |
|---|---|---|---|---|
| `k562` | `18238` | `4241` | `0.096885623423621` | `0.41664701721292147` |
| `hepg2` | `18238` | `5455` | `0.195964469788354` | `0.6551787351054079` |
| `rpe1` | `18238` | `6328` | `0.2501919070073473` | `0.7210809102402023` |
| `tahoe` | `19720` | `8774` | `0.26303245436105477` | `0.5911784818782767` |

**Criterio 1: `NO`.** `ratio = frac_clip(rpe1) / max(otros) = 0.2502 / 0.2630 =` **`0.9511826501223999`**, por
debajo del umbral de NO (`C1_NO = 1.1`). RPE1 no recorta más que todos los demás.

**Criterio 2: `SI`.** El máximo de `frac_neg_prior_clipped` es `rpe1` con `0.7211`, por encima de
`C2_SI = 0.65`. Pero `hepg2` también lo cruza (`0.6552`): el fenómeno es grande y **no es específico de
RPE1**. Cae dentro del rango `65–91 %` de la afirmación externa que motivó este prerregistro.

**Objeción de comparabilidad de paneles, y por qué no cambia el criterio.** `tahoe` tiene `19720` genes
frente a los `18238` de los otros tres, otro panel y otra escala (`p90` de `ctrl_expr` `0.198` frente a
`0.63–0.77`; `frac ≤ 0.5` de `0.979`), así que su `frac_clip` alto sale de que casi toda la masa está
pegada a cero y no de un prior más negativo. La objeción es correcta, pero **corregirla no salva la
hipótesis**: restringido a los tres datasets que comparten el panel de `18238` genes, el ratio
`rpe1 / hepg2` es **`1.2767207610520424`**, que cae en la zona de indeterminación prerregistrada
(`1.1 < ratio < 1.5`). Con `tahoe` dentro sale `NO`; con `tahoe` fuera sale `INDETERMINADO`; **por ningún
camino sale `SI`**. El criterio se deja como estaba: cambiar el denominador después de ver los datos sería
post-hoc (`§6.4`) y además no cambiaría la dirección de la respuesta.

**Señal real, pero pequeña**, en los tres datasets del mismo panel: el orden es el que predice el mecanismo
(`rpe1 0.2502 > hepg2 0.1960 > k562 0.0969`; `rpe1/k562 = 2.5823429541595924`), y las tres células de
`rpe1` recortan más que las tres de `hepg2` sin solape (mínimo de `rpe1` `0.2080` contra máximo de `hepg2`
`0.2067`). Con `3` contra `3` el `p` bilateral mínimo posible de un Mann-Whitney es `0.10`, así que esa
separación **no puede ser significativa por construcción** y se reporta como observación, no como prueba.

**Corrección de la precondición de `§31.4`:** allí se escribió, antes de medir, que el ratio `rpe1/hepg2`
sería `1.044` a partir de la fracción de genes con `ctrl_expr` casi cero. El `frac_clip` real da `1.277`.
La precondición era un proxy flojo y **subestimaba** el efecto; la lectura cualitativa (`SUELO_CONTRIBUYE`
antes que `SUELO_EXPLICA_RPE1`) sí se sostiene.

**Estado del veredicto conjunto: pendiente.** `overall_verdict` necesita los criterios 3 y 4, que son el
nivel B sobre los lotes ya generados. Con el nivel A solo, `SUELO_EXPLICA_RPE1` queda **descartado** (exige
`C1 = SI`), y lo compatible con lo medido es `SUELO_CONTRIBUYE`.

### §31.6 — RESULTADO del nivel B y VEREDICTO CONJUNTO (2026-12-22, CPU, cero GPU)

**Procedencia, declarada antes que los números.** `k562` en `NF4` se corrió en la máquina del propietario
sobre el clon `D:\AI\stuffforai\cellular_study_v1`. `hepg2`, `rpe1`, `tahoe` y `k562` en `bf16` se corrieron
en el entorno de Antigravity, sobre su propio clon y su propio `scratch`. **Las dos corridas declaran el mismo
commit**, `main` = `1f31f88a874851f5a418bceb789d406cf5cc79b8`, que es el mismo verificado para el nivel A.

`SHA-256` de los ficheros de verdad, aportados por la corrida externa:

| fichero | `SHA-256` |
|---|---|
| `nadig24_hepg2_preprocessed.h5ad` | `402fa3df07e572d546d3174b4e711382bc316ead988420d6b5f4a5b855b0d2bf` |
| `replogle22_rpe1_preprocessed.h5ad` | `e0f901b19e6d556b54166db3a3772d7f303699315027d0e15bfacf2b48f8c6cd` |
| `K562_gwps_raw_bulk_01.h5ad` | `7cec96b3b76169abbf6b6ab9d10bf00d71d942d89e63292351f745e130b154db` |
| `tahoe_a549_5uM_truth.parquet` | `da5dda39db3b66fe6123c64da243f98e1e3816949904131b0761b4400fe0f35d` |

**Ese commit queda VERIFICADO contra el repositorio, no aceptado de palabra:** `1f31f88a8748…` es la punta
de `main` tras mergear el PR #133, es ancestro de `main`, y su árbol contiene `scripts/decoder_floor_audit.py`
(entró en el PR #131). O sea que la corrida externa **no se hizo con código suelto ni con una rama propia**,
sino con un commit publicado de `main`, y cualquiera puede repetirla desde ahí: es una **corrida externa
reproducible**, no una cifra huérfana.

**Lo que sigue sin fijar es el entorno.** Los `SHA-256` son autorreportados y tres de los cuatro ficheros no
están en el disco del propietario (solo `K562_gwps_raw_bulk_01.h5ad` lo está), así que nadie los ha
recalculado de forma independiente: fijan la procedencia para que una corrida futura compruebe si usó los
mismos ficheros, que es para lo que sirve un hash, pero no son una verificación. Y la corrida salió del
`.venv` de ese entorno, **no de `uv.lock`**, así que no hay garantía de que las versiones de `numpy`, `scipy`,
`anndata` y `h5py` coincidan con las del lock.

**Ese contraste ya está hecho, y sale limpio.** La revisión independiente de este PR comparó las versiones
aportadas por la corrida externa contra las que resuelve `uv.lock`, y **las seis coinciden**:

| paquete | corrida externa | `uv.lock` |
|---|---|---|
| `numpy` | `2.5.5` | `2.5.5` |
| `scipy` | `1.18.1` | `1.18.1` |
| `anndata` | `0.13.5` | `0.13.5` |
| `h5py` | `3.16.0` | `3.16.0` |
| `pandas` | `3.1.2` | `3.1.2` |
| `pyarrow` | `26.0.1` | `26.0.1` |

y su `python 3.12.16` cae dentro de `requires-python = ">=3.12,<3.14"` (`pyproject.toml`). O sea que la
corrida salió de un `.venv`, pero ese `.venv` tenía las versiones del lock: **la corrida es reproducible desde
`uv.lock`**. Lo único que sigue siendo autorreportado son los `SHA-256`.

**Dato de contrato:** los dos primeros intentos sobre `hepg2` y `rpe1` **fallaron** hasta añadir
`--pseudobulk mean_of_log`, que es el operador nativo de esos `.h5ad` de célula única y cambia la verdad
contra la que se mide (asimetría de construcción declarada en `§22`), así que la bandera forma parte del
número. **En `k562` esa misma bandera no tiene efecto**, y conviene dejarlo escrito para que nadie le atribuya
una diferencia: `read_truth` despacha por estructura y, para el pseudobulk de `k562`, pasa a `read_bulk_truth`,
que solo acepta `depth` y `core_control_only` (`biolab/truth_bulk.py`). El `pseudobulk` se descarta ahí.

**Una familia por precisión** (`RISK §5.1`, el mismo criterio de `§30`). La corrida externa calculó un único
BH sobre los cuatro dominios **mezclando `bf16` y `NF4`**; esa `q` no es comparable con nada publicado en
`RISK` y se descarta. Lo que sigue recalcula la corrección con la `bh_fdr` del repositorio, separada.
**Corrección registrada, no borrada:** quien hizo esa corrida la reconoció sin discutirla en cuanto se le
señaló, y queda escrita aquí porque un error corregido a la primera es parte del historial del dato, no algo
que se tape.

Los números de las dos tablas siguientes se han recalculado de forma independiente con la `bh_fdr` y las
funciones de veredicto del propio repositorio (`verdict_c1` a `verdict_c5`, `overall_verdict`), partiendo de
los `p` crudos y las medianas reportadas: `C1 NO` (`ratio 0.9511826501223999`), `C2 SI`, `C3 NO`, `C4 NO`,
`C5 SI` y `SUELO_DESCARTADO`, idénticos a lo que se afirma abajo.

**Familia `NF4` (`m = 4`):**

| dataset | `n` dianas | asimetría mediana (`err_down − err_up`) | Wilcoxon `p` crudo | `q_BH` | `rho` recorte vs margen | `p` del `rho` |
|---|---|---|---|---|---|---|
| `k562` | `61` | **`+0.2324`** | `3.711019274862948e-09` | **`7.422038549725896e-09`** | `+0.4953725832918428` | `4.93e-05` |
| `tahoe` | `95` | **`+0.0950`** | `1.3150436508312631e-09` | **`5.260174603325052e-09`** | `+0.1454` | `0.1598` |
| `hepg2` | `35` | `+0.0168` | `0.34285025869030505` | `0.4571336782537401` | `+0.4648` | `0.0049` |
| `rpe1` | `39` | `+0.0014` | `0.9050843829900259` | `0.9050843829900259` | `+0.0289` | `0.8614` |

**`bf16`: un solo dominio, `k562`.** Asimetría mediana `+0.5572`, Wilcoxon `p = 3.938594242414162e-13`,
`rho = +0.5981`. **No se corrige por FDR**: una familia de una prueba no se corrige, y el `p` va declarado
como crudo. El resto de dominios en `bf16` no se corrió.

**La magnitud de la asimetría no es estable entre precisiones.** El mismo dataset, `k562`, da `+0.5572` en
`bf16` y `+0.2324` en `NF4`, **2.4 veces más**. Son dos lotes distintos y la comparación entre precisiones no
está en el contrato de este prerregistro, así que **no se lee como efecto de la cuantización**; se declara
porque acota cuánto puede afirmarse sobre la asimetría en términos absolutos.

El `p` del Spearman no lo guarda `level-b` (solo `rho` y `n`): se calcula aparte con la aproximación `t`
(`df = n − 2`) y se reporta como tal. **Hueco del arnés anotado:** `verdict_c4` exige ese `p` por `--p-rho`,
así que el informe de nivel B debería guardarlo. No se cambia aquí para no tocar el arnés después de ver los
datos.

**Los cinco criterios, con los umbrales fijados antes de calcular** (nivel B leído en la familia `NF4`, que
es la única completa en los cuatro dominios):

| criterio | veredicto | número |
|---|---|---|
| C1 — RPE1 recorta más que los demás | **`NO`** | ratio `0.9512` (`< 1.1`) |
| C2 — el recorte alcanza la escala descrita | **`SI`** | máx. `0.7211` en `rpe1` (`≥ 0.65`) |
| C3 — el error es asimétrico en RPE1, en el signo previsto | **`NO`** | mediana `+0.0014`, `q = 0.9051` |
| C4 — el recorte explica las derrotas por diana en RPE1 | **`NO`** | `rho = +0.0289`, `p = 0.8614` |
| C5 — el signo se replica en 3 de 4 dominios | `SI` | `4/4` positivos, **dos de ellos ≈ 0** |

**VEREDICTO CONJUNTO: `SUELO_DESCARTADO`** (`overall_verdict("NO", "NO", "NO")`). El suelo de expresión cero
del decoder **no explica el fallo de RPE1**.

**C5 se cumple por la letra de la regla y hay que leerlo con cuidado.** Los cuatro signos son positivos, pero
solo dos sobreviven a la corrección (`k562` `q = 7.42e-9` y `tahoe` `q = 5.26e-9`); `hepg2` (`q = 0.457`) y
`rpe1` (`q = 0.905`) no se distinguen de cero. El signo se replica porque dos dominios tienen asimetría real y
los otros dos son ruido alrededor de cero, no porque el fenómeno se repita en los cuatro.

**Lo que sí queda medido, y es un hallazgo propio:** la asimetría direccional es grande **en los dos dominios
donde el modelo rinde** (`k562` `+0.2324`, `tahoe` `+0.0950`, los dos con `q < 1e-8`) y **ausente en los dos
donde no** (`hepg2` `+0.0168`, `rpe1` `+0.0014`). Y el `rho` entre recorte y margen sale **positivo en los
cuatro dominios** (`+0.4954`, `+0.1454`, `+0.4648`, `+0.0289`), es decir del signo contrario al que predice el
mecanismo: las dianas con más genes recortados son las que mejor le salen al modelo, no las peores. El suelo
es real y universal (`C2 = SI`), pero no es la palanca del fallo de RPE1, y la hipótesis externa que motivó
este prerregistro queda **falsada en nuestros datos**.

## 32. Prerregistro: ¿el filtro de consenso enriquece el conjunto invariante a la entrada? (2026-12-22)

**Aprobado por el propietario el 2026-12-22 antes de calcular nada** («aprobado sigue con lo necesario»).
Script: `scripts/invariant_echo_audit.py`. Tests de los umbrales: `tests/test_invariant_echo_audit.py`.

**Esto NO es §31, y la diferencia importa.** El suelo del decoder (§31) es un recorte a cero,
`max(0, ctrl_expr + mean_delta_global)`, que castiga a los genes de expresión basal baja y pone en duda el
**fallo de RPE1**. El eco invariante (esta sección) es un **conjunto fijo de genes** que el modelo nombra
casi con independencia de la entrada y que, por aparecer en las listas de las tres células control,
**sobrevive por construcción a la intersección**: pone en duda la **ganancia del filtro de consenso**
(`+5.22 pp` en K562, RISK §18; `+9.41 pp` en Tahoe `NF4`, RISK §24). Son dos hipótesis distintas y ninguna
condiciona a la otra. Lo que en el hilo se llamó «nivel C» de §31 **no existe**: §31 define A y B.

### 32.1 La hipótesis ajena, y la parte que es nuestra

Dong et al. (`10.64898/2026.12.07.771870`, 9-dic-2026, abstract verificado contra la API de bioRxiv) miden
sobre el brazo químico de CellGemma que una **mediana del 58 %** de cada conjunto predicho a la baja —y el
**76 %** bajo un segundo decoder— pertenece a un **grupo fijo de 1.000 genes** que el decoder predice que
bajan sea cual sea la entrada, contra un azar del **5,1 %**; y que lo que parecía conocimiento se disuelve
al cambiar de decoder. Eso es `[hipotesis]` sobre código ajeno. Lo que se mide aquí es nuestro: nuestras
listas, nuestra verdad, nuestros lotes.

Dos lecturas enfrentadas de `+5.22 pp` y `+9.41 pp`, y esta sección existe para separarlas:

- **H0 (la nuestra, §18/§22):** el filtro cancela ruido de muestreo a `T = 0.7`.
- **H1 (la de Dong aplicada a nosotros):** el filtro enriquece el conjunto invariante a la entrada y la
  ganancia es un eco, no una cancelación.

A favor de H0 juega §20: donde el modelo **contradice** al prior acierta el `73.21 %` (`36/56`,
`q = 0.0033`). Un eco del **prior** no explica eso; un eco del **decoder** podría, porque el conjunto
invariante no tiene por qué coincidir con el prior. De ahí el criterio 4.

### 32.2 Qué se mide, y con qué

**Cero GPU:** ni logits, ni estados ocultos, ni generación nueva. Se reutilizan los prefijos ya guardados y
el decoder, que es un MLP de CPU. **Una precisión por corrida y por informe (§5.1):** el script se niega a
mezclar `bf16` y `NF4` en el mismo `--out`, y `veredicto` falla si los informes no son de la misma precisión.

**Estimación fuera de muestra, para evitar la circularidad.** Estimar `INV` en los mismos lotes que luego se
puntúan garantiza el resultado que uno quiera. Por eso:

1. Las dianas se parten en dos mitades por **hash del nombre** (`half_of`, sal `biolab-eco-invariante-v1`,
   misma idea que `dataset.assign_split`: invariante al orden).
2. `INV` se estima **solo en una mitad**: genes nombrados con el **mismo signo** en ≥ `F_INV = 0.90` de las
   dianas de esa mitad (variante `umbral`), o el **top-1.000 por frecuencia entre dianas** (variante `top`,
   homóloga del grupo fijo de Dong).
3. Todas las métricas se calculan **en la otra mitad**, y luego se intercambian. Se reporta la mediana de
   las dos direcciones, el **p menos favorable** de las dos, y si los signos discrepan entre mitades.
4. **Denominador honesto:** junto a cada fracción va el azar `|INV| / |genes nombrables|` del dominio.
5. El denominador de `INV` es el **número de dianas de la mitad de estimación**, no el número de dianas en
   que el gen aparece: la afirmación es «sale pase lo que pase con la entrada», no «tiene signo estable
   cuando sale».

Métricas por diana: `frac_inv_c3` y `frac_inv_c1`, `acc` del brazo de consenso y del de una célula con y
sin `INV`, `gain_sin_inv`, `flip_precision` sin `INV` sobre el consenso y sobre el `top50_named`, y
`n_c3_sin_inv`. Estadística del repositorio: Wilcoxon pareado, BH sobre la familia real de este informe
(cuatro pruebas), medianas e IQR, y `None` donde no hay dato.

### 32.3 Criterios sí/no, fijados ANTES de calcular

| # | Pregunta | **SÍ** | **NO** |
|---|---|---|---|
| 1 | ¿El filtro enriquece el conjunto invariante? | **SUSPENDIDO como puerta el 2026-12-22, ver §32.5.** Se reporta descriptivo, con su nivel de azar | — |
| 2 | ¿Sobrevive la ganancia al excluirlo? | `gain_sin_inv` ≥ **2/3** de la **ganancia medida en la misma mitad** (no el `+5.22`/`+9.41` de §18/§24, que son sobre todas las dianas) **y** `q < 0.05` | ≤ **1/3** de esa misma ganancia, o `q ≥ 0.05` |
| 3 | ¿Replica entre dominios? | mismo lado del criterio 2 en **3 de 4** (`k562`, `hepg2`, `rpe1`, `tahoe`) | lados mezclados |
| 4 | ¿Aguanta la señal específica del modelo? | `flip_precision` sin `INV` ≥ **0.65** con `q < 0.05` | < **0.55**, o `q ≥ 0.05` |
| 5 | ¿Queda lista suficiente para juzgar? | mediana `n_c3_sin_inv` ≥ **30** genes | < **15** → el criterio 2 sale **`NO_EVALUABLE`** |

**Zona indeterminada declarada por adelantado:** cualquier valor entre los dos umbrales de una fila se
reporta como `INDETERMINADO` y no se redondea hacia lo que convenga. Los umbrales viven como constantes del
módulo (`C2_FRAC_SI`, `C2_FRAC_NO`, `C4_SI`, `C4_NO`, `C5_MIN`, `C5_NO_EVAL`; el criterio 1 ya no lleva umbral, §32.5) y
`tests/test_invariant_echo_audit.py` se pone rojo si alguien las mueve.

**Veredicto conjunto:**

- **`CONSENSO_ES_ECO`** — criterio 2 NO. La ganancia del filtro es, en lo esencial,
  enriquecimiento del conjunto invariante. **Entonces cambia el titular del preprint:** §3.3 y §3.9 se
  reescriben y el abstract deja de poder decir que el filtro separa señal de ruido.
- **`CONSENSO_PARCIALMENTE_ECO`** — criterio 2 INDETERMINADO. Se publica con la
  fracción invariante declarada por dominio y con la ganancia excluyéndola **al lado** de la original,
  nunca solo la original.
- **`CONSENSO_INDEPENDIENTE`** — criterio 2 SÍ. La ganancia sobrevive a excluir `INV` y la objeción no
  aplica a nuestro diseño: una línea en el manuscrito, con cita, y se acabó.
- **`INDETERMINADO_LISTA_CORTA`** — criterio 5 por debajo de `C5_NO_EVAL`. **No es exculpación:** la
  evidencia más fuerte de eco es justo la que acorta la lista, porque al excluir `INV` el brazo de consenso
  se queda sin genes que puntuar. Umbral de longitud **declarado por dominio antes de correr**: el candidato
  a no llegar es **Tahoe**, cuyos fármacos dan listas de ~100 genes (memoria del 15-dic), frente a las
  medianas de 125 (K562), 321 (RPE1) y 275 (HepG2). Si un dominio no llega, se reporta `NO_EVALUABLE` para
  ese dominio, se da el descenso de la ganancia como dato bruto sin veredicto, y **no** se promedia con los
  dominios que sí llegan.

El criterio 4 no decide por sí solo: matiza. Si sale SÍ junto con `CONSENSO_ES_ECO`, la lectura es que el
filtro es mal instrumento pero la señal de las inversiones de signo (§20) es real, y pasa a ser el resultado
portante del manuscrito en lugar del filtro.

### 32.4 Qué NO hace este prerregistro

No corrige nada, no toca `biolab/cellgemma.py` ni `delta_con`, no sube `DATASET_VERSION`, no regenera ningún
lote y no usa GPU. **Mide.** Si sale `CONSENSO_ES_ECO`, corregir el diseño sería otra decisión y otro PR.
Ninguna cifra del manuscrito se toca hasta que haya veredicto.

### 32.5 Enmienda del criterio 1 (2026-12-22, ANTES de calcular nada sobre datos reales)

**Qué pasó, en orden, y por qué consta aquí.** El criterio 1 se escribió como mediana de
`frac_inv_c3 − frac_inv_c1`. Releyendo el propio código antes de correr nada se vio que ese contraste está
sesgado por construcción: el brazo de consenso, el brazo `c1` y el propio `INV` se definen **todos** por
frecuencia de nombrado, así que el criterio no separa «invariante a la entrada» de «nombrado a menudo» y
tiende a salir SÍ aunque la hipótesis sea falsa. La revisión independiente lo **midió** sobre el head
`f487696`: en un mundo sintético donde nada depende de la entrada, el criterio 1 sale SÍ en **27 de 27**
escenarios (2.000 / 8.000 / 18.238 genes nombrables × 20 / 40 / 95 dianas × tres formas de propensión), con
medianas entre **+0.6024** y **+0.8335** contra el umbral de NO que entonces tenía, `+0.05`. El propietario aprobó la
enmienda el 2026-12-22 («enmienda el criterio 1»).

**Qué se permuta en el nulo, y qué queda fijo** (para poder auditarlo sin leer el código). Se permutan **las
etiquetas de célula entre las réplicas de una misma diana**. Queda fijo: la lista de genes de cada réplica,
entera e intacta; cuántas réplicas hay; cuántas réplicas lleva cada célula; y por tanto **en cuántas
réplicas aparece cada gen**. Lo único que se destruye es que dos réplicas compartan célula. 200
permutaciones, semilla `20261222` mezclada con el nombre de la diana (el resultado no depende del orden de
recorrido).

**Por qué el criterio 1 deja de ser puerta: el techo es COMBINATORIO, no empírico.** El nulo permuta **etiquetas de célula**, y `c0`, `c1` y `c2` son controles
concretos, no intercambiables, así que el número de repartos que le corresponde es
`6! / (2! · 2! · 2!) = `**`90`**: las 6 ranuras de réplica entre tres células distinguibles, dos en cada una.
Los repartos **sin etiquetar** —las particiones de las 6 réplicas en tres parejas— son **15**, y los
etiquetados son `15 × 3! = 90`. La probabilidad es **invariante al etiquetado**: cada partición sin etiquetar
da `3!` etiquetadas y las seis coinciden en si el gen toca las tres parejas, así que sale la misma por
cualquiera de los dos caminos, y el test la **deriva** por los dos en vez de copiarla. Contadas exactamente, no estimadas, la
probabilidad de que un gen presente en `k` réplicas caiga en el brazo de
consenso bajo una permutación de etiquetas es `0, 0, 0, 2/5, 4/5, 1, 1` para `k = 0 … 6`
(`P_BRAZO_POR_K` en `scripts/invariant_echo_audit.py`, congelado por
`test_el_techo_del_criterio_1_es_combinatorio_no_empirico`, que las recuenta por los dos caminos). Se
comprueban también a mano, sin enumerar: con `k = 3`, de las `C(6,3) = 20` formas de elegir qué tres réplicas
nombran el gen, las que tocan las tres parejas son `2 · 2 · 2 = 8`, y `8/20 = 0.40`; con `k = 4`, de las
`C(6,4) = 15` hay 3 que dejan una pareja entera vacía, y `12/15 = 0.80`. **A partir de `k = 5` vale 1**: el gen está en
el brazo bajo todas las permutaciones, así que su aporte al exceso sobre el nulo es **idénticamente cero por
aritmética**. Y el eco que describen Dong et al. es por definición `k = 6`. El estadístico solo tiene margen
en `k = 3` y `k = 4`, que es justo donde el eco no vive. Por eso el criterio 1 **no lleva umbrales**: los
`C1_SI`/`C1_NO` que tuvo brevemente eran inalcanzables por construcción y dejarlos invitaría a leer más
tarde que el criterio «falló empíricamente», cuando su techo es aritmético.

**El barrido de `calibracion` NO prueba esto, y consta para que nadie lo cite como prueba.**
`escenario_sintetico` planta el eco metiendo cada gen en cada réplica de forma independiente con
probabilidad `eco_prob`, y eso es exactamente intercambiable entre réplicas: el valor observado es un sorteo
del **propio** nulo, así que el exceso sale cero funcione o no el estadístico. El generador es inerte, no el
estadístico. Medido por la revisión independiente con las mismas réplicas **colocadas para cubrir las tres
células** (concordancia real entre células, que es el eje que importa): el exceso sube a **+0.585 en `k = 3`
y +0.155 en `k = 4`**, y sigue siendo **cero en `k ≥ 5`** en los dos modos. Las variantes `--eco-prob` 0.8 y
0.5 bajan el recuento de réplicas, no la concordancia entre células, así que en ese eje siguen siendo todo o
nada. El barrido sirve, pues, para calibrar estadísticos que no permutan; para el criterio 1 la
justificación es la combinatoria de arriba.

**Segunda alternativa medida, y tampoco sirve como puerta.** Antes de dar el criterio por imposible se midió
un contraste que no compara brazos: para cada gen, su patrón de presencia entre dianas contra un nulo
**binomial con su propia tasa marginal** estimada fuera de muestra (`dispersion_por_gen` y
`invariant_set_dispersion`, que quedan en el script como **descriptivos**). Un gen cuya presencia depende de
la entrada queda sobredispersado (`phi >> 1`); uno que el decoder emite pase lo que pase queda en `phi ~ 0`.
Discrimina bien en tasas medias —medido aquí: un gen de firma presente en **6 de 6** réplicas de **su** diana
y ausente fuera da `phi = 2.08`, `p = 0.108`, y **no** entra en `INV`, que es exactamente separar «nombrado a
menudo» de «invariante a la entrada»—, y la revisión independiente lo midió entre 0.2 y 0.8 de tasa con
**89-100 % de aciertos y 5-13 % de falsos positivos**. Pero **se derrumba justo en el techo, que es donde
vive el eco**: a tasa 0.95 queda en **56 % de potencia con 22 % de falsos positivos** y a 0.98 en **26 %
contra 23 %**, indistinguible, porque un gen que sale siempre no tiene varianza que repartir; además el
nominal del 5 % no se sostiene en los extremos estimando la marginal en una mitad finita. Solo sería puerta
restringiéndolo de antemano a una **banda de tasa declarada**, y entonces respondería a una pregunta más
estrecha que la de §32.

**Conclusión, y es la que importa:** el contraste crudo dice SÍ aunque la hipótesis sea falsa; el nulo
permutado no puede moverse donde el eco vive; y el contraste binomial pierde potencia precisamente ahí. El
criterio 1 no se arregla moviendo umbrales, y queda **suspendido como puerta** y medido contra **dos**
alternativas, no una. Pasa a reportarse como **descriptivo**: `frac_inv_c3`, `frac_inv_c1`, el exceso sobre
el nulo y, siempre al lado, el azar `|INV| / |genes nombrables|`. El veredicto descansa en el **criterio 2**,
que la revisión independiente midió **específico** (con ganancia genuina y sin eco, `gain_sin_inv / gain`
sale 1.42–1.63: excluir `INV` incluso sube la ganancia, porque esos genes son relleno neutro en los dos
brazos) y **sensible** (con un grupo fijo que explica toda la ganancia, `INV` capturó el 100 % del grupo
plantado y el cociente se hundió a 0.023). Los criterios 3, 4 y 5 siguen como estaban.

**Umbral de longitud POR DOMINIO, declarado antes de correr y con su procedencia.** El mínimo por diana
sigue siendo `C5_NO_EVAL = 15` genes retenidos y la mediana exigida `C5_MIN = 30`. Se añade una regla de
dominio: **si más de un tercio de las dianas de un dominio quedan por debajo de 15 genes retenidos, el
criterio 2 de ese dominio sale `NO_EVALUABLE`** (`C5_FRAC_DOMINIO = 1/3`), su descenso de ganancia se
reporta como dato bruto sin veredicto y **no** se promedia con los dominios que sí llegan. La procedencia de
ese número, porque no se puede derivar del lote: en Tahoe las listas van de **100 a 750 genes** con masa
350-550 y una de Acetazolamide con **100** (bitácora del 15-dic); el filtro de consenso retiene en K562 una
mediana de **125 de 302** (limitación 2 del manuscrito), o sea ~41 %, así que un fármaco de 100 genes deja
un brazo de consenso de ~40 y, tras excluir `INV`, puede caer por debajo de 15. **Tahoe es el candidato a no
llegar; K562, HepG2 y RPE1, con medianas de 125, 321 y 275 genes, no lo son.** Queda fijado aquí antes de
ver ninguna longitud real del lote, que es la única ventana en que fijarlo significa algo.

**Transparencia de cobertura en el criterio 2.** Excluir `INV` no quita el mismo número de genes a los dos
brazos, así que el informe resume `n_c3_sin_inv` **y** `n_c1_sin_inv`, y ningún `gain_sin_inv` se lee sin
esos dos conteos delante.

**Limitación del criterio 4, declarada.** La precisión de inversiones se resume como **mediana por diana**,
sin pesar por inversiones por diana, así que una diana con 2 inversiones pesa igual que una con 40. Es la
limitación 8 del manuscrito otra vez. El informe da al lado la versión agrupada
(`flip_pooled_c3_sin_inv`, todas las inversiones en un solo denominador), y el criterio sigue usando la
mediana, que es lo prerregistrado.

### 32.6 Lo que todavía no ha ejercitado nadie, y de qué está a la espera

**Qué está en el disco y qué no, separando lo que bloquea de lo que no.** Corrección de una nota anterior
de esta misma sección, que miraba solo `data/`: los lotes **sí** están, en `runs/`. Medido en la máquina del
propietario el 2026-12-22: `holdout_k562_cellidx_nf4` (61), `holdout_hepg2_cellidx_nf4` (35),
`holdout_rpe1_cellidx_nf4` (39), `holdout_tahoe_a549_cellidx_nf4` (95),
`holdout_tahoe_a549_cell0_m6_nf4` (95), `tahoe_smiles_canonical_n10_bf16` (10),
`tahoe_smiles_randomized_n10_bf16` (10), `centinela_nf4` (1), `informes_nf4` (2), `smiles_panel_n10` (3).
Los dos de Tahoe son los **brazos 3×2 y 1×6 del control de §25**, no dos lotes intercambiables: no van en el
mismo informe. Y el brazo **1×6 no se audita en §32** en absoluto: es una sola célula con seis réplicas, así
que no existe el consenso de tres células cuyo enriquecimiento mide este prerregistro. De verdad solo está
`K562_gwps_raw_bulk_01.h5ad`; el barrido cubrió el disco entero y **no
hay `.h5ad` de HepG2 ni de RPE1**.

De ahí, qué se puede correr hoy y qué no:

- **El criterio 1 descriptivo y el conjunto `INV` solo cuentan presencia de genes entre réplicas, así que no
  necesitan verdad: se pueden correr ya en los cuatro dominios.**
- **El criterio 2 compara acierto direccional con y sin `INV`, así que necesita verdad.** En el disco del
  propietario eso deja solo K562 y lo que Tahoe use como verdad; pero las verdades de HepG2 y RPE1 **sí
  existen** en el `scratch/` del otro agente, y son **las mismas con las que se corrió §31**, así que el
  criterio 2 es calculable en los **cuatro** dominios y el criterio 3 (réplica entre dominios) puede
  cerrarse. Lo que está bloqueado, dicho con todas las letras, es la **reproducción local** desde el disco
  del propietario, **no la medición**. **Tres** condiciones para que esa vuelta valga lo mismo que la de
  §31, y sin ellas el resultado no entra aquí:
  1. Se corre con el script versionado **desde un commit publicado** y se registra el `git rev-parse HEAD`,
     como se hizo con §31 desde `1f31f88`. Con commit es reproducible; sin commit no lo es.
  2. Se comprueba que los SHA-256 de los dos `.h5ad` coinciden con los de la tabla de §31.6
     (`nadig24_hepg2_preprocessed.h5ad` → `402fa3df…b0d2bf`, `replogle22_rpe1_preprocessed.h5ad` →
     `e0f901b1…f8c6cd`) **antes** de usarlos. Si no coinciden es otra verdad y no se mezcla con §31, por
     igual que se llame el fichero.
  3. **Un informe por precisión**, nunca `bf16` y `NF4` en el mismo `--out` (`RISK §5.1`). Consta aquí y no
     solo en §32.2 porque es justo donde se coló el error en §31: la corrida externa calculó un solo BH
     mezclando precisiones y hubo que rehacerlo. Una condición que no está donde se lee antes de lanzar no
     existe.
- El lote viejo `holdout_k562_efecto25` es de otro contrato y por §4w no se mezcla con ninguno de estos.

`delta_con` pasa por el `ExpressionDecoder` y necesita `torch`, que no está ni en este contenedor ni en la
CI. Los tests cubren las funciones puras; **el camino real del decoder en este script no lo ha ejercitado
nadie**, así que la primera corrida real es también su primera prueba. Sin `torch` el script **falla
ruidosamente** (`EXIT_ENV`) y no hay surrogate ni camino alternativo, por la regla cero.

Un apunte de redacción de §32.2, corregido aquí: `assert_homogeneous` vigila que **el lote** (`--run-dir`)
sea de una sola precisión. Para que la promesa del informe sea literal, el script además **se niega a
sobrescribir un `--out` que ya contenga un informe de otra precisión**.

### 32.7 Defecto del criterio 2, encontrado DESPUÉS de ver la primera corrida (2026-12-22/23)

**Esto es lo que un prerregistro existe para hacer incómodo, así que va escrito con fecha, con lo que
cambia y con lo que no.** La primera corrida de `audit` en los cuatro dominios (hecha por el otro agente
sobre `main` = `43d3317`, una precisión por informe, ficheros de verdad verificados por SHA-256) devolvió
`CONSENSO_INDEPENDIENTE` en `k562` (`bf16`) y `tahoe` (`NF4`), y `CONSENSO_ES_ECO` en `hepg2` (`NF4`) y
`rpe1` (`NF4`). **Las dos filas de eco se contradicen a sí mismas**, y por eso se miró el código en vez de
publicarlas:

| Dominio | Mitad | `\|INV\|` | Ganancia → sin `INV` | Veredicto que salió |
|---|---|---:|---|---|
| `hepg2` | `0→1` | 30 | `+0.0897` → **`+0.0939`** (sube) | `NO` |
| `hepg2` | `1→0` | 4 | `+0.0059` → **`+0.0064`** (sube) | `NO` |
| `rpe1` | `0→1` | 28 | `+0.0229` → `+0.0222` | `NO` |
| `rpe1` | `1→0` | **0** | `+0.0862` → **`+0.0862`** (idéntica) | `NO` |

Un veredicto de «la ganancia es un eco» **quitando cero genes** es lógicamente imposible, y que la ganancia
**suba** al excluir `INV` es lo contrario de un eco.

**Causa, reproducida:** `verdict_c2` tenía `q >= ALFA` en la rama del `NO`, así que **la falta de
significación contaba como prueba de eco**. Con `n = 35` y `n = 39` partidos en mitades no hay potencia para
nada, de modo que la etiqueta no decía «esto es un eco», decía «esta mitad no tenía ganancia que defender».
Es la misma falacia que ya se corrigió en §3.10 del manuscrito: ausencia de evidencia leída como evidencia de
ausencia. El criterio ya se protegía con `gain_original <= 0`; le faltaba protegerse del caso «positiva pero
indistinguible de cero».

**Segundo defecto, del PR 137:** ese PR añadió `q_bh_activas`, la corrección de FDR sobre las **tres pruebas
activas**, excluyendo el `p_exceso_frac_inv` del criterio 1 suspendido, **pero no la conectó**: los criterios
2 y 4 seguían leyendo `qs`, la familia de cuatro. Un test que ya no decide nada inflaba la `q` de los que sí
deciden, y siempre en la dirección del `NO`. Corregir sobre la familia real de pruebas es la regla del
proyecto (§5 y §30), así que esto es aplicar lo que ya estaba escrito, no cambiar un criterio.

**Qué se cambia, exactamente:**

1. Solo el **cociente** puede decir `NO`. Que la ganancia sobreviva en tamaño pero deje de ser significativa
   pasa a ser `INDETERMINADO`.
2. **Puerta de admisión nueva:** si la ganancia original de esa mitad no se distingue de cero
   (`p_gain >= ALFA`, con el `p` menos favorable de las dos mitades), el criterio devuelve `SIN_DATOS` con el
   motivo escrito. Se usa el `p` **crudo**, sin corregir, a propósito: esta puerta solo puede dejar el
   resultado en `SIN_DATOS` y nunca emitir un veredicto, así que no corregirla es lo conservador.
3. Los criterios 2 y 4 leen `q_bh_activas`. `q_bh` se sigue publicando entero en el informe.

**Qué NO se cambia, y es lo que acota el cambio:** el listón del `SI` está intacto, sigue exigiendo cociente
`>= 2/3` **y** `q < ALFA`. Por construcción, entonces, **este arreglo solo puede convertir un `NO` en
`INDETERMINADO` o en `SIN_DATOS`; nunca puede crear un `SI` que antes no estuviera**, salvo por la `q` más
pequeña de la familia correcta, que es la regla previa del proyecto y no una decisión tomada hoy. Queda
congelado por `test_el_arreglo_del_criterio_2_no_puede_fabricar_un_SI`, que barre cocientes y `q` y comprueba
que todo `SI` cumple las dos condiciones originales. Tampoco se tocan `C2_FRAC_SI`, `C2_FRAC_NO`, `C4_SI`,
`C4_NO`, `C5_MIN` ni `C5_NO_EVAL`.

**Qué queda pendiente:** las cuatro filas de arriba son **las de antes del arreglo** y se conservan aquí tal
cual salieron. Hay que **volver a correr** `audit` en los cuatro dominios sobre el commit de este arreglo, y
los veredictos nuevos se escriben como lo que son: una segunda corrida con el arnés corregido después de ver
la primera. Las de `k562` y `tahoe` no dependen de esto: salieron `SI` con el listón que no se ha tocado.
---

## 33. Cobertura ampliada multi-tejido: `HepG2`/`RPE1` en `bf16` completo y `union80` en `NF4` (v1.4, 2026-12-23)

Esta sección registra los cuatro lotes completos añadidos para `v1.4` (`HepG2 inter35 bf16`, `RPE1 inter39 bf16`, `HepG2 union80 NF4` y `RPE1 union80 NF4`), manteniendo **separación estricta por precisión (`RISK §5.1`)**: `bf16` y `NF4` nunca se mezclan en una misma prueba ni en una misma familia BH-FDR. Los contrastes de calibración cruzada (`NF4 − bf16` y `jaccard_topk`) forman su propia familia de calibración. Todos los cálculos usan `TOPE = 400`, `CONVENCION = "cero_por_lista"` y balance estricto `3 × 2` (`cell_idx ∈ {0, 1, 2}`, `6/6` réplicas útiles por diana en los cuatro lotes).

### 33.1 Lotes completos `bf16` (`HepG2 inter35`, `RPE1 inter39`) y calibración cruzada pareada (`NF4 − bf16`)

**Cohorte `bf16` independiente (BH-FDR `m = 2` por cohorte: `3c − 1c` y `3c − mean-shift`):**

| Cohorte (`bf16`) | `n` | `3c` med | `1c` med | `ms` med | `n_c3 / n_c1` | `3c − 1c` [IC95] (`W/L/T`) | `p` / `q_BH` (`m = 2`) | `3c − ms` [IC95] (`W/L/T`) | `p` / `q_BH` (`m = 2`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- | :---: | :--- | :---: |
| `K562` (`§18`, ref.) | 60 | 69.47 % | 62.26 % | 67.78 % | 125 / 302 | `+5.22 pp` `[+2.14, +8.87]` (`44/16/0`) | `2.421e-5` / `4.842e-5` | `+1.11 pp` `[+0.00, +2.33]` (`36/16/9`) | `0.0044` / `0.0044` |
| `Tahoe` kek. (`§27`, ref.) | 94 | 72.36 % | 62.57 % | 67.17 % | 274 / 283 | `+6.03 pp` `[+3.28, +9.22]` (`64/30/0`) | `2.001e-6` / `4.001e-6` | `+0.00 pp` `[-1.22, +1.64]` (`47/47/1`) | `0.5450` / `0.5450` |
| `Tahoe` can. (`§29`, ref.) | 95 | 84.96 % | 68.94 % | 73.42 % | 303 / 118 | `+11.08 pp` `[+6.91, +16.00]` (`69/26/0`) | `6.162e-9` / `1.232e-8` | `+5.47 pp` `[+3.39, +9.46]` (`71/23/1`) | `1.023e-7` / `1.023e-7` |
| **`HepG2 inter35 bf16`** | **35** | **79.41 %** | **71.43 %** | **76.24 %** | **168 / 200** | **`+0.72 pp`** `[-2.56, +5.47]` (`20/15/0`) | `0.2071` / `0.2071` (NS) | **`+0.58 pp`** `[+0.00, +1.96]` (`20/11/4`) | **`0.0143` / `0.0286`** |
| **`RPE1 inter39 bf16`** | **39** | **93.07 %** | **87.36 %** | **86.27 %** | **213 / 141** | **`+1.91 pp`** `[-0.62, +5.63]` (`25/14/0`) | **`0.0386` / `0.0386`** | **`+0.41 pp`** `[+0.00, +1.63]` (`22/10/7`) | **`0.0015` / `0.0030`** |

*Nota `Tahoe` kekulizado `bf16`:* `n_paired = 94` en `multicell_tahoe_bf16_n95.json` (`3c = 72.36 %`) porque una diana tiene `single_cell_only = None`; en la comparación pareada `n = 95` (`cmp_bf16_can_vs_orig_n95.json`), la mediana basal es `3c = 72.30 %`. En `HepG2 inter35 bf16`, `3c − 1c` no alcanza significación (`+0.72 pp`, `p = 0.2071`), mientras que `3c − mean-shift` sí la supera ligeramente (`+0.58 pp`, `q_BH = 0.0286`); en `RPE1 inter39 bf16`, ambos contrastes son significativos (`+1.91 pp` y `+0.41 pp`).

**Calibración pareada cruzada `NF4 − bf16` (exactitud direccional contra verdad, `q_BH` `m = 2` por cohorte):**

| Cohorte | `n` | `3c NF4 − bf16` [IC95] (`W/L/T`) | `p` (`q_BH`, `m = 2`) | `1c NF4 − bf16` [IC95] | `p` (`q_BH`, `m = 2`) |
| :--- | ---: | :--- | :---: | :--- | :---: |
| `Tahoe` kekulizado | 95 | `+2.22 pp` `[+1.02, +3.07]` (`66/29/0`) | `1.895e-6` (`3.790e-6`)\* | `+0.91 pp` `[-0.11, +2.30]` | `0.0651` (`0.0651`) |
| `Tahoe` canónico | 95 | `+1.78 pp` `[+1.06, +2.83]` (`64/31/0`) | `1.417e-6` (`2.833e-6`) | `+0.62 pp` `[-0.18, +1.92]` | `0.0745` (`0.0745`) |
| **`HepG2 inter35`** | **35** | **`+0.40 pp`** `[-1.98, +2.08]` (`18/17/0`) | `0.6680` (`0.6680`, NS) | `-1.35 pp` `[-3.11, +0.76]` | `0.2449` (`0.4898`, NS) |
| **`RPE1 inter39`** | **39** | **`+0.97 pp`** `[-0.66, +1.49]` (`25/14/0`) | `0.1583` (`0.3166`, NS) | `-0.94 pp` `[-2.24, +0.99]` | `0.3535` (`0.3535`, NS) |

\* **Reconciliación de método Wilcoxon (`Tahoe` kekulizado `NF4 − bf16`, `n = 95`, `W = 1037.0`):** `scipy.stats.wilcoxon(diffs)` con aproximación normal asintótica da **`p = 3.953e-6`** (cifra registrada en `§27`), mientras que `biolab.recovery.wilcoxon_signed_rank` / `scipy` `method="exact"` da **`p = 1.895e-6`**. Ambos respaldan la misma lectura prudente: **no se detecta pérdida de exactitud direccional bajo consenso de 3 células** (no es una prueba formal de equivalencia TOST ni prueba de superioridad general).

**`jaccard_topk` pareado (`scripts/precision_jaccard_paired.py --pair-by cell`, `TOPE = 400`):**

| Informe | `n` dianas | `intra_bf16` (`n` pares) | `intra_nf4` (`n` pares) | `inter` (`n` pares) | `q_BH` vs `bf16` | `q_BH` vs `NF4` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `Tahoe` kekulizado `n = 95`\*\* | 95 | `0.5625` (285) | `0.5569` (284) | `0.4898` (1138) | `6.121e-7` | `2.425e-5` |
| `Tahoe` canónico `n = 95`\*\* | 95 | `0.6627` (285) | `0.6392` (285) | `0.6139` (1140) | `3.750e-8` | `0.0659` |
| **`HepG2 inter35`** | **35** | `0.4109` (105) | `0.4165` (105) | `0.3758` (420) | `0.1141` (NS) | `0.1533` (NS) |
| **`RPE1 inter39`** | **39** | `0.4676` (117) | `0.4599` (117) | `0.4283` (468) | `0.0160` | `0.0508` (NS) |

\*\* *Nota de metadato:* tanto `precision_jaccard_tahoe_n95.json` como `precision_jaccard_canonical_n95.json` conservan la cabecera por defecto `dataset='k562'` por haberse omitido `--dataset` en la invocación; las rutas `bf16_dir`/`nf4_dir` registradas dentro de ambos JSON confirman lotes de `Tahoe`.

### 33.2 Expansión `union80` en `NF4` (`HepG2` y `RPE1`, prefijos alfabéticos `A–C` NO aleatorios)

**Advertencia de muestreo (obligatoria en toda cita):** `HepG2 union80` (`AATF → CDC123`, `80/80` dianas, `6/6` réplicas por diana) y `RPE1 union80` (`AASDHPPT → CCDC115`, `80/80` dianas, `6/6` réplicas por diana) son **prefijos alfabéticos `A–C`** de las uniones de `PIE_splits`, **NO muestras aleatorias**. No deben extrapolarse como estimadores insesgados de la unión completa (`822` y `967` dianas respectivamente).

| Cohorte (`NF4`) | `n` | `3c` med | `1c` med | `ms` med | `n_c3 / n_c1` | `3c − 1c` [IC95] (`W/L/T`) | `p` / `q_BH` (`m = 2`) | `3c − ms` [IC95] (`W/L/T`) | `p` / `q_BH` (`m = 2`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- | :---: | :--- | :---: |
| `HepG2 inter35 NF4` (`§23.1`, ref.) | 35 | 83.12 % | 68.58 % | 75.78 % | 156 / 221.0 | `+5.85 pp` `[-0.51, +8.97]` (`22/12/1`) | `0.0503` / `0.1006` | `+0.00 pp` `[-0.57, +0.48]` (`17/13/5`) | `0.3286` / `0.3286` |
| **`HepG2 union80 NF4`** (`AATF→CDC123`) | **80** | **80.30 %** | **64.51 %** | **77.83 %** | **170 / 201.5** | **`+6.42 pp`** `[+3.66, +7.92]` (`55/25/0`) | **`4.199e-7` / `8.398e-7`** | **`+0.23 pp`** `[+0.00, +0.76]` (`40/25/15`) | **`0.0459` / `0.0459`** |
| `RPE1 inter39 NF4` (`§23.2`, ref.) | 39 | 94.24 % | 84.32 % | 91.87 % | 213 / 157.0 | `+4.34 pp` `[+0.55, +8.09]` (`27/12/0`) | `0.0035` / `0.0071` | `+0.24 pp` `[+0.00, +1.27]` (`25/13/1`) | `0.0105` / `0.0105` |
| **`RPE1 union80 NF4`** (`AASDHPPT→CCDC115`) | **80** | **87.55 %** | **71.53 %** | **85.20 %** | **211 / 177.5** | **`+8.58 pp`** `[+6.76, +10.41]` (`63/17/0`) | **`8.111e-11` / `1.622e-10`** | **`+0.00 pp`** `[-0.22, +0.00]` (`31/38/11`) | **`0.5559` / `0.5559` (empate)** |

**Sensibilidad excluyendo solapamiento con las intersecciones (`§23`):**

- **`HepG2 union80`:** solapa con `inter35` en **4 dianas** (`ACTR8`, `ASF1B`, `CCDC115`, `CCDC174`), dejando **`76` dianas nuevas**. Sin solapamiento (`n = 76`): `3c − 1c = +6.42 pp` (`52/24/0`, `p = 9.641e-7`); `3c − ms = +0.23 pp` (`38/24/14`, **`p = 0.0815`, NS**).
- **`RPE1 union80`:** solapa con `inter39` en **1 diana** (`CCDC115`), dejando **`79` dianas nuevas**. Sin solapamiento (`n = 79`): `3c − 1c = +8.39 pp` (`62/17/0`, `p = 1.517e-10`); **`3c − ms = +0.00 pp` (`31/37/11`, `p = 0.4937`, empate)**.

**Lectura honesta del resultado `RPE1 union80 NF4`:** el filtro de consenso de 3 células supera con contundencia a una célula sola (`+8.58 pp`, `63/17/0`, `p = 8.111e-11`), pero **empata exactamente con el prior `mean-shift` (`+0.00 pp`, `31/38/11`, `p = 0.5559`)**, acotando el margen positivo exploratorio de `inter39` (`+0.24 pp`, `q_BH = 0.0140` en la familia `m = 4`). En `HepG2 union80`, la ventaja marginal frente a `mean-shift` (`+0.23 pp`, `p = 0.0459`) pasa a NS al excluir las 4 dianas solapadas (`p = 0.0815`). La mejora consistente frente a `1c` no equivale a superar al prior en estas líneas bajo `NF4`.

*Nota de archivos `RPE1 union80`:* el archivo parcial previo (`67/80`, ZIP SHA-256 `e67c28de…f09`) queda superado y excluido de toda tabla; los números anteriores proceden exclusivamente del archivo completo **`80/80`** (ZIP SHA-256 `130262a1…9d2`, §35.5).

### 33.3 Pruebas binomiales exactas bilaterales del endpoint primario global (`Pearson Δ`)

Para evitar confundir pruebas de signos y Wilcoxon en el manuscrito:

- `HepG2` (`24/35`): prueba de signos binomial exacta bilateral **`p = 0.0410`** (`0.04095959…`), mientras que **`p = 0.0015`** es **Wilcoxon** (`§23.1`).
- `RPE1` (`16/39`): prueba de signos binomial exacta bilateral **`p = 0.3368`** (`0.33678363…`, NS).

---

## 34. Cierre de `§3.10` (`Tahoe A549`, `NF4`, `n = 94`): diferencia de diferencias pareada (DiD) (v1.4, 2026-12-23)

Cierra la medición pendiente de `docs/preprint/MEDICIONES_PENDIENTES.md` §4b sobre el informe `eval_m6_vs_diversity_tahoe.json` (SHA-256 `cb728bb7512098719a62d8b5d827adaf1ea4c12e30a702a747cca8283033827d`, generado desde `holdout_tahoe_a549_cellidx_nf4` y `holdout_tahoe_a549_cell0_m6_nf4`, `DAIDZIN` excluida por balance `5/6` en `1×6` → `n = 94` fármacos pareados; completitud de lotes `94×6 + 1×5` en ambos brazos).

| Contraste (`NF4`, `n = 94`) | Mediana `a` | Mediana `b` | Med. dif. pareada | IQR | IC95 bootstrap | `W/L/T` | Wilcoxon `p` (método) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `3×2 − 1×6` (exactitud bruta) | 74.79 % | 74.92 % | `+1.26 pp` | `[-2.25, +4.47]` | `[+0.39, +2.41]` | `57/37/0` | `0.0223` (exacto) |
| `3×2 − mean-shift` (margen) | 74.79 % | 68.57 % | `+1.68 pp` | `[-1.77, +6.78]` | `[+0.58, +2.92]` | `59/32/3` | `0.0021` (normal) |
| `1×6 − mean-shift` (margen) | 74.92 % | 67.94 % | `+0.52 pp` | `[-3.77, +6.69]` | `[-1.06, +1.87]` | `50/43/1` | `0.2152` (normal, NS) |
| **DiD `(3×2 − ms) − (1×6 − ms)`** | **1.68 %** | **0.52 %** | **`+1.75 pp`** | **`[-0.84, +3.60]`** | **`[+1.11, +2.33]`** | **`62/32/0`** | **`1.934e-4` (exacto)** |
| Desplazamiento del prior `ms(3×2) − ms(1×6)` | 68.57 % | 67.94 % | `-0.11 pp` | `[-1.53, +1.57]` | `[-0.63, +0.46]` | `45/49/0` | `0.6990` (exacto, NS) |
| Genes retenidos `n_genes` (`3×2` vs `1×6`) | 239.5 | 292.5 | `-43.5` | `[-84.5, -16.25]` | `[-56.5, -36.0]` | `11/81/2` | `1.124e-12` (normal) |

**Lectura y cierre:** la diferencia de diferencias pareada **`+1.75 pp`** (IC95 `[+1.11, +2.33]`, `62/32/0`, Wilcoxon exacto **`p = 1.934e-4`**) respalda el veredicto **`DIVERSIDAD_CELULAR_CONFIRMADA`** de `§25` con el estimador pareado que faltaba, y el desplazamiento del prior es prácticamente nulo (`-0.11 pp`, `p = 0.6990`), mostrando que la ventaja no proviene de una diferencia global de dificultad del prior entre los conjuntos de genes. Persisten dos límites explícitos: (1) `3×2` retiene menos genes (`239.5` vs `292.5`, `-43.5` pareado, `p = 1.124e-12`), y (2) el control `1×6` **solo existe en `Tahoe A549` (`NF4`)**; `HepG2` y `RPE1` siguen sin control de una célula a `M = 6` (GPU pendiente).

---

## 35. Auditorías `§31–§32` ampliadas, denominadores de `sign-flip`, adenda de `§28`, `RDKit`/`DepMap` y manifiesto SHA-256 v1.4 (2026-12-23)

### 35.1 `RISK §31` (suelo del decoder): familias BH-FDR separadas por precisión (`SUELO_DESCARTADO`)

El nivel A (`§31.5`, propiedad de las entradas, sin precisión) no cambia: `C1 = NO` (`ratio = 0.9512`, solo `18238` genes `1.2767` `INDETERMINADO`) y `C2 = SI` (`rpe1` `0.7211 ≥ 0.65`). A continuación se publican las familias de nivel B estrictamente separadas (`bf16` y `NF4` jamás comparten corrección BH):

**Familia `bf16` nivel B (`m = 3`, verificada en disco; `tahoe_bf16` aún no ejecutado):**

| Dataset (`bf16`) | `n` | Asimetría med (`err_down − err_up`) | IQR | Wilcoxon `p` | `q_BH` (`m = 3`) | `rho` (recorte vs margen) | `p_rho` (`scipy`) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `k562_bf16` | 61 | `+0.5572` | `[+0.1028, +0.7480]` | `3.939e-13` | **`1.182e-12`** | `+0.5981` | `3.575e-7` |
| `hepg2_inter35_bf16` | 35 | `+0.0791` | `[+0.0108, +0.1676]` | `0.0052` | **`0.0077`** | `+0.3432` | `0.0435` |
| `rpe1_inter39_bf16` | 39 | `+0.0263` | `[-0.0181, +0.1242]` | `0.0374` | **`0.0374`** | `+0.3253` | `0.0433` |

**Familias `NF4` nivel B (`m = 4` `inter` y `m = 4` `union80`):**

| Dataset (`NF4`) | `n` | Asimetría med | IQR | Wilcoxon `p` | `q_BH` (`inter`, `m = 4`) | `q_BH` (`union80`, `m = 4`) | `rho` | `p_rho` (`scipy`) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `k562_nf4` (`§31.6`)\* | 61 | `+0.2324` | — | `3.711e-9` | **`7.422e-9`** | **`7.422e-9`** | `+0.4954` | `4.93e-5` (`t`) |
| `tahoe_nf4` | 95 | `+0.0950` | `[+0.0112, +0.2597]` | `1.315e-9` | **`5.260e-9`** | **`5.260e-9`** | `+0.1454` | `0.1599` |
| `hepg2_inter35_nf4` | 35 | `+0.0168` | `[-0.0388, +0.1250]` | `0.3429` | `0.4571` | — | `+0.4648` | `0.0049` |
| `rpe1_inter39_nf4` | 39 | `+0.0014` | `[-0.0427, +0.0293]` | `0.9051` | `0.9051` | — | `+0.0289` | `0.8611` |
| **`hepg2_union80_nf4`** | **80** | **`+0.0006`** | `[-0.1297, +0.0712]` | `0.5032` | — | `0.6709` | `+0.3505` | `0.0014` |
| **`rpe1_union80_nf4`** | **80** | **`+0.0000`** | `[-0.0657, +0.0436]` | `0.9010` | — | `0.9010` | `+0.1312` | `0.2459` |

\* Lote bruto `k562_nf4` y JSONs de nivel A residen en la máquina del propietario (`§31.5–§31.6`), no en el entorno de esta auditoría. **Veredicto en ambas familias `NF4` (`inter` y `union80`): `SUELO_DESCARTADO`**. **Nota de reconciliación (`§31.3` vs código y `§31.6`):** `§31.6` reportó originalmente un solo dominio `bf16` (`k562`, sin corrección); la familia `bf16 m = 3` de arriba se añade en `v1.4` al completar `HepG2`/`RPE1` `bf16`. En esa familia, `rpe1_inter39_bf16` da `+0.0263` (`q = 0.0374`), de modo que `C3 = SI`; la tabla en prosa de `§31.3` asignaría `SUELO_CONTRIBUYE`, mientras que `scripts/decoder_floor_audit.py:274–282` evalúa `C1 = NO ∧ C4 = NO` *antes* que `C3` y devuelve `SUELO_DESCARTADO`. En `NF4` (`inter39` y `union80`), `C3 = NO` y ambas reglas coinciden en `SUELO_DESCARTADO`. Todos los `rho(recorte, margen)` medidos tanto en `bf16` como en `NF4` son **positivos** (signo opuesto al predicho por la hipótesis de que el suelo explica el fallo de `RPE1`).

### 35.2 Resultados de `RISK §32` / `§32.7` (eco invariante): segunda corrida tras PR #141 (`4d79fc2`)

Tras el arreglo de `scripts/invariant_echo_audit.py` en el **PR #141 (`4d79fc2`, `§32.7`)** —sin mover ningún umbral de `SI`/`NO`, añadiendo la puerta `SIN_DATOS` (`p_gain >= 0.05`, crudo, mitad menos favorable), dejando `q >= 0.05` en `INDETERMINADO`, y conectando `q_bh_activas` (`q3`) a `C2` y `C4`—, se re-ejecutaron los **16 informes** en CPU (separando estrictamente `bf16` y `NF4`). **Ninguna fila devuelve ya `CONSENSO_ES_ECO`.** Las cohortes **prerregistradas (`§32.3`: `k562`, `hepg2 inter35`, `rpe1 inter39`, `tahoe`)** mandan en el titular; `union80` (`A–C`) es sensibilidad post-hoc.

| Rol | Informe (PR #141) | `n` | Prec. | Modo | Veredicto | `c2` (`ratio`) | `g_excl / g_orig` | `q4` / **`q3` (act.)** | `c5` med (`<15%`) | `dir0 / dir1` solape (azar) |
| :--- | :--- | ---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Prereg.** | `k562_bf16_umbral` | 61 | `bf16` | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (`0.913`) | `+0.0475 / +0.0520` | `0.0478` / **`0.0359`** | `121.8` (`0.0%`) | `0.80% / 1.37%` (`0.01%`) |
| **Prereg.** | `tahoe_nf4_umbral` | 95 | `nf4` | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (`0.985`) | `+0.0947 / +0.0962` | `0.0028` / **`0.0021`** | `235.0` (`0.0%`) | `0.40% / 1.11%` (`0.00%`) |
| **Prereg.** | `hepg2_inter35_nf4_umbral` | 35 | `nf4` | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (`p=0.5958`) | `+0.0502 / +0.0478` | `0.4749` / `0.4749` | `142.0` (`0.0%`) | `13.58% / 1.46%` (`0.31%`) |
| **Prereg.** | `rpe1_inter39_nf4_umbral` | 39 | `nf4` | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (`p=0.4180`) | `+0.0542 / +0.0545` | `0.5946` / `0.6620` | `203.5` (`0.0%`) | `4.55% / 0.00%` (`0.32%`) |
| **Prereg.** | `hepg2_inter35_bf16_umbral` | 35 | `bf16` | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (`p=0.3300`) | `+0.0422 / +0.0472` | `0.5432` / `0.5822` | `159.8` (`0.0%`) | `5.37% / 2.32%` (`0.23%`) |
| **Prereg.** | `rpe1_inter39_bf16_umbral` | 39 | `bf16` | `umbral` | **`INDETERMINADO`** | `SIN_DATOS` (`p=0.6507`) | `+0.0247 / +0.0265` | `0.8677` / `0.8755` | `205.5` (`0.0%`) | `2.76% / 0.00%` (`0.18%`) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4_umbral` | 80 | `nf4` | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (`0.975`) | `+0.0603 / +0.0619` | `0.0189` / **`0.0141`** | `141.5` (`0.0%`) | `22.03% / 5.74%` (`0.51%`) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4_umbral` | 80 | `nf4` | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (`0.945`) | `+0.0794 / +0.0840` | `2.415e-4` / **`1.811e-4`** | `160.5` (`0.0%`) | `17.78% / 31.22%` (`0.50%`) |
| **Prereg.** | `tahoe_nf4_top1000` | 95 | `nf4` | `top` | **`CONSENSO_PARCIALMENTE_ECO`** | `INDETERMINADO` (`0.648`) | `+0.0623 / +0.0962` | `0.3201` / `0.2401` | `63.0` (`7.3%`) | `70.54% / 71.00%` (`3.57%`) |
| **Prereg.** | `k562_bf16_top1000` | 61 | `bf16` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0464 / +0.0520` | `0.4694` / `0.5281` | `16.8` (`49.3%`) | `91.80% / 78.81%` (`12.13%`) |
| **Prereg.** | `hepg2_inter35_nf4_top1000` | 35 | `nf4` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0133 / +0.0478` | `0.4788` / `0.5387` | `17.2` (`40.8%`) | `90.38% / 79.84%` (`10.39%`) |
| **Prereg.** | `rpe1_inter39_nf4_top1000` | 39 | `nf4` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0039 / +0.0545` | `0.3736` / `0.3736` | `33.0` (`48.3%`) | `64.98% / 95.65%` (`11.43%`) |
| **Prereg.** | `hepg2_inter35_bf16_top1000` | 35 | `bf16` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0509 / +0.0472` | `0.8983` / `0.8873` | `20.8` (`39.2%`) | `82.55% / 76.79%` (`10.39%`) |
| **Prereg.** | `rpe1_inter39_bf16_top1000` | 39 | `bf16` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0198 / +0.0265` | `0.7337` / `0.7337` | `35.8` (`43.2%`) | `66.82% / 94.51%` (`11.43%`) |
| *Sensit. (`A–C`)* | `hepg2_union80_nf4_top1000` | 80 | `nf4` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `-0.0033 / +0.0619` | `0.9678` / `0.9678` | **`6.0` (`67.4%`)** | **`94.92% / 95.61%`** (`10.39%`) |
| *Sensit. (`A–C`)* | `rpe1_union80_nf4_top1000` | 80 | `nf4` | `top` | **`INDETERMINADO_LISTA_CORTA`** | `NO_EVALUABLE` | `+0.0918 / +0.0840` | `0.3439` / `0.2579` | **`3.0` (`76.3%`)** | **`98.87% / 98.75%`** (`11.43%`) |

**Criterio 3 de replicación (`invariant_echo_audit.py veredicto`, sin mezclar precisiones, `RISK §5.1`):**
- Prerregistrado `bf16` (`umbral`, `m = 3`: `k562`, `hepg2_inter35`, `rpe1_inter39`): **`C3 = SIN_DATOS`** (`n_dominios = 1`).
- Prerregistrado `NF4` (`umbral`, `m = 3`: `hepg2_inter35`, `rpe1_inter39`, `tahoe`): **`C3 = SIN_DATOS`** (`n_dominios = 1`). *(Mezclar `k562_bf16` con `NF4` aborta con `rc = 2`.)*
- Sensibilidad `NF4` (`umbral`, `m = 3`: `hepg2_union80`, `rpe1_union80`, `tahoe`): **`C3 = SI` (`3/3`, `0` `NO`)** (solo expansión `A–C` post-hoc).
- Diagnóstico `top-1000` (`bf16` y `NF4` separados): **`C3 = SIN_DATOS`** (`n_dominios = 0`).

**Diagnóstico de composición del `top-1000` (`diag_*.json`):**

| Informe | `n` | `min_freq` | Solape `|mean_delta|` | Solape `|mean_shift|` | Solape `high_ctrl` | Consistencia de signo | Acuerdo con `ms` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diag_k562_bf16` | 61 | `0.180` | `543` | `546` | `465` | `1.000` | `0.862` |
| `diag_hepg2_nf4` | 35 | `0.143` | `646` | `656` | `464` | `1.000` | `0.942` |
| `diag_rpe1_nf4` | 39 | `0.128` | `703` | `696` | `491` | `1.000` | `0.944` |
| `diag_tahoe_nf4` | 95 | `0.189` | `432` | `441` | `417` | `0.955` | `0.835` |

**Nota histórica:** la primera corrida pre-PR #141 devolvió `CONSENSO_ES_ECO` en las cuatro mitades `inter35`/`inter39` (ratios `0.894–1.050`) y en `tahoe_nf4_top1000` (`0.648`); queda registrada en `§32.7` y sustituida aquí por la segunda corrida sobre `4d79fc2`. **Por tanto, el disparador de reescritura de `§32.3` no se activa, pero el eco en lista ancha (`top-1000`) NO queda descartado.** `tahoe_bf16` (`n = 95`) aún no se ha ejecutado en `§31` nivel B ni en `§32`.

### 35.3 Denominadores de inversiones de signo (`flips per target`, `§A11`)

**Aclaración técnica:** `torch 2.15.0+cpu` estaba instalado localmente en el `.venv` de auditoría (**no** en `pyproject.toml` ni en `uv.lock`; la pila GPU/PyTorch vive en `requirements-gpu.txt`). El bloqueo de `scripts/sign_flip_eval.py:156` —uno de **diez** scripts que aún llaman a `read_bulk_truth()`, **nueve** aceptando `--dataset`: `confirm_truncation`, `margin_by_cell`, `module_response_eval`, `named_gene_enrichment`, `named_genes_accuracy`, `normalized_recovery`, `sign_flip_eval`, `source_phrase_effect`, `truncation_sweep`, más `select_effect_targets`— es la deuda `read_bulk_truth()` vs `read_truth()` (`§23.2`). Los denominadores de `HepG2` y `RPE1` se calcularon en CPU con `biolab.truth_bulk.read_truth(..., pseudobulk="mean_of_log")` y las métricas exactas de `sign_flip` sobre réplicas balanceadas `3×2 cellidx` (no existe lote fijo de 1 célula para `HepG2`/`RPE1`).

| Cohorte y subconjunto | Con flips / total (`0`) | Flips totales (`corr.`, agrupado) | Flips/diana med [IQR] (`mín–máx`) | `flip_prec` med | `W/L` | `p` (`q_BH`) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `K562 bf16` `all_named` | `61/61` (`0`) | `2747` (`1433`, `52.17 %`) | `37.0` `[30.0, 58.0]` (`12–95`) | `54.17 %` | `36/25` | `0.0874` (`0.0874`) |
| `K562 bf16` `top50_named` | `56/61` (`5`) | `441` (`323`, `73.24 %`) | `6.0` `[4.0, 10.0]` (`0–23`) | `73.21 %` | `36/16` | `0.0011` (`0.0033`) |
| `K562 bf16` `consensus_3cells` | `57/61` (`4`) | `1051` (`634`, `60.32 %`) | `14.0` `[6.0, 27.0]` (`0–89`) | `57.14 %` | `36/16` | `0.0071` (`0.0106`) |
| `hepg2_inter35_bf16` `top50` | `25/35` (`10`) | `107` (`76`, `71.03 %`) | `1.0` `[0.0, 2.5]` (`0–24`) | `100.00 %` | `18/4` | `0.0041` (`0.0082`) |
| `hepg2_inter35_bf16` `consensus_3c` | `30/35` (`5`) | `374` (`220`, `58.82 %`) | `5.0` `[1.0, 16.0]` (`0–72`) | `60.43 %` | `19/9` | `0.0379` (`0.0379`) |
| `hepg2_inter35_nf4` `top50` | `24/35` (`11`) | `129` (`93`, `72.09 %`) | `1.0` `[0.0, 5.5]` (`0–23`) | `85.36 %` | `19/3` | `0.0029` (`0.0058`) |
| `hepg2_inter35_nf4` `consensus_3c` | `31/35` (`4`) | `318` (`182`, `57.23 %`) | `3.0` `[1.0, 11.5]` (`0–58`) | `52.94 %` | `16/12` | `0.8364` (`0.8364`) |
| `hepg2_union80_nf4` `top50` | `41/80` (`39`) | `160` (`126`, `78.75 %`) | `1.0` `[0.0, 3.0]` (`0–23`) | `100.00 %` | `30/8` | `0.0018` (`0.0036`) |
| `hepg2_union80_nf4` `consensus_3c` | `69/80` (`11`) | `504` (`299`, `59.33 %`) | `3.0` `[1.0, 7.2]` (`0–46`) | `66.67 %` | `40/22` | `0.0198` (`0.0198`) |
| `rpe1_inter39_bf16` `top50` | `20/39` (`19`) | `174` (`170`, `97.70 %`) | `1.0` `[0.0, 5.5]` (`0–26`) | `100.00 %` | `19/1` | `1.778e-4` (`3.557e-4`) |
| `rpe1_inter39_bf16` `consensus_3c` | `29/39` (`10`) | `466` (`411`, `88.20 %`) | `3.0` `[0.5, 13.5]` (`0–109`) | `89.91 %` | `22/3` | `0.0011` (`0.0011`) |
| `rpe1_inter39_nf4` `top50` | `20/39` (`19`) | `158` (`155`, `98.10 %`) | `1.0` `[0.0, 5.0]` (`0–27`) | `100.00 %` | `18/2` | `5.375e-4` (`5.375e-4`) |
| `rpe1_inter39_nf4` `consensus_3c` | `29/39` (`10`) | `379` (`333`, `87.86 %`) | `2.0` `[0.5, 9.5]` (`0–103`) | `97.62 %` | `26/2` | `3.644e-5` (`7.289e-5`) |
| **`rpe1_union80_nf4` `top50`** | **`22/80` (`58`)** | **`155` (`147`, `94.84 %`)** | **`0.0` `[0.0, 1.0]` (`0–23`)** | **`100.00 %`** | `19/3` | `4.580e-4` (`9.160e-4`) |
| **`rpe1_union80_nf4` `consensus_3c`** | `51/80` (`29`) | `401` (`334`, `83.29 %`) | `1.0` `[0.0, 3.0]` (`0–49`) | **`89.13 %`** | `34/16` | **`0.0791` (`0.0791`, NS)** |

Esto confirma la sospecha de `AUDIT §A11` y de la Limitación 8: los `100.00 %` de `Top-50` en `HepG2` y `RPE1` descansan sobre medianas de `0.0–1.0` flips/diana (en `RPE1 union80 NF4`, `58/80` dianas tienen **cero** flips en `Top-50`, y sobre `consensus_3cells` cae a `89.13 %`, `p = 0.0791`, NS).

### 35.4 Adenda de corrección de `§28`, reconciliación de `§30`, versión de `RDKit` y notas `DepMap`

- **Adenda de corrección de `§28` (2026-12-23, preservando el texto histórico):** se ratifica que la expresión «exclusivamente en sinergia con el filtro de consenso de 3 células» escrita en la conclusión piloto `n = 10` (`§28`, línea 2478, ya acotada en `v1.3` en las líneas 2480–2487) queda **falsada al escalar a `n = 95` (`§29`)**: el brazo crudo `1c` también mejora de forma significativa con SMILES canónicos RDKit (`+5.49 pp`, `p = 1.087e-6` en `bf16`; `+6.71 pp`, `p = 6.995e-8` en `NF4`). El piloto histórico se conserva íntegro para trazabilidad, pero toda cita de `§28` debe incluir esta falsación en `n = 95`.
- **Reconciliación `§30` sin redondeo (`cmp_*.json` vs `scripts/fdr_smiles_sections.py`):** cero cambios de veredicto en las 5 familias (`s28_bf16 m = 5`, `s28_nf4 m = 5`, `s29_bf16 m = 4`, `s29_nf4 m = 4`, `s29_cross m = 2`). Contraste límite: `§28 bf16`, `3c randomized` vs `original` → `p = 0.0273` (`q_BH` sin redondear **`0.0456`**, script redondeado **`0.0455`**, sigue `< 0.05` por estrecho margen). Los dos `q` de `jaccard_topk` (`3.750e-8`, `0.0659`) ya están ajustados en su propia familia y no se corrigen dos veces.
- **Versión y estado de `RDKit`:** `pyproject.toml` declara `[dependency-groups] chem = ["rdkit>=2024.3"]` (dependency-group PEP 735, instalado con `uv sync --group chem`, **no** `pip install .[chem]`), `uv.lock` fija **`rdkit 2026.9.3`** (`2026.09.3`, registro Zenodo `24569577`), y en el `.venv` Linux usado para esta auditoría `rdkit` está **`NOT_INSTALLED`**.
- **`DepMap` — antecedente `PR #78` (`K562`, `ACH-000551`) y advertencia `ACH-002464` (`RPE1-SS6`):**
  - El antecedente `K562` citado en `README.md:66`, `AUDIT.md:242` y `§15.4` queda registrado aquí como referencia trazable (sin re-ejecución sobre lote bruto en esta sesión por ausencia de `K562 NF4`/`CRISPRGeneEffect_24Q4.csv` en el directorio de auditoría): `ACH-000551` (`CVCL_0004`), `DepMap 24Q4`, `n = 60` con 4 alias HGNC, `Spearman(gene_effect, margen) = -0.1672`, `p = 0.2018` (NS).
  - **Advertencia biológica crítica (`ACH-002464`):** según Cellosaurus (`CVCL_C8DS`), **`ACH-002464` corresponde a `RPE1-SS6`**, un derivado aneuploide tratado con reversina (cromosoma 7 extra), **NO** a la línea parental `hTERT-RPE1` (`CVCL_4388`), que no figura en `DepMap`. Cualquier lectura de los estratos `DepMap` de `RPE1` (`§23.2`) debe declarar este matiz.
  - Los informes `depmap_strata_{hepg2,rpe1}.json` confirman las líneas base `mean-shift` por estrato (`HepG2` esencial `n = 22`: `87.85 %` vs `90.08 %`, `p = 0.5732`; no esencial `n = 13`: `62.17 %` vs `62.03 %`, `p = 0.3281`; `RPE1` esencial `n = 27`: `94.79 %` vs `92.62 %`, `p = 0.0076`; no esencial `n = 12`: `74.17 %` vs `68.95 %`, `p = 0.5937`). **`delta_l2` por estrato sigue pendiente** (`MEDICIONES_PENDIENTES.md` §3).

### 35.5 Manifiesto criptográfico SHA-256 ampliado (v1.4, 2026-12-23)

Todos los archivos de verdad coinciden bit-a-bit con la tabla de `§31.6`. Los hashes de `tahoe_canonical_n95` (`name+bytes` ordenado) coinciden bit-a-bit con `§29`.

| Artefacto | Tamaño (B) | SHA-256 | Nota |
| :--- | ---: | :--- | :--- |
| `K562_gwps_raw_bulk_01.h5ad` | 374,587,922 | `7cec96b3b76169abbf6b6ab9d10bf00d71d942d89e63292351f745e130b154db` | Verdad `K562` (= `§31.6`) |
| `nadig24_hepg2_preprocessed.h5ad` | 4,756,839,474 | `402fa3df07e572d546d3174b4e711382bc316ead988420d6b5f4a5b855b0d2bf` | Verdad `HepG2` (= `§31.6`) |
| `replogle22_rpe1_preprocessed.h5ad` | 7,054,544,798 | `e0f901b19e6d556b54166db3a3772d7f303699315027d0e15bfacf2b48f8c6cd` | Verdad `RPE1` (= `§31.6`) |
| `tahoe_a549_5uM_truth.parquet` | 75,425,595 | `da5dda39db3b66fe6123c64da243f98e1e3816949904131b0761b4400fe0f35d` | Verdad `Tahoe` (= `§24.4`, `§31.6`) |
| `holdout_hepg2_cellidx_bf16.zip` | 444,315 | `c855e11883045c58e33235fe6501eeb8525aa93247e615f59166937c644f6b6f` | `HepG2 inter35 bf16` (35/35) |
| `holdout_rpe1_cellidx_bf16.zip` | 485,867 | `27fe43a5ff90f197eaceab4b8edad85829d7f063326c3129fa7e405e27b07d0d` | `RPE1 inter39 bf16` (39/39) |
| `holdout_hepg2_union80_nf4.zip` | 964,452 | `a7b4790686ed75ff7e376e9370b7c838317d42b81cfed1250e1769e5d7777f03` | `HepG2 union80 NF4` (80/80, `A–C`) |
| `holdout_rpe1_union80_nf4.zip` (COMPLETO) | 2,943,469 | `130262a1283ef08752d5cdcfc205a3c497d34a9a6f23766170ab1f1a12b619d2` | **`RPE1 union80 NF4` (80/80, `A–C`)** |
| `holdout_rpe1_union80_nf4.zip` (parcial superado) | 2,475,438 | `e67c28de61858c983c5338f27c90f3ffbbbe6d137d13c89f11f11935278e5f09` | Excluido (67/80) |
| `tahoe_smiles_canonical_n95_bf16.zip` | 989,112 | `e352b9db2fc68df5e0a6c6b30d97bd1bc5ce50c1f0e4d1bf0d759ccee606bf00` | ZIP (`name+bytes` = `f5e39554…0f40`, `§29`) |
| `tahoe_smiles_canonical_n95_nf4.zip` | 2,464,619 | `123950f732ae9a12923f3a6cf044139d8fb12b9a1705452436d63e40e5602dcc` | ZIP (`name+bytes` = `818801cf…5659`, `§29`) |
| `holdout_k562_cellidx.zip` | 944,016 | `ca67ca4dd1ac989621b46e9dc6ca8707ced241529edc84d674c6a68e04ab2fe5` | `K562 bf16` (61/61, `8` rep/diana) |
| `holdout_hepg2_cellidx_nf4.zip` | 418,184 | `33a4483bb0e76e0b398d822572f3324cbd44ef8045a271821b4a9ed9504255f2` | `HepG2 inter35 NF4` (35/35) |
| `holdout_rpe1_cellidx_nf4.zip` | 457,171 | `255c572c0d7cd5078f4f588593499ae2c8d1eb544cfd3943bd8f28a4af8d5e1b` | `RPE1 inter39 NF4` (39/39) |
| `holdout_tahoe_a549_cellidx_nf4.zip` | 984,757 | `adeb93c0f9a1d65ea14fd44122240dea16d13b79d4f30af3fc120f7d18be4cd6` | `Tahoe 3×2 NF4` (`94×6 + 1×5`) |
| `holdout_tahoe_a549_cell0_m6_nf4.zip` | 966,417 | `7ac06e2d63e62ee5470dcb7b407366552ca887d8c70e33a5395a465ee09a5118` | `Tahoe 1×6 NF4` (`94×6 + 1×5`, = `§25.3`) |
| `provenance_rpe1_nf4.json` (`union80`) | — | `500d1ee0f9a3ef7b4c0b2a268bd7bb63f69e1ebf7982c84af3fc8e31576dc9ad` | `git_head`: `0a6cf0ba…308` |
| `eval_m6_vs_diversity_tahoe.json` | — | `cb728bb7512098719a62d8b5d827adaf1ea4c12e30a702a747cca8283033827d` | Informe `§34` DiD (`n = 94`) |
| `floor_level_b_k562_bf16.json` | — | `4402fb3a0093f4a6b00f654fe5f39bf4e90783812af22861a09f85fec518524f` | `§35.1` (`bf16`) |
| `floor_level_b_hepg2_inter35_bf16.json` | — | `dabdb358825b37f980fde146c227d13f1ee950223c2c7a509956a68c67f4d2ec` | `§35.1` (`bf16`) |
| `floor_level_b_rpe1_inter39_bf16.json` | — | `e36b4b4206ac0d8e711e2c7e7d58637ed94407fcad7a5450d56194f4c34a4fa2` | `§35.1` (`bf16`) |
| `floor_level_b_tahoe_nf4.json` | — | `d75346dce1731d98bc96a311d3dd6ba6b4d5e5b124d7b193822e76a4de25afac` | `§35.1` (`NF4`) |
| `floor_level_b_hepg2_union80_nf4.json` | — | `95e7ecb28e67900da3c2701da7cc3a00011733c305b826f29c250ac0786a1fae` | `§35.1` (`NF4 union80`) |
| `floor_level_b_rpe1_union80_nf4.json` | — | `8eeb718ff2079782af4fdfee23509ddef8ab22a7383dc14bd0c0a654a6470759` | `§35.1` (`NF4 union80`) |
| `echo_umbral_k562_bf16.json` | — | `d2d94f114dc054b46a05b9727f402cf49700fed22b3c72b48f39517db3a47f5f` | `§35.2` (`bf16`) |
| `echo_umbral_tahoe_nf4.json` | — | `2684badc1b771224392fb4334b03e8e106fc19a151f882cf552ddd9bd52ca3db` | `§35.2` (`NF4`) |
| `echo_umbral_hepg2_union80_nf4.json` | — | `ff1d42f01769a470178a9bcd14d19e31b07d5ea409f248c4debbf7f5ab116680` | `§35.2` (`NF4 union80`) |
| `echo_umbral_rpe1_union80_nf4.json` | — | `9099a00db564d8082e7ab8dbb0ee21482bec10698cbd12e7e14746059cf9941e` | `§35.2` (`NF4 union80`) |
| `echo_top1000_k562_bf16.json` | — | `46f9570f72ac6c87d5f1ca7defca42f20bdc62c86208b98c4c6228c3a20bf0a1` | `§35.2` (`bf16`) |
| `echo_top1000_tahoe_nf4.json` | — | `38138984852f2bfdddc2ac3bdec2c502e029c4d6a2d504c3475909c5d7884d87` | `§35.2` (`NF4`) |
| `echo_top1000_hepg2_union80_nf4.json` | — | `c713aec6803eef2083e251535732d2f5b85d2709a2f3117cdbe5b20150d5b288` | `§35.2` (`NF4 union80`) |
| `echo_top1000_rpe1_union80_nf4.json` | — | `e3aab824f86fea0f150c5e0b90cf7fd8fc58065d363d96acf5550f2027c60592` | `§35.2` (`NF4 union80`) |
| `jaccard_hepg2_35.json` (`bf16`/`NF4`) | — | `135d3f269a635529bf37833419b9d65509cd8a8c37cca7a82d35250394a73b65` | `§33.1` |
| `jaccard_rpe1_39.json` (`bf16`/`NF4`) | — | `8e718eef60ec98cffa7e51c1e397e5dd1c334413360bb6ad80d9e146047288c9` | `§33.1` |
| `precision_jaccard_tahoe_n95.json` | — | `9c518a61e7bd586727a1e611dda6777752eec7eb79ea7a41f64fffca2dce3721` | `§33.1` (cabecera `k562` por defecto) |
| `precision_jaccard_canonical_n95.json` | — | `4da67654b67ffd528d5f8ec6c2c1f4f8264d0da5b97a2362bc406572bf832aed` | `§33.1` (cabecera `k562` por defecto) |
| `depmap_strata_hepg2.json` | — | `fe002eff05410b0c09293641d1689ae727d606db5cf59eb954ced317c3b8f868` | `§35.4` (sin `delta_l2`) |
| `depmap_strata_rpe1.json` | — | `14ac228a32d4d768cb0223a029cbd2ec39862da9da558f2512b80561f5bf2f41` | `§35.4` (`RPE1-SS6`, sin `delta_l2`) |

**Entradas locales del Hub (`AUDIT §A3` / `B5`) — snapshot caché `google/cellgemma-e4b @ 6212145e0131d3744171739ea5232afc6aaa7c76`:**

| Archivo | Bytes | SHA-256 | Notas |
| :--- | ---: | :--- | :--- |
| `controls_sample.json` | 65,185,883 | `3b8508d709bff931693c7b917a8bee043f42a37cd3e4fe1d0d99ded6516dd935` | Entrada `§31` nivel A (caché HF local) |
| `decoders/k562/mean_delta_global.json` | 590,062 | `4ad1790a79ce45ee77a1b6b6d022492433d4837a11a8b2e758e969acbfb3d69c` | Entrada `§31` nivel A |
| `decoders/tahoe/mean_delta_global.json` | 680,602 | `a1aede845f37e3273573fcbc54173c479289d1486172c8796ca3c7063fba8407` | Entrada `§31` nivel A |
| `decoders/hepg2/mean_delta_global.json` | 583,532 | `79b681429218747d545b09438ca754dde8afe66d70272c8616f82180c2079b9b` | Entrada `§31` nivel A |
| `decoders/rpe1/mean_delta_global.json` | 586,577 | `80e68a676f77a998e989ab1b822a4a807de0ef860c3bf2e48cf358470dfd7bc3` | Entrada `§31` nivel A |
| `shared_data/hepg2_controls_sample.json` | 512,553 | `8386db94d25672a6040142fb1680d339070e5a3cae2a72f2d43eac1c92a6646f` | Versionado en el repo |
| `shared_data/rpe1_controls_sample.json` | 421,040 | `100633de7044091c416e39a0314b2fe4a8534ad764ca4928ae9fc829397906cf` | Versionado en el repo |

*Nota `B5`: `biolab/cellgemma.py:362–364, 392` aún invoca `hf_hub_download(model_id, filename)` sin `revision=` (archivo congelado; se fijará en PR independiente). Nota `N6`: los SHA-256 de `precision_jaccard_tahoe_n95.json` y `precision_jaccard_canonical_n95.json` certifican los bytes literales incluyendo la cabecera por defecto `dataset='k562'` (las rutas internas confirman Tahoe).*

**Informes `invariant_echo_audit.py` segunda corrida (PR #141, `4d79fc2`):**

| Informe | SHA-256 |
| :--- | :--- |
| `echo_umbral_k562_bf16.json` | `334647687c09be3d3612a7e3fc21752d003174da3abea23e8ef035634e755bcb` |
| `echo_top_k562_bf16.json` | `f788ae7671f477702de75568fca209ae511a291e36ac15b92ecfc2ae5820a655` |
| `echo_umbral_tahoe_nf4.json` | `bbc253749b21a02b40c80457b8cf1418450eb9049909faadfce73c5b4f562568` |
| `echo_top_tahoe_nf4.json` | `2d461e0f47acd10ab95be5114818e154ee33b34c4611323ec323d661cbe97136` |
| `echo_umbral_hepg2_inter35_bf16.json` | `ed54840bafa1eaca15db8d4a2d925b40dce06bc1b3fe8910637272f9d401cc59` |
| `echo_top_hepg2_inter35_bf16.json` | `e31f9bbd419825e6d2a4135bcf7571680e00953c42642d63e0773391b360b183` |
| `echo_umbral_hepg2_inter35_nf4.json` | `b5b76db31716b0b3ec69335c22b88a04fe771d553e333ad5e59836f6f3da9e30` |
| `echo_top_hepg2_inter35_nf4.json` | `423f854e60bde1c6b9c9c4af1ad30b6e037ac179f95d77c4eb6587ed5c6c451d` |
| `echo_umbral_rpe1_inter39_bf16.json` | `7443f3150a9e1bfe2fe51e7da2d3398914cb642488cd4020177cb5820a1995de` |
| `echo_top_rpe1_inter39_bf16.json` | `9843ea766075043b1fea2b1b0dbb6fa8c2ec9d3cda25b2a57b803ad0bd9e4598` |
| `echo_umbral_rpe1_inter39_nf4.json` | `c2e229cbadf71acce45cebd3774faaae2dfa81cf3425d5227195338f92ebea35` |
| `echo_top_rpe1_inter39_nf4.json` | `c5c7940758710faa01175e7b93ef258b25d452c768a3aac23b3af454fed9e0d4` |
| `echo_umbral_hepg2_union80_nf4.json` | `a1a4bc26e0d344e82663e16a11644ff5a6b4e9b9376c07a0305533005e793b78` |
| `echo_top_hepg2_union80_nf4.json` | `8acfba0a5bb6f53cb51dc8e8c215c5bdef77aa75bbb9a63537070a5b2e2f5b83` |
| `echo_umbral_rpe1_union80_nf4.json` | `6b140b5df2cc1736f68119b2f6a89b8361db146a28fb7daeb91e9af86d76eeda` |
| `echo_top_rpe1_union80_nf4.json` | `7c48d2ae85450f2db43d021695abb1d1f47318a6ada0db85e086bcbf4f78a1ca` |

## 36. Cierre CPU `v1.5-prep`: `tahoe_bf16` en `§31`/`§32` y migración `read_truth()` (2026-12-25)

### 36.1 `tahoe_bf16` (`n = 95`) — `RISK §31` nivel B (`bf16 m = 4` completo)

Ejecutado con `scripts/decoder_floor_audit.py level-b` sobre `holdout_tahoe_bf16_full` (`95` JSONs) y `tahoe_a549_5uM_truth.parquet` (`SHA-256 da5dda39…0f35d`). La familia `bf16` queda completa con **`m = 4`** (estrictamente separada de `NF4`):

| Dataset (`bf16`, `m = 4`) | `n` | Asimetría med | IQR | Wilcoxon `p` | `q_BH` (`m = 4`) | `rho` (recorte vs margen) | `frac_clip` med |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `k562_bf16` | 61 | `+0.5572` | `[+0.1028, +0.7480]` | `3.939e-13` | **`7.878e-13`** | `+0.5981` | `0.007` |
| **`tahoe_bf16`** | **95** | **`+0.1937`** | `[+0.0382, +0.3706]` | **`1.848e-15`** *(exacto)* | **`7.392e-15`** | **`+0.3280`** | `0.0267` |
| `hepg2_inter35_bf16` | 35 | `+0.0791` | `[+0.0108, +0.1676]` | `0.0052` | **`0.0069`** | `+0.3432` | `0.039` |
| `rpe1_inter39_bf16` | 39 | `+0.0263` | `[-0.0181, +0.1242]` | `0.0374` | **`0.0374`** | `+0.3253` | `0.105` |

Todas las `rho(recorte, margen)` en `bf16` (`4/4`) siguen siendo **positivas** (signo opuesto al predicho si el suelo en cero explicara los fallos).

### 36.2 `tahoe_bf16` (`n = 95`) — `RISK §32` / `§32.7` (arnés PR #141)

| Informe | `n` | Modo | Veredicto | `c2` (`ratio`) | `g_excl / g_orig` | `q4 / q3 (act.)` | `c5` med (`<15%`) | `dir0 / dir1` solape (azar) |
| :--- | ---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `echo_umbral_tahoe_bf16` | 95 | `umbral` | **`CONSENSO_INDEPENDIENTE`** | `SI` (`0.977`) | `+0.0531 / +0.0543` | `0.0083 / 0.0063` | `273.5` (`0.0%`) | `0.35% / 0.32%` (`0.00%`) |
| **`echo_top1000_tahoe_bf16`** | **95** | `top` | **`CONSENSO_ES_ECO`** | **`NO` (`0.118`)** | `+0.0064 / +0.0543` | `0.6401 / 0.4815` | `79.5` (`0.9%`) | `70.41% / 67.82%` (`3.57%/3.68%`) |

**Hallazgo clave:** incluso bajo el arnés corregido de `PR #141` (`ratio <= 1/3`), `echo_top1000_tahoe_bf16` devuelve **`CONSENSO_ES_ECO`**: en `0→1` la ganancia cae de `+0.0614` a `+0.0194`, y en `1→0` pasa de `+0.0472` a **`-0.0066`** (`signo_discrepa_entre_mitades = true`). Es la evidencia más directa hasta ahora de que en **Tahoe A549 (`bf16`)** la mayor parte de la ganancia del consenso sobre una lista amplia (`top-1000`) vive dentro de genes repetidos entre fármacos, mientras que bajo el umbral extremo (`≥ 90 %`, `|INV| = 1`) la ganancia sobrevive íntegra (`97.7 %`).

**SHA-256 de los 3 informes nuevos:**
- `level_b_tahoe_bf16.json` (`40,351 B`): `df8891a58272584c9191826e829f005ebc320327539b9ea3cd04bb7147da1773`
- `echo_umbral_tahoe_bf16.json` (`87,842 B`): `c65ed09c28cbb6640f6dfaa8717f79d299b114ed3bf611e7d53451548ffb0595`
- `echo_top1000_tahoe_bf16.json` (`89,141 B`): `a13655865ff77213667cc192d10d149acefda5cf6a79f4e358184a47e881c946`

### 36.3 Migración `read_bulk_truth()` → `read_truth()` en 10 scripts

Se migraron los 10 scripts pendientes (`confirm_truncation.py`, `margin_by_cell.py`, `module_response_eval.py`, `named_gene_enrichment.py`, `named_genes_accuracy.py`, `normalized_recovery.py`, `select_effect_targets.py`, `sign_flip_eval.py`, `source_phrase_effect.py`, `truncation_sweep.py`) al despachador `biolab.truth_bulk.read_truth()`. `673 passed`, `ruff check` y `ruff format --check` en verde.

## 37. Cierre `v1.4` final: cabeceras `--dataset tahoe` de Jaccard (`N6`) y sincronización `PR #142` (2026-12-25)

1. **Re-ejecución de `precision_jaccard_paired.py` con `--dataset tahoe` (`N6`):**
   - `precision_jaccard_tahoe_n95_fixed.json` (`n = 95`, `dataset = "tahoe"`, `pair_by = "cell"`, `replicas sin pareja = 0`): `intra_bf16 = 0.5630` (`n = 285`), `intra_nf4 = 0.5496` (`n = 284`), `inter = 0.4842` (`n = 1138`), `q_bf16 = 6.752e-7`, `q_nf4 = 3.804e-5`. `SHA-256 = 44ba2a4a7597f72fce9c09a6eed22b84860f643e4b5135e9172229cfcead0936`.
   - `precision_jaccard_canonical_n95_fixed.json` (`n = 95`, `dataset = "tahoe"`, `pair_by = "cell"`, `replicas sin pareja = 0`): `intra_bf16 = 0.6555` (`n = 285`), `intra_nf4 = 0.6283` (`n = 285`), `inter = 0.6080` (`n = 1140`), `q_bf16 = 2.430e-8`, `q_nf4 = 0.0567` (NS). `SHA-256 = 1c76787db0cb4e27d04683e7128ad055d8e0a993d8438e6e7d47d5cc372295a8`.
   - Los JSONs originales con cabecera por defecto `dataset='k562'` se conservan intactos como registro histórico (`§35.5`).
2. **Sincronización de `PR #142` (`§36`) en `PREPRINT_DRAFT.md`, `README.md`, `AUDIT.md` y Virtual Cell Studio:** incorporados `tahoe_bf16` (`bf16 m = 4` en `§31` y `CONSENSO_ES_ECO` en `top-1000`, `ratio = 0.118`) y la migración completada de los `10` scripts a `read_truth()`.
3. **Metadato `Author` en PDF:** `<meta name="author" content="Luis Fernando Felix Gonzalez" />` ya está presente en `scripts/build_preprint_pdf.py:931` (HeadlessChrome no mapea esa etiqueta al diccionario `/Info` del PDF).

---

## 38. Anexo de reconciliación `v1.4 -> v1.5` (0 GPU, solo lectura, 2026-12-29)

Anexo estrictamente aditivo (las secciones `§1–§37` permanecen intactas) que consolida las verificaciones sobre los JSON locales en disco, las definiciones del arnés y las brechas declaradas como `BLOQUEADO_ARCHIVO_AUSENTE`:

### 38.1 Multiplicidad separada por precisión (`K562 bf16 m = 1`; `HepG2/RPE1 NF4 m = 2`) del endpoint primario CRISPRi y contraste contra `Table A.5` / `Table A.9` (`[paper M.2.2, Table M.4]`)

En `cellgemma-report.pdf` (`doi:10.64898/2026.12.02.770332v1`), las tablas `Table A.5` y `Table A.9` reportan la **media (± s.e.m.)** de `Pearson Δ` calculada sobre **micro-pseudobulks de `k = 3` células** agrupadas por `k`-means balanceado en espacio PCA de 50 dimensiones (`Section M.2.2`, `Table M.4`; profundidad objetivo `12,142` seguida de `log1p`). Nuestra auditoría evalúa una fila de verdad por condición (`log_of_mean` en `K562_gwps_raw_bulk_01.h5ad`; `mean_of_log` sobre todas las células de la condición en `nadig24_hepg2_preprocessed.h5ad` y `replogle22_rpe1_preprocessed.h5ad`) y reporta la **mediana no paramétrica** de las diferencias pareadas por diana. Respetando estrictamente `RISK §5.1` (sin mezclar `bf16` y `NF4` en la misma familia BH-FDR), la prueba primaria prerregistrada (prueba exacta binomial bilateral de signos) se reporta en dos familias separadas: **`K562 bf16` (`m = 1`, `p` crudo = `0.0099`)** y **`HepG2 + RPE1 NF4` (`m = 2`, `q_BH = 0.0819 / 0.3368`)**. Una familia homogénea `m = 3` en `bf16` queda **`BLOQUEADO_ARCHIVO_AUSENTE`** hasta leer `out/confirmacion_{hepg2,rpe1}_bf16.json`.

| Línea CRISPRi | Familia FDR (precisión) | `n` | Margen mediano `[Q25, Q75]` (IQR) | Victorias | Signo exacto bilateral `p` | `q_BH` (familia) | Wilcoxon bilateral `p` (método) | Publicado `Table A.5`/`A.9` (`CG − MS`, media `k = 3`) | Razón / relación |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `K562` (`confirmacion_tope400.json`) | `bf16` (`m = 1`) | 61 | **`+0.0144`** (`+0.01443`) `[-0.0021, +0.0311]` (`0.0332`) | `41/61` | `0.009853` (`0.0099`) | — (`m = 1`, crudo `0.0099`) | `1.169e-5` (exacto, `W = 360.0`) | `0.453 − 0.337 = +0.116` | **`8.06×`** (`8.04×` sobre `+0.01443`) |
| `HepG2` (`§23.1`) | `NF4` (`m = 2`) | 35 | **`+0.0109`** (`BLOQUEADO_ARCHIVO_AUSENTE` IQR) | `24/35` | `0.040960` (`0.0410`) | **`0.0819` (NS)** | `0.0015` (`§23.1`) | `0.569 − 0.481 = +0.088` | **`8.07×`** (`0.088 / 0.0109`) |
| `hTERT-RPE1` (`§23.2`) | `NF4` (`m = 2`) | 39 | **`-0.0158`** (`BLOQUEADO_ARCHIVO_AUSENTE` IQR) | `16/39` | `0.336784` (`0.3368`) | **`0.3368` (NS)** | `BLOQUEADO_ARCHIVO_AUSENTE` | `0.605 − 0.557 = +0.048` | **Inversión de signo** (`+0.048` vs `-0.0158`) |

### 38.2 Exclusiones exactas, cobertura retenida (`IQR`), `mean-shift` canónico y `p_ρ` de `tahoe_bf16`

1. **Causas verificadas de exclusión pareada:**
   - `K562 bf16` (`61 -> 60` en `3c vs 1c`): `CDC6` presenta `n_consensus_3cells = 100` (`acc = 0.7200`, `ms = 0.7071`) y `n_single_cell_only = 0` (`single_cell_only_model_acc = null`).
   - `Tahoe NF4 M = 6` (`95 -> 94` en `eval_m6_vs_diversity_tahoe.json`): `skipped_incomplete_1x6 = ["DAIDZIN"]` (`Daidzin_5.0uM.json` produjo `5` réplicas aprovechables y `7` descartadas con `0` genes en `12` intentos en `1×6`, y `5` aprovechables `[2, 2, 1]` con `18` descartadas en `23` intentos en `3×2`).
   - `Tahoe bf16 Kekulized` (`95 -> 94` en `3c vs 1c`, `multicell_tahoe_bf16_n95.json`): `LEVOBUPIVACAINE (HYDROCHLORIDE)` presenta `n_consensus_3cells = 314` (`acc = 0.5272`, `ms = 0.5097`) y `n_single_cell_only = 0`.
2. **`mean-shift` en Tahoe RDKit canónico (`n = 95`, `mc_canonical_{bf16,nf4}_n95.json`) y desambiguación `NF4 − bf16`:**
   - `bf16` canónico (`n = 95`): `3c = 84.96 % [74.42, 90.58]` (IQR `16.16 pp`, `n_c3 = 303.0 [270.0, 344.5]`), `1c = 68.94 % [60.17, 82.05]` (IQR `21.89 pp`, `n_c1 = 118.0 [72.5, 216.0]`), `mean-shift` en `3c = 73.42 % [60.05, 86.24]` (IQR `26.19 pp`; en `1c = 73.55 % [62.06, 81.36]`), `3c − ms = +5.47 pp [+0.17, +17.46]` (`71/23/1`, Wilcoxon normal `p = 1.023e-7`, `q_BH = 2.045e-7`).
   - `NF4` canónico (`n = 95`): `3c = 86.14 % [77.85, 93.44]` (IQR `15.59 pp`, `n_c3 = 270.0 [221.0, 319.0]`), `1c = 70.97 % [63.01, 81.90]` (IQR `18.89 pp`, `n_c1 = 146.0 [85.5, 225.5]`), `mean-shift` en `3c = 72.22 % [59.43, 86.01]` (IQR `26.58 pp`; en `1c = 71.43 % [60.59, 80.83]`), `3c − ms = +6.82 pp [+1.85, +21.73]` (`77/18/0`, Wilcoxon normal `p = 3.691e-12`, `q_BH = 1.476e-11`).
   - Desambiguación `NF4 − bf16` en `3c` (`n = 95`): **`+2.22 pp`** (`[-0.46, +6.56] pp`, IC95 `[+1.02, +3.07] pp`, `66/29/0`, `W = 1037.0`, Wilcoxon exacto `p = 1.895e-6`, `q_BH = 3.790e-6`) corresponde a **SMILES Kekulized originales** de Tahoe-100M; **`+1.78 pp`** (`[-0.64, +4.26] pp`, IC95 `[+1.06, +2.83] pp`, `64/31/0`, `W = 1023.0`, Wilcoxon exacto `p = 1.417e-6`, `q_BH = 2.833e-6`) corresponde a **SMILES canónicos aromáticos de RDKit (`2026.9.3`)**.
3. **Valor `p_ρ` exacto para `tahoe_bf16` en Nivel B (`§36.1`) y prueba de `RPE1 union80` (`p = 0.5559`):**
   - Sobre `level_b_tahoe_bf16.json` (`n = 95`), `scipy.stats.spearmanr(frac_clip_consenso, margen)` arroja `ρ = +0.328010`, **`p_ρ = 1.175e-3`** (`0.0012`).
   - En `RPE1 union80` (`NF4`, `n = 80`, `3c − ms = +0.00 pp`, IQR `[-0.62, +0.63] pp`, IC95 `[-0.22, +0.00] pp`), `p = 0.555911` proviene de `biolab.recovery.wilcoxon_signed_rank` (`metodo = "normal"`, aproximación normal asintótica bilateral tras descartar `11` diferencias exactamente nulas: `n = 69` pares activos, `31` victorias, `38` derrotas, `W = 1109.0`; ausencia de diferencia significativa, no prueba de equivalencia `TOST`).

### 38.3 Tasas medidas de parada (`eos` / `density` / `gene_cap`) por lote

Extraídas directamente del campo `stop_reason` serializado por `scripts/generate_holdout_batch.py` en los 8 lotes CRISPRi locales:

| Lote CRISPRi | Precisión | Dianas | Réplicas medidas | `eos` | `density` (`cortada-densidad`) | `gene_cap` (`tope-genes`, 1,000) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `holdout_k562_oficial` (`1×6`) | `bf16` | 61 | `366` aprovechables (`366` tot.) | `146` (`39.89 %`) | `131` (`35.79 %`) | `89` (`24.32 %`) |
| `holdout_k562_cellidx` (lectura `3×2`) | `bf16` | 61 | `366` equilibradas (`488` tot.*) | `146` (`39.89 %`) | `124` (`33.88 %`) | `96` (`26.23 %`) |
| `holdout_hepg2_cellidx_bf16` (`inter35`) | `bf16` | 35 | `210` aprovechables (`210` tot.) | `28` (`13.33 %`) | `174` (`82.86 %`) | `8` (`3.81 %`) |
| `holdout_rpe1_cellidx_bf16` (`inter39`) | `bf16` | 39 | `234` aprovechables (`234` tot.) | `47` (`20.09 %`) | `167` (`71.37 %`) | `20` (`8.55 %`) |
| `holdout_hepg2_cellidx_nf4` (`inter35`) | `NF4` | 35 | `210` equilibradas (`213` tot.†) | `19` (`9.05 %`) | `189` (`90.00 %`) | `2` (`0.95 %`) |
| `holdout_rpe1_cellidx_nf4` (`inter39`) | `NF4` | 39 | `234` aprovechables (`234` tot.) | `31` (`13.25 %`) | `198` (`84.62 %`) | `5` (`2.14 %`) |
| `holdout_hepg2_union80_nf4` (`A–C`) | `NF4` | 80 | `480` equilibradas (`485` tot.‡) | `44` (`9.17 %`) | `430` (`89.58 %`) | `6` (`1.25 %`) |
| `holdout_rpe1_union80_nf4` (`A–C`) | `NF4` | 80 | `480` aprovechables (`480` tot.) | `65` (`13.54 %`) | `414` (`86.25 %`) | `1` (`0.21 %`) |

*\*Sobre las `488` réplicas totales (`4+2+2`) de `k562_cellidx_bf16`: `eos = 195` (`39.96 %`), `density = 165` (`33.81 %`), `gene_cap = 128` (`26.23 %`). †`hepg2_inter35_nf4` total (`213`, incl. `3` descartadas): `eos = 20`, `density = 190`, `gene_cap = 3`. ‡`hepg2_union80_nf4` total (`485`, incl. `5` descartadas): `eos = 44`, `density = 433`, `gene_cap = 8`.*
**Nota de esquema Tahoe:** `scripts/generate_tahoe_batch.py` serializa `['seed', 'cell_idx', 'text', 'n_new_tokens', 'seconds', 'tokens_per_s', 'usable', 'n_genes_usable']` y **no** guarda `stop_reason` (tasas de réplicas aprovechables/intentos: `tahoe_kek_bf16` `570/570`, `tahoe_kek_nf4` `569/597`, `tahoe_1x6_nf4` `569/579`, `tahoe_can_bf16` `570/570`, `tahoe_can_nf4` `570/571`).

### 38.4 Definición formal de `ratio` y `q_activas`, trazabilidad de commits/DOIs y `BLOQUEADO_ARCHIVO_AUSENTE`

- **`ratio` (`scripts/invariant_echo_audit.py:434`):** cociente `gain_excl / gain_original`, donde `gain_original` es el promedio entre las dos mitades out-of-sample (`0→1` y `1→0`, particionadas por hash con `salt = "biolab-eco-invariante-v1"`) de la ganancia mediana pareada del consenso (`acc_c3 − acc_c1`), y `gain_excl` es el promedio análogo tras excluir el conjunto invariante `INV` estimado en la mitad opuesta (`acc_c3_sin_inv − acc_c1_sin_inv`). En `tahoe_bf16 top-1000` (`§36.2`), `gain_original = (+0.0614 + +0.0472)/2 = +0.0543` y `gain_excl = (+0.0194 + -0.0066)/2 = +0.0064`, dando `ratio = 0.1180 <= 1/3` (`c2 = NO -> CONSENSO_ES_ECO`).
- **`q_activas` (`q_bh_activas`, `scripts/invariant_echo_audit.py:912`):** valor `q` de Benjamini-Hochberg calculado únicamente sobre las **`m = 3` pruebas Wilcoxon activas** (`gain_sin_inv` [C2], `flip_c3` [C4a], `flip_top` [C4b]), tomando por prueba el `p` conservador (`max`) de las dos direcciones (`0→1`, `1→0`) y excluyendo el Criterio 1 (`exceso_frac_inv`), suspendido antes de correr (`§32.5`).
- **Reconciliación de DOIs de Zenodo y commits:** la API de Zenodo (`conceptrecid: 25264110`) confirma que **`10.5281/zenodo.25264110`** es el **DOI conceptual**, **`10.5281/zenodo.25264111`** es el **DOI de versión `v1.0`** (`2026-12-16T02:14Z`, etiquetado erróneamente como conceptual en `v1.1–v1.4`) y **`10.5281/zenodo.25292964`** es el **DOI de versión `v1.1`** (`2026-12-16T13:24Z`). Linaje en `main`: `PR #141` (`4d79fc2`) -> `PR #140` (`c2d5c32`, `§33–§35`) -> `PR #142` (`f3fed65`, `§36`) -> `PR #143` (`0b304b1`, `§37`). El hash `0dbbf7e3beac` (leído como `dbbf7e3beac` por OCR debido al cero punteado de `DejaVu Sans Mono`) pertenecía a la rama borrador `fix/v1.4-prose-sync` (`PR #144`, cerrada sin mergear al abrir `v1.5`).
- **Archivos declarados `BLOQUEADO_ARCHIVO_AUSENTE` en el entorno Linux de auditoría (residen únicamente en la máquina Windows del propietario):**
  1. `out/holdout_k562_cellidx_nf4/*.json` (bloquea tasas de parada de `K562 NF4` y `precision_jaccard_paired.py` en `K562`).
  2. `out/decoder_floor_reports/level_b_k562_nf4.json` y `out/decoder_floor_reports/level_a_*.json` (medianas registradas en `§31.5–§31.6`; IQR por diana de `k562_nf4` ausente localmente).
  3. `out/confirmacion_hepg2_nf4.json`, `out/confirmacion_rpe1_nf4.json`, `out/confirmacion_hepg2_bf16.json`, `out/confirmacion_rpe1_bf16.json` (medianas `+0.0109` y `-0.0158` registradas en `§23.1–§23.2`; IQRs por diana de `Pearson Δ` en `HepG2`/`RPE1`, `p` Wilcoxon de `RPE1` y familia homogénea `bf16 m = 3` ausentes localmente).

### 38.5 Notas fechadas de auditoría `v1.5` (2026-12-30)

- **Jerarquía `umbral` / `top-1000` fijada *post-hoc* (`RISK §32.2`):** el prerregistro original (`§32.2`) definió ambas variantes (`umbral >= 90 %` y `top-1000`) en pie de igualdad sin designar a `umbral` como primario ni a `top-1000` como diagnóstico secundario; la jerarquía interpretativa entre ambos modos fue establecida *post-hoc* tras observar los resultados, por lo que `PREPRINT_DRAFT.md` §3.13 presenta ambos con ese matiz explícito.
- **Reubicación de línea en `scripts/build_preprint_pdf.py` (`RISK §37` punto 3):** tras la incorporación de `_normalize_scientific_glyphs` y `check_extracted_text` en `PR #149`, la etiqueta `<meta name="author" content="{safe_author}" />` referenciada originalmente en `RISK §37` punto 3 como `scripts/build_preprint_pdf.py:931` se ubica ahora en `scripts/build_preprint_pdf.py:1027`.


