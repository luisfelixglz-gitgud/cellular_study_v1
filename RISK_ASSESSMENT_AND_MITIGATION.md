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
| **R3** | **Panel de genes pequeño** | Medio | El panel es `min(CELLGEMMA_N_GENES, genes del perfil)`: con 29 genes por linaje en el perfil actual, se modelan **29**, no 1000. El prompt sí incluye contexto STRING (hasta 200 aristas). | Documentar en cada informe el tamaño real del panel. Ampliar el perfil basal con fuente (p. ej. expresión de CCLE/DepMap) es un cambio de salida: sube `DATASET_VERSION`. |
| **R4** | **Falsa dinámica multiturno** | Medio | CellGemma predice un estado post-perturbación estático; `HomeostasisState` encadena turnos. | `biolab/analytics.py` reporta por separado los turnos de descanso (`turn_kind="rest"`) y el colapso homeostático (`homeostatic_collapse`), para detectar oscilaciones artificiales. |
| **R5** | **Contaminación o exposición temprana** | Crítico | Hasta el PR D, un cliente que no declara nada cuenta como ciencia (`DESIGN.md`, "Límite de seguridad"). Además, `data/` puede contener filas de versiones anteriores. | Servidor solo en `127.0.0.1` hasta mergear el PR D (origen decidido por el servidor; ver `DESIGN.md`). El análisis lee solo `BIOLAB_DATASET_DIR` (nunca `data/` entero, que incluye `data/playtest`) y filtra por la `DATASET_VERSION` vigente. |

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
