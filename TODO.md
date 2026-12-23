# TODO

Prioridades: **CRITICA** bloquea abrir el juego a terceros · **ALTA** siguiente
fase · **MEDIA** mejora sin bloqueo. Detalle en `DESIGN.md`.

## Hecho (2026-12-10)

- [x] PR A (#9): suelo de atenuacion, dosis acotadas, fototoxicidad por union,
      validacion de entrada. `DATASET_VERSION` 2.1.0.
- [x] PR A' (#10): `turn_duration_s`, `cell_density`, turno de descanso e
      `idle_turns`, solo hormonal sin 503. 2.2.0.
- [x] PR B (#11): ruff format + I/UP/B.
- [x] PR C (#12): estado en SQLite, 409, `client_origin` y regla cero de
      playtest. 2.3.0.

## Primera corrida real en GPU (RTX 5070)

Protocolo y criterios Go/No-Go en `RISK_ASSESSMENT_AND_MITIGATION.md`.

- [x] `requirements-gpu.txt`: indice cu128/cu130 para sm_120, `torch>=2.7`,
      `transformers>=4.56`, `bitsandbytes>=0.45.3`, orden con `--inexact`.
- [x] Puerta `n_samples >= 5` (v2.5.0). Dependabot fuera de la pila GPU.
- [ ] **CRITICA** R0: `scripts/gpu_first_load.py` en la RTX 5070 (Hub, version
      de transformers, carga NF4, M=5 a T=0.7). Si falla por formato, alinear
      `build_prompt` con la model card.
- [ ] **ALTA** Piloto `n_samples=6`, T=0.7, linajes A549/HEK293T/HeLa/K562,
      enviado con `filter_clean=false`. Reportar mediana/IQR de `snr_median`.
- [ ] **ALTA** Comparar NF4 contra bf16 en el mismo piloto (Wilcoxon pareado
      por `combo_key`).
- [ ] **ALTA** Registrar en la fila la configuracion de carga (NF4/bf16,
      `CELLGEMMA_CPU_OFFLOAD`): hoy no consta y R1 exige comparar NF4 contra
      bf16. Cambia el esquema: sube `DATASET_VERSION`.
- [ ] **MEDIA** Definir un control positivo con cita sobre el panel de 29 genes.
- [ ] **MEDIA** Perfil basal mas amplio con fuente (hoy 29 genes por linaje;
      cambia salidas: sube `DATASET_VERSION`).
- [ ] **MEDIA** Umbral del 60 % del criterio Go/No-Go 1: provisional, sin fuente.

## Epistasis con el contrato oficial — PR posterior

Decidido por el propietario (2026-12-10): el primer lote limpio usa perturbacion
simple en K562 (opcion 1); la epistasis sigue siendo un eje importante del
simulador y se habilita en un PR aparte, una vez validado el lote individual.

Verificado en la model card oficial (leida 2026-12-10):

- [ ] **ALTA** El formato combinatorio SI esta documentado: "Combinatorial
      perturbations: Write each perturbation in full, one after another, in the
      same format you'd use for it alone" (dos entradas `Gene knockdown:`
      seguidas, cada una con su frase de `kg_sentences.json`). No hace falta
      inventar nada: `cellgemma.resolve_dataset` solo tiene que admitirlo.
- [ ] **ALTA** El decoder de los combos es `norman`, NO `k562`. Norman
      Combinatorial CRISPRa es Perturb-seq de activacion (CRISPRa) en K562 con
      pares de genes; `k562` es el decoder de CRISPRi (knockdown) de
      Nadig/Replogle. Mezclarlos cruza activacion con silenciamiento.
      Benchmark Norman (Pearson delta): 0.74 +/- 0.02 con los dos genes vistos,
      0.55 +/- 0.03 con los dos sin ver, frente a 0.53 / 0.48 de la linea base.
- [ ] **ALTA** El modo `SILENCE_FULL` del juego no es lo mismo que CRISPRa. Para
      usar el decoder `norman` hay que decidir si el combo del juego se modela
      como activacion (y entonces `AMPLIFY` es el modo que le corresponde) o
      quedarse en CRISPRi sin decoder combinatorio validado.
- [ ] **ALTA** **[paper M.7]** El prior del combo SI es la suma de los dos
      `mean_delta` de perturbacion, y entra en el prompt como campo propio
      `Mean Additive prediction:` (**[paper M.2]**), distinto del
      `Mean Global prediction:` que usa la perturbacion simple. Solo existe si
      las DOS perturbaciones simples se vieron en entrenamiento. Falta leer de
      donde sale cada `mean_delta_pert` en los ficheros del repo del modelo.
- [ ] **ALTA** Decision del propietario (2026-12-10): el contrato de entrada
      debe distinguir `modality="crispr_a"` (regimen Norman, con
      `Mean Additive prediction:` cuando los dos genes tienen prior individual)
      de `modality="crispr_i"` (knockdown simple de Nadig & Replogle), en vez de
      mezclar knockdowns con un prior de activacion. Sin implementar.
- [ ] **MEDIA** **[paper M.1.3, M.4]** El decoder es por dataset y, dentro de
      Nadig & Replogle, por linea celular: CRISPRi K562 y CRISPRa K562 son
      cabezales distintos. La profundidad objetivo de la Tabla M.4 (12 142
      Nadig & Replogle, 12 441 Norman) es por dataset, no por linea.
- [ ] **MEDIA** Riesgo del residual: si el prior del dataset ya absorbe parte de
      la respuesta compartida, el residual del juego mide la desviacion del
      modelo respecto a su propio prior, no epistasis biologica. El eje necesita
      su propia definicion antes de ser una columna del Parquet.
- [ ] **MEDIA** Preprocesado de `Source:`: la model card exige pseudobulk,
      subconjunto de genes codificantes, normalizacion por tamano de libreria y
      log1p. `shared_data/basal_profiles.json` (29 genes) no cumple nada de eso:
      los controles tienen que venir de `controls_sample.json`.

## Deduplicacion de la lista: falsar la regla (paso 3)

- [ ] **ALTA** Comparar primera frente a ultima aparicion contra el conjunto de validacion de K562.
      La regla vigente (primera) es `[hipotesis]`: coherente con que la posicion sea el rango
      `[paper Ec. M.8]`, sin verificar contra datos. Medido: ~1 % de los genes de una replica, asi
      que la diferencia esperada es pequena y el informe debe decirlo.
- [ ] **ALTA** Al conectar `cellgemma.py` al Parquet, anadir `n_duplicates` y
      `duplicate_positions` a la fila y subir `DATASET_VERSION` en ese PR.

## Exactitud frente a verdad observada — hoy no se mide

La puerta actual (`snr_median` entre replicas) mide **consistencia interna** del muestreo, no acierto
biologico: un modelo coherente y equivocado la pasa. El informe tecnico resuelve esto con un techo
empirico y una metrica relativa a el, y eso es lo que falta aqui.

- [ ] **ALTA** Conjunto retenido con verdad observada (LFC medido en Perturb-seq) para las
      perturbaciones del piloto. Sin este dato ninguna fila `is_clean` dice nada sobre acierto.
      Dependencia de datos, no de codigo.
- [ ] **ALTA** Techo empirico por division por mitades de replicas `[paper M.3.1]`: las celulas
      perturbadas observadas se parten en dos mitades, una hace de prediccion y la otra de
      referencia. Marca la concordancia maxima esperable entre muestras de la misma distribucion.
- [ ] **ALTA** Comparacion obligatoria contra la linea base `mean_delta` en todo informe de
      acierto. `[docs]` En la model card, en K562 la media de la perturbacion queda en 86 % frente
      al 88 % del modelo: si el piloto no separa esas dos, el modo cientifico no aporta sobre
      sumar un vector promedio, y ese es el Go/No-Go real.
- [ ] **MEDIA** Metricas sobre los top-K DEG `[paper M.3.3.1]`, con K en {10, 20, 50, 100}:
      `R2_DEG` (varianza explicada en pseudobulk), `MMD_DEG` (nucleo RBF, gamma = 1/K, <= 500
      celulas por condicion) y `W1_DEG` (1-Wasserstein multidimensional). Las dos ultimas exigen
      distribuciones de celulas individuales; con un unico perfil control por linea no se pueden
      calcular. Anotarlo antes de prometerlas.
- [ ] **MEDIA** Expresar el resultado como recuperacion normalizada `[paper Ec. M.13]`: 0 es
      predecir cambio nulo, 1 es el techo de replicas. Es la escala que usa el informe y la unica
      que hace comparables perturbaciones con ruido distinto.

## Modo juego y modo traslacional — separacion pendiente

`[hipotesis]` Propuesta de diseno, no decidida. Hoy `HomeostasisState` (ATP, fototoxicidad, ejes
hormonales con semividas comprimidas y las constantes 0.02 y 1e-3 marcadas **[provisional, sin
fuente]**) se aplica encima de la prediccion transcriptomica. Para cualquier uso traslacional eso
mezcla ecuaciones heuristicas sin calibrar con una prediccion que si tiene procedencia.

- [ ] **MEDIA** Modo traslacional: CellGemma sobre perfiles basales reales (`controls_sample.json`,
      `x_ctrl` + prior empirico) sin la capa heuristica encima, y modo juego como esta hoy. Dos
      salidas separadas, nunca la misma fila. Decidir si cambia `DATASET_VERSION` o si es un
      backend aparte antes de tocar codigo.
- [ ] **MEDIA** Enriquecer el prompt con las descripciones funcionales `[paper M.1.1, Tabla M.3]`:
      el informe aporta, para perturbaciones geneticas, resumenes funcionales del gen diana y
      descripcion de la linea celular (`Gene description:`, `Cell name:`, `Cell line description:`),
      que la guia de inferencia no incluye y nosotros tampoco. Decidido con el propietario
      (2026-12-11): medirlo DESPUES del conjunto de validacion y la linea base en K562, porque sin
      ellos no se puede saber si anadir campos mejora o empeora.
- [ ] **MEDIA** Atribucion de vias sobre los top-K DEG predichos (STRING ya es dependencia del
      repositorio; GO no). `[paper M.1.1]` El modelo ya se condiciona con frases de STRING a la
      entrada, asi que usar STRING tambien a la salida necesita decir en el informe que entrada y
      salida comparten fuente: no es una validacion independiente.

## Contextos y modalidades que el informe sostiene — ninguna implementada

Verificado en el informe tecnico; ninguna de estas lineas es trabajo del PR actual.

- [ ] **MEDIA** Farmacos `[docs]` `[paper Tabla M.1]`: la guia oficial documenta `Drug name:`,
      `Drug SMILES:` y `Concentration:` (en uM), y el repositorio ya los construye en
      `cellgemma.drug_text`. El informe anade `Drug description:`, `Cell name:` (identificador
      Cellosaurus, p. ej. CVCL_0399) y `Cell line description:`, que **no** construimos. Decoder
      `tahoe` `[docs]`. El control de vehiculo **no es un campo del prompt**: es como se elige el
      perfil control en el propio dataset `[paper M.2.1]`.
- [ ] **MEDIA** Donantes y cohortes clinicas `[paper M.2.1, M.2.3]`: Parse 10M PBMC y Dong PBMC
      (citocinas en PBMC de varios donantes) y TISCH2 Cohorts (20 cohortes tumorales, 11 de
      entrenamiento y 9 retenidas). Regimen 2 "Unseen Donors" y regimen 7 "Clinical Cohorts", este
      con holdout entre estudios (9 cohortes) y dentro del estudio (30 % de celulas de 11
      cohortes, Tabla A.1). La guia oficial **no nombra** estos decoders: dice que el repositorio
      de Hugging Face trae decoders para citocinas y cohortes clinicas sin listarlos `[docs]`, asi
      que su nombre exacto esta sin verificar.
- [ ] **MEDIA** Pares de farmacos `[paper M.2.1, M.2.3]`: EmeraldBay tiene terapias de combinacion
      y el regimen 6 evalua combinaciones de varios farmacos en tres niveles (ambos vistos, uno
      visto, ninguno visto). Cuidado: el informe dice que de EmeraldBay solo se usan las
      perturbaciones de molecula pequena en el entrenamiento, asi que que los pares de farmacos
      esten disponibles en inferencia esta **sin verificar**.
- [ ] **MEDIA** Fuga por analogos quimicos `[paper M.2.3]`: las particiones canonicalizan SMILES y
      retienen clases de mecanismo completas, y lo retenido en un cribado se retira del
      entrenamiento en todos los demas. Si algun dia partimos datos de farmacos, esta es la regla
      a copiar.

## Analisis

- [ ] **ALTA** `biolab/analytics.py` + `tests/test_analytics.py` (PR aparte):
      lee solo `BIOLAB_DATASET_DIR`, filtra `is_clean` y la `DATASET_VERSION`
      vigente, no inventa valores ante ausencia, FDR sobre la familia real.

## Motor

- [ ] **ALTA** Eje endocrino en segundos: hoy retardo y decaimiento estan en
      turnos de juego. Necesita semividas con fuente por hormona (cortisol,
      insulina, T3). Sube `DATASET_VERSION` si cambia las distribuciones.
- [x] PR E: `optics.duration_s > turn_duration_s` → 422; carga optica repartida
      sobre su ventana.
- [ ] **MEDIA** `ATTENUATION_FLOOR = 0.02` y `DOSE_ACTIVITY_THRESHOLD = 1e-3`:
      provisionales, sin fuente. Sustituir cuando haya dato.
- [ ] **MEDIA** `atp_deficit`, `toxic_overflow` y `cost_demanded` como columnas
      del Parquet.

## Persistencia

- [ ] **MEDIA** 409 atomico (comprobar y guardar en la misma transaccion).

## Playtest externo — PR D

- [ ] **CRITICA** Origen decidido por el servidor (token + identidad de
      Tailscale), denegar por defecto.
- [ ] **CRITICA** FastAPI y Streamlit solo en 127.0.0.1; `tailscale serve`,
      nunca Funnel; ACL de la tailnet.
- [ ] **ALTA** `principal` real en `SessionKey` y 403 si otro usa la sesion.
- [ ] **ALTA** Semaforo de GPU + 429 con `Retry-After`; cuota por probador.
- [ ] **ALTA** UI ligera (Streamlit) que envia el token `playtest` siempre.
- [ ] **MEDIA** `/docs` y `/openapi.json` ocultos para playtest; auditoria;
      copia de seguridad del Parquet cientifico.

## Despues

- [ ] **MEDIA** Backend `INFERENCE_BACKEND=replay`: releer replicas GPU ya
      verificadas desde Parquet para desarrollar sin GPU. `admits_clean=True`
      solo si la procedencia original era `cellgemma`.

## R11 — Lectura del motor sobre la salida del modelo (bloqueante, decisión del propietario)

Medido el 2026-12-12 (ver `RISK_ASSESSMENT_AND_MITIGATION.md` §4e): el panel de 29 genes no está
enriquecido en la respuesta del modelo, y con 25 de 29 genes sin señal `is_clean` rechaza la fila por
`"snr_bajo"`. Pendientes, por orden:

- [ ] El propietario elige cómo lee el motor la salida: módulos sobre los 18.238 genes (recomendado),
      rederivar el panel desde K562, o medir 3 dianas más antes de decidir.
- [ ] Medir `plan.panel_genes_in_dataset` del informe: cuántos de los 29 están en el vocabulario k562.
- [ ] Si se eligen módulos: definir cada conjunto (mitocondrial, antioxidante, receptores hormonales)
      con genes presentes en K562 y fuente, ampliar `_panel_capacity` en `biolab/homeostasis.py`, y
      subir `DATASET_VERSION` en el mismo PR que cambie la lectura.
- [ ] Repetir la medida de cobertura con la diana elegida antes de generar el primer lote.

## Aplazado hasta el Go/No-Go en GPU (2026-12-12)

El propietario fijo foco 100 % cientifico: CellGemma, modulos sobre los 18.238 genes y SNR sobre
el delta directo en knockdown simple, sin `HomeostasisState` encima. Nada de esta seccion se toca
hasta que el Go/No-Go (Normalized Recovery) este resuelto. Escrito para retomarlo sin reconstruir
el contexto.

### Impacto hoy en los resultados: nulo (verificado en el codigo, main 4a578a1)

- `scripts/calibrate_precision.py` no importa `biolab/homeostasis.py`: las corridas NF4 de MYC en
  K562 no pasan por el motor.
- Aunque pasaran: sin dosis, el bucle `for d in state.doses` deja `occupancy` en 0 para los tres
  ejes y `gain_atp`, `gain_cost`, `sens` quedan en 1.0 (neutros), `anti` en 0. Una perturbacion
  genetica pura no entra en el decaimiento hormonal ni en la ocupacion.
- Regla provisional vigente (R9, doble reloj): no mezclar filas con distinto `turn_duration_s` en
  un mismo analisis.

### R9 — escala temporal del eje endocrino

Estado: `decay_turns` insulina 2, cortisol 3, T3 6, con retardos 1/2/4, contados en TURNOS
(`turn - d.fire_turn`, `biolab/homeostasis.py`), mientras el metabolismo ya corre en segundos
(`turn_duration_s`). Consecuencia: dos filas con la misma dosis y distinto `turn_duration_s`
describen farmacocineticas incompatibles y las dos pasan el esquema.

Opciones (la decision sigue abierta):

- A) Factor global unico de compresion temporal. NO SIRVE: las proporciones reales son
  1 : ~16 : ~288 (insulina : cortisol : T3) y el motor usa 1 : 1.5 : 3. Un solo factor no puede
  arreglar una relacion equivocada entre ejes; es error de modelo, no de unidad.
- B) Semivida por eje en turnos, calibrada por separado. Arregla las proporciones pero mantiene el
  doble reloj: la fila sigue sin saber cuanto dura un turno.
- C) Segundos reales por eje (recomendada). Cierra el doble reloj. Exige subir `DATASET_VERSION`
  porque cambia las distribuciones, y un parametro `hormone_time_scale` explicito solo de juego,
  con rechazo de la fila (`is_clean=False`) cuando sea distinto de 1.0, para que la compresion
  jugable nunca contamine el dataset cientifico.

PK verificada (lista para usar cuando se retome):

| Hormona | Semivida | Fuente |
|---|---|---|
| Insulina | biexponencial: rapida 2.8 min, lenta 5.0 min, fraccion lenta 28 % | Menge et al., Diabetes 60(8):2160-2167, 2011 |
| Cortisol | 81 +/- 18 min (adultos sanos) | J Clin Endocrinol Metab 83(4):1247, 1998 |
| Cortisol | 71.2 +/- 8.6 min (n=6, bolo IV 20 mg) | Dorin et al., J Endocr Soc, 2022 (modelo 2) |
| T3 | 1.0 dia (recambio fraccional 0.68/dia) | Nicoloff et al., J Clin Invest 51(3):473-83, 1972 |

Descartada: Hindmarsh & Charmandari 2015 (76.5 min) es cohorte pediatrica con hiperplasia
suprarrenal congenita, no adultos sanos; la sustituyen las dos filas de cortisol de arriba.

- [ ] Duda abierta: `occupancy` representa nivel de hormona o efecto en el receptor? Hoy el codigo
      interpola linealmente de neutro a efecto pleno con la ocupacion, que es una lectura de
      ocupacion de receptor. Si la respuesta es "efecto", hace falta farmacodinamica (EC50 y Hill
      por eje), no solo farmacocinetica, y las semividas de la tabla no bastan.

### R10 — `cell_density`

`cell_density` es columna NO NULABLE del Parquet (`biolab/dataset.py`) y no entra en ninguna
ecuacion (el docstring de `step` lo dice). El riesgo no es el coste: invita a correlacionarla
luego con la salida, y cualquier correlacion sera confundida. Decidir entre darle una ecuacion con
fuente (quorum sensing o agotamiento del medio compartido) o degradarla a metadato declarado como
tal en el esquema.

### Estimador de capacidad de modulo (hallazgo 2026-12-12)

`_panel_capacity` (`biolab/homeostasis.py`) normaliza la MEDIA DE EXPRESION ABSOLUTA de los
miembros del panel por la mediana del perfil. Con media de valores absolutos, el miembro mas
expresado domina el modulo: en la practica `mito_capacity` la fija MT-CO1 casi en solitario,
porque es de los genes mas expresados en cualquier celula. Afecta a toda fila ya generada con las
columnas `mito_capacity` y `antiox_capacity`, modo juego incluido.

- [ ] Arreglo acordado para cuando se retome: mediana de cocientes gen a gen (cada miembro contra
      su propia referencia) en vez de media de absolutos. Cambia las distribuciones, asi que sube
      `DATASET_VERSION` en el mismo PR.

### Capacidades por módulo y receptores (foco científico, 2026-12-12)

Las capacidades (`mito_capacity`, `antiox_capacity`) son cantidades del motor de juego, no de la
ciencia, así que salen del camino científico junto con el resto de esta sección.

- [ ] Si se quiere un conjunto de genes para la capacidad antioxidante, **GO:0016209 no vale tal cual
      en K562**: incluye globinas (`HBA1`, `HBA2`, `HBB`, `MB`), que en una eritroleucemia medirían
      diferenciación eritroide, y peroxidasas generadoras (`MPO`, `LPO`, `EPX`, `TPO`, `DUOX2`,
      `PTGS1`, `PTGS2`). Clasifica por actividad enzimática, no por papel neto. El conjunto elegido
      para la **respuesta** es `HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY`
      (`shared_data/gene_sets/hallmark_reactive_oxygen_species_pathway.tsv`, 44 de 49 presentes).
- [ ] **`ATTENUATION_FLOOR`**: decisión pendiente sobre bajarlo a 1e-3, quitarlo con aviso ruidoso o
      dejarlo documentado. Medido por otro agente: en colapso severo censura el 95 % de los turnos e
      infla la atenuación 11.1×. No contamina el dataset limpio porque `is_clean()` ya rechaza por
      `homeostatic_collapse` y por `transcriptional_attenuation < 0.25`.
- [ ] **Receptores hormonales** (`NR3C1`, `INSR`, `THRB`): verificado que los tres **sí** están en el
      vocabulario del dataset k562, así que el eje tiene lectura posible cuando se retome.

## Calibración NF4 vs bf16 — cerrada, con tres cosas abiertas (ver RISK §4m)

- [ ] Recalcular las métricas de la corrida del 2026-12-12 **sobre prefijos aprovechables**: se
      midieron con las colas degeneradas dentro, antes de RISK §4j y §4k.
- [ ] Si se quiere **afirmar equivalencia** entre NF4 y bf16, hace falta TOST con margen definido de
      antemano o un IC bootstrap de inter − intra. Wilcoxon no significativo con pocas parejas no vale.
- [ ] Explicar `inter > intra` en `jaccard_topk` y `lfc_spearman` ([hipotesis]: reparto de réplicas
      degeneradas entre conjuntos de parejas). Se falsa con el primer punto.

## Para el Go/No-Go del paso 3

- [x] Contar **prefijos usables** en el informe de calibración, no réplicas con EOS (ver §4i y §4j).
      Hecho: criterio compartido en `biolab/degeneration.py`, recuento en `count_usable`.
- [x] **Parada por densidad** de repetidos durante la generación (`cellgemma.density_stopper`, activa
      por defecto, ver RISK §4k). Pendiente de medir en la próxima corrida: cuántas réplicas corta y
      cuántos minutos de GPU ahorra de verdad.
- [ ] Primer lote de knockdowns simples en K562 con M >= `MIN_SAMPLES_CLEAN` prefijos usables. Las
      dianas del piloto las elige `scripts/select_pilot_targets.py` con criterio declarado antes de
      generar (quitar las no expresadas en el control + muestreo reproducible estratificado por
      expresión). El tamaño del piloto es presupuesto de GPU y lo decide el propietario.
- [ ] `MIN_EXPRESSION` de `scripts/select_pilot_targets.py` es provisional (> 0, el mínimo defendible).
      Subirlo si se ve que los genes apenas detectados no dan señal.
- [ ] **Conjunto de K562 retenido contra el que medir.** Es lo único que no depende de código: sin
      verdad observada no hay `Normalized Recovery`, porque su suelo es el control sin perturbar y su
      techo es el split-half de las réplicas reales del dataset, no de nuestras generaciones. Decidido
      por el propietario (2026-12-12): los objetivos de test de VCC 2025 y Norman que el informe pone
      en cuarentena en las cuatro líneas de Nadig & Replogle, con verdad CRISPRi de GEO GSE264667.
      Excluir `ARID1A`, `PTPN1` y `TGFBR2`, que Norman retiene en entrenamiento, y cruzar con los
      18.238 genes del vocabulario y con `kg_sentences.json`.
- [ ] `Normalized Recovery` [paper Ec. M.13] en `biolab/analytics.py` contra ese conjunto, con suelo y
      techo medidos, como puerta real de Go/No-Go. El techo ya está: `biolab/split_half.py`
      (ver RISK §4l). Falta el suelo (control sin perturbar) y el cociente.
- [ ] Al elegir el conjunto retenido, comprobar si la verdad trae lote o pocillo por célula: si lo trae,
      el techo se mide partiendo por lote, porque una partición al azar mete variación técnica que el
      modelo no puede predecir (RISK §4l).
- [ ] Correr `scripts/build_holdout_set.py` con la lista de dianas de test de VCC 2025 para saber
      cuántos genes sobreviven a los dos cruces (vocabulario del dataset k562 y `kg_sentences.json`)
      **antes** de gastar GPU. Si quedan pocos, el problema siguiente es la potencia estadística de la
      puerta, no la generación. El contenedor de la nube no alcanza `huggingface.co` ni
      `ftp.ncbi.nlm.nih.gov`, así que esto se corre en la máquina del propietario.

## Lote del conjunto retenido (PR generate_holdout_batch)

- `scripts/generate_holdout_batch.py` genera por diana hasta `MIN_SAMPLES_CLEAN` replicas con prefijo
  aprovechable, es reanudable (un JSON por diana en `--out-dir`) y fragmentable (`--shard i/N`).
- Pendiente: el consumidor de esos JSON (paso 3). Hoy nadie los lee: `Normalized Recovery` tendra que
  tomar los prefijos aprovechables de `--out-dir` y la verdad experimental de Nadig&Replogle K562.
- Pendiente: `--max-attempts 12` es provisional. Sale de que la mitad de las replicas degeneran a T=0.7
  (medido el 2026-12-12), no de una distribucion medida del numero de tentativas hasta M aprovechables.
- Al agregar varias dianas hay que ESTRATIFICAR por `precision`: la calibracion NF4 vs bf16 no probo
  equivalencia (solo que la discrepancia inter no supera el ruido intra).

## Sesgo por dropout en la seleccion del piloto (corregido 2026-12-12)

- `scripts/select_pilot_targets.py` filtraba por la expresion de UNA celula de control
  (`controls_sample.json` -> `cells[cell_idx]`). En scRNA-seq de una sola celula un gen de expresion
  media sale 0 por dropout, asi que el filtro tiraba genes ubicuos: 22 de 96 dianas, entre ellas
  CTBP2, PIAS1, MED23, NCKAP1, ADNP, BRPF1, INO80B, NCAPH2.
- Corregido: la pertenencia la decide la TASA DE DETECCION sobre todas las celulas de control
  (`aggregate_control_cells`); la estratificacion usa la media sobre esas celulas.
- `MIN_DETECTION = 0.0` (detectado en al menos una celula) es PROVISIONAL: subirlo exige una fuente
  que diga a partir de que tasa un gen cuenta como expresado en K562.
- Pendiente: la seleccion de 20 del 2026-12-12 12:0xZ salio del criterio viejo. Hay que rehacerla con
  el criterio corregido. Las replicas ya generadas NO se pierden: el piloto es un subconjunto del
  conjunto retenido de 96 y cuentan igual.

## Resumen del lote retenido (scripts/summarize_holdout_run.py)

- Contesta sin GPU: motivos de parada por replica, distribucion de `degeneration_start` frente a
  `MIN_SEGMENT`, longitudes de prefijo y cobertura por gen (R8: en cuantas replicas aparece cada gen).
- Reconstruye el motivo de parada en ficheros anteriores a RISK 4n, donde `truncated` mezclaba el tope
  de tokens con el corte por densidad.
- Pendiente de decidir con sus numeros: si `degeneration_start` se amontona cerca de `MIN_SEGMENT`,
  el umbral esta cortando prefijos legitimos y hay que revisar THRESHOLD/MIN_SEGMENT.
## R15 (SNR fabricado) — pendientes

- `replicate_snr` con M < 2 devuelve ceros en vez de NaN: mismo tipo de valor inventado que se
  acaba de quitar para sd=0. No afecta a la puerta porque esas filas caen por `MIN_SAMPLES_CLEAN`.
- Pendiente de otro hilo y sin tocar aqui: `CellGemmaSampler.sample_delta` no usa `usable_prefix` ni
  la parada por densidad, asi que decodifica la cola degenerada; y `n_duplicates` /
  `duplicate_positions` siguen sin llegar al Parquet pese a RISK 4c.
- El LFC decodificado va contra `controls.cells[cell_idx]`, UNA celula (mismo dropout que el PR 45) y
  en escala log1p natural, frente al `log2_fold_change` de Arc: hay que fijar la conversion antes de
  calcular Normalized Recovery.

## Alineacion con el informe (R16 y lo que queda)

- HECHO: tope de 1.000 ranuras de gen y prefijo aprovechable tambien en `CellGemmaSampler`.
- PENDIENTE, bloqueado por una comprobacion: el prior. El informe asigna `Mean Cell Line` a
  "gen no visto en linea vista" [paper Tabla M.2, casilla 4; ejemplo de K562 en Tabla M.3], y nosotros
  mandamos `Mean Global prediction:` con `MEAN_GLOBAL_TASK_ONE_HOT` (posicion 7 de 8). Hay que ver si
  `google/cellgemma-e4b` publica un `mean_delta_cell*` para k562. Si existe, el piloto de 120 replicas
  esta en el regimen equivocado; si no, nuestro NR es un LIMITE INFERIOR del publicado y se declara.
- PENDIENTE: variar `cell_idx` entre replicas. Hoy las 6 comparten `Source:`, asi que miden solo ruido
  de muestreo y cero variacion de estado celular, y `y_pred` no estima la media poblacional que pide
  la metrica [paper Ec. M.3].
- PENDIENTE: metricas del informe para la casilla "Unseen Gene: K562" (Pearson Delta primaria,
  DEG R² k=20 secundaria) con techo prestado 0.902, declarado como prestado.

## Normalized Recovery (primer numero)

- `biolab/recovery.py` (solo numpy) y `scripts/normalized_recovery.py` ya calculan Pearson Delta,
  DE Spearman LFC sobre los DEG significativos, el mean-shift como competidor y el NR con techo
  prestado. Falta correrlo: hace falta `de/K562.parquet` de `arcinstitute/PIE_replogle_nadig_essential`.
- PENDIENTE: DEG R² k=20 como secundaria. Necesita perfiles de expresion ABSOLUTA de la verdad
  (`target_mean`/`ref_mean` del parquet), que no estan en la misma normalizacion que el informe
  (12.142 + log1p). Hay que resolver esa escala antes, o declarar que el R² no es comparable al .948.
- PENDIENTE: techo split-half propio. Necesita celulas (bucket requester-pays). Mientras, el techo es
  prestado y el informe de salida lo dice.

## Elegir la verdad para el Normalized Recovery (CRITICA, bloquea el Go/No-Go)

Medido el 2026-12-12 (ver RISK §4q): solo 3 de las 20 dianas del piloto están en
`de/K562.parquet` de `PIE_replogle_nadig_essential`, y el mean-shift saca ~0 donde el informe
publica 0.337. Dos cosas que decidir, las dos del propietario:

1. **Qué verdad.** La casilla "Unseen Gene: K562" del informe se mide sobre los cribados
   genome-scale de Nadig & Replogle [paper M.2.1], no sobre la librería esencial. Falta una
   tabla de DE de K562 a escala genómica, o rederivar el conjunto retenido desde la verdad
   disponible, aceptando que el modelo pueda haber entrenado con esas perturbaciones.
2. **Qué escala.** Está implementada la conversión del log2FC a la diferencia de log1p del
   informe (`recovery.truth_delta`), con sus dos límites declarados. La alternativa, si la
   conversión no basta, son métricas de rango.

Pendiente aparte: DEG R² k=20 necesita los perfiles absolutos de la verdad en la
normalización del informe (12.142 + log1p), que la tabla de DE no trae.

## Verdad genome-wide: lo que queda abierto (ALTA)

- El techo del NR sigue PRESTADO (0.902). El propio necesita el split-half sobre células, que están en
  el bucket requester-pays. Con `K562_gwps_normalized_singlecell_01.h5ad` (65,8 GB en figshare) se
  podría calcular, pero no antes de tener el primer Go/No-Go.
- Las 3 dianas de las 96 que el pseudobulk no cubre quedan sin verdad: hay que nombrarlas en el informe
  cuando se amplíe el lote de 20 a 93.
- `core_control` no se usa por defecto. Si el propietario decide usarlo, se declara en el informe:
  cambia el control y por tanto todos los deltas.

## Antes de añadir variables propias (CRITICA)

1. Correr `scripts/replicate_consistency.py` sobre el piloto: separación intra − inter positiva en las
   cuatro métricas. Sin GPU. Es condición necesaria y no suficiente (RISK §4t).
2. Cerrar el acierto con 8-10 dianas esenciales con efecto del split oficial de K562, o declarar en
   todas partes que se apoya en n = 1.
3. R11 y R12 siguen siendo el bloqueo real de las variables: el panel de 29 genes no lo puebla el
   modelo (25 de 29 nunca se nombran) y el SNR sobre el residual es idénticamente cero en perturbación
   simple. La lectura por módulos sobre el vector completo de 18.238 genes es lo que convierte el delta
   en variables observables.

## Lote de 25 dianas con efecto (en curso)

- Criterio y selección: `scripts/select_effect_targets.py` (RISK §4v). Poder: RISK §4u.
- Pendiente de decidir ANTES de ver el lote: si el criterio primario es la prueba de signos exacta o
  el Wilcoxon de rangos con signo. Elegirlo después de ver los números es elegir el que gana.
- `energy_test_p_value` es proxy del Score ≥ 3.7 del benchmark, no la misma cantidad. Si el lote sale
  con pocas dianas, la alternativa es el split oficial `arcinstitute/PIE_splits`
  (`replogle_wdataset/unseen_pert/k562/test.json`), que hay que bajar a mano: huggingface.co está
  bloqueado en el contenedor.
- El lote nuevo usa su propio `--out-dir`. No apuntar `normalized_recovery.py` al directorio del
  piloto cuando esto termine.
- `contract_mismatch` en `select_effect_targets.py` solo mira `max_genes` y `max_new_tokens`. Si el
  contrato cambia otra vez, hay que añadir el campo ahí o la guardia deja pasar ficheros viejos
  (RISK §4w).
- Variar `cell_idx` entre réplicas en el lote SIGUIENTE al de 25: cambia el contrato, así que no se
  puede mezclar con lo ya generado. Con cell_idx fijo la reproducibilidad sale optimista y el acierto
  conservador (el `Source:` del modelo depende de una célula con dropout; el mean-shift no depende de
  ninguna).

## Después del No-Go del lote de 25 (RISK §4y)

Por orden de coste y de lo que descartan:

1. **Etiqueta del prior** (barato, sin GPU para decidirlo): el prompt manda `Mean Global prediction:`
   donde la Tabla M.3 usa `Mean Cell Line prediction:`. Falta el índice del one-hot de Mean Cell Line,
   que el informe no publica; sin él no se puede cambiar sin inventar una constante.
2. **Descripciones de gen y línea celular en el prompt** [paper M.1.1]: es la diferencia documentada
   más grande con el entrenamiento. Requiere regenerar (sube el contrato).
3. **Variar `cell_idx` entre réplicas**: también cambia el contrato, así que va con lo anterior.
4. Nada de esto se toca de uno en uno sin decidir antes si el objetivo sigue siendo igualar el
   benchmark o pasar a leer variables sobre los genes nombrados, que es lo que el propietario quiere.

## Blindaje de los resultados del lote de 25 (2026-12-13)

Las limitaciones estan enumeradas en `RISK_ASSESSMENT_AND_MITIGATION.md` seccion 5. Lo que falta por
hacer, por coste:

- [ ] **Bloque B, sin GPU**: correr `scripts/official_split_coverage.py` para medir la interseccion
      entre el split oficial de k562 (`arcinstitute/PIE_splits`,
      `replogle_wdataset/unseen_pert/k562/test.json`) y `de/K562.parquet` de
      `PIE_replogle_nadig_essential`, que trae `p_adj`. Cierra a la vez los puntos 4 y 5 de la seccion
      5: conjunto retenido del propio informe y significacion real en vez de nuestro sustituto por
      magnitud. Si la interseccion es suficiente, el lote siguiente va sobre ella.
- [ ] **Prompt completo** [paper M.1.1, Tabla M.3]: descripciones funcionales de gen y de linea
      celular. DECISION DEL PROPIETARIO pendiente: de donde salen esos textos (resumenes de NCBI Gene y
      tripletes de STRING es lo que describe el informe) y con que cita. ~6 h de L4 para regenerar 25.
      Es el punto 2 de la seccion 5 y el que mas credibilidad recupera.
- [ ] **Variar `cell_idx` entre replicas** (punto 6 de la seccion 5): cambia el contrato del fichero,
      asi que obliga a regenerar el lote entero. Va junto con el prompt completo, no por separado.
- [ ] **One-hot del prior** (punto 3 de la seccion 5): bloqueado, el informe no publica el orden de las
      8 posiciones. Queda declarado. NO se prueban las 8 para quedarse con la mejor.
- [ ] **Techo split-half propio** (punto 7): necesita las celulas individuales, bucket de pago por
      peticion. Sigue prestado el 0,902 publicado.
- [ ] **Paneles muertos** (punto 9): `ANTIOX_GENES` y `CYTOKINE_GENES` no tienen lectura en K562 (medido:
      GSTM1 0/25, SOD2 0/25, TNF 0/25 dianas). Sustituir el antioxidante por
      `HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY`, que ya esta en `shared_data/gene_sets/` con su cita.
      El de citocinas necesita un conjunto con procedencia, no tres genes de libro.
- [ ] **`_panel_capacity`**: media de absolutos -> mediana de cocientes gen a gen (ya anotado arriba).
      Sin esto `mito_capacity` la fija MT-CO1 en solitario. Sube `DATASET_VERSION`.

---

## Estado tras cierre de validación y limpieza científica (2026-12-15, `main` en `b5f8044`)

- [x] **Fase de validación K562 (§7.1–§7.4) cerrada y documentada en `RISK_ASSESSMENT_AND_MITIGATION.md` §15**
      (`margin_by_cell.py` en `bf16` y `nf4`, `deg_r2.py` $k=20$, `source_phrase_effect.py`,
      `nf4_vs_bf16_paired.py`; PRs #87–#90).
- [x] **Limpieza a enfoque 100 % científico (PR #91):** eliminados `game_backend/`,
      `05_photobiology_engine/`, `biolab/homeostasis.py`, `biolab/photobiology.py`, `schema/` y sus
      tests. Todos los ítems anteriores de servidor, SQLite, homeostasis y fotobiología quedan
      **cerrados por alcance**.
- [x] **Variables científicas (PRs #93–#95):** precisión en genes nombrados (`named_genes_accuracy.py`),
      respuesta por módulos biológicos (`module_response_eval.py`) y consenso multicelular
      (`multicell_consensus_filter.py`).

## Roadmap de blindaje biomédico (2026-12-15)

- [x] **Paso 1 (PR #97, GO):** Confusor mitocondrial (`MT-*` / ribosomales) — señal parcial en
      `non_mito_non_ribo` confirmada ($\rho_{\text{partial}} = +0.4179$, $p = 0.0039$, $n = 48$).
- [x] **Paso 2 (PR #98, GO):** Precisión de reversión de signo frente a `mean-shift` (`top50_named`:
      73.21 %, $q = 0.0033$; `consensus_3cells`: 57.14 %, $q = 0.0106$).
- [x] **Paso 3 (PR #99, GO):** Estratificación por fuerza del efecto (`delta_l2` `lower_half` vs
      `upper_half`).
- [x] **Paso 4 (cerrado — `README.md`, `RISK §22–§27`):** Validación multi-tejido en **HepG2** (35 dianas
      oficiales `PIE_splits`, `NF4`, 3 células reales `non-targeting`, 6 réplicas). Evaluado con
      `nadig24_hepg2_preprocessed.h5ad`.
- [x] **Paso 4b — Blindaje `NF4` vs `bf16` (auditoría centinela, cerrado — `README.md`, `RISK §22–§27`):**
      Auditoría centinela pareada `NF4` vs `bf16` completada en HepG2 (`sign_agr = 99.88 %`) y
      RPE1 (`sign_agr = 100.00 %`) con `scripts/nf4_vs_bf16_paired.py`.
- [x] **Paso 4c — Célula sana (RPE1, cerrado — `README.md`, `RISK §22–§27`):** Controles reales y
      39 dianas oficiales evaluadas en RPE1 (línea no tumoral) para validar generalización fuera de cáncer.
- [x] **Paso 5 — Tahoe (cerrado — `README.md`, `RISK §22–§27`):** Validación en fármacos (**Tahoe-100M**
      A549, `n = 95` a `5 µM`). *Pendiente por separado:* DILIrank FDA y células primarias sanas (**Parse** PBMCs).
- [ ] **Cobertura ampliada (opcional por lotes `--shard`):** Tras cerrar HepG2 + RPE1, ampliar
      K562 con 150–200 dianas aleatorias estratificadas del split oficial de 838 para cerrar
      cualquier objeción de sesgo de intersección.


## Eco invariante del filtro de consenso (RISK §32, 2026-12-22)

- [x] **Prerregistro escrito y aprobado antes de calcular** (`RISK §32`), con los cinco criterios, sus
      zonas indeterminadas y la estimación **fuera de muestra** por hash de la diana.
- [x] `scripts/invariant_echo_audit.py` (`audit` y `veredicto`) y `tests/test_invariant_echo_audit.py`.
- [x] **Criterio 1 enmendado y luego SUSPENDIDO como puerta, sin umbrales** (`RISK §32.5`). El contraste
      crudo sale SÍ aunque la hipótesis sea falsa (27/27 escenarios). El nulo de permutación no puede
      moverse donde el eco vive: con 2 réplicas por célula, un gen con `k >= 5` está en el brazo de consenso
      bajo **los 90 repartos** de etiquetas de celula (`6!/(2!·2!·2!)`), así que el exceso es cero por aritmética (`P_BRAZO_POR_K`). El contraste
      binomial por gen (`dispersion_por_gen`) discrimina en tasas medias pero se derrumba a tasa 0.95-0.98,
      que es donde vive el eco: queda **descriptivo**. El veredicto descansa en el criterio 2.
- [ ] **Correr `audit`** en los cuatro dominios, **una precisión por informe** (`RISK §5.1`): `k562`,
      `hepg2`, `rpe1` y `tahoe`, sobre los lotes ya generados. Cero GPU.
- [ ] **Correr `veredicto`** sobre los informes de una misma precisión para cerrar el criterio 3.
- [ ] Según el veredicto: si sale `CONSENSO_ES_ECO` o `CONSENSO_PARCIALMENTE_ECO`, abrir **otro PR** con
      la limitación nueva y la reescritura de §3.3/§3.9 del manuscrito. Hasta entonces no se toca
      `docs/preprint/PREPRINT_DRAFT.md`.
- [x] **Defecto del criterio 2 corregido tras la primera corrida** (`RISK §32.7`): la falta de significación
      contaba como prueba de eco (`q >= ALFA` en la rama del `NO`), así que dos dominios salieron
      `CONSENSO_ES_ECO` con la ganancia intacta y uno con `|INV| = 0`. Además los criterios 2 y 4 leían la
      familia de FDR con el criterio 1 suspendido dentro, que infla la `q` hacia el `NO`. El listón del `SI`
      no se tocó, y un test lo congela.
- [ ] **Volver a correr `audit`** en los cuatro dominios sobre el commit del arreglo, una precisión por
      informe, y escribir los veredictos como segunda corrida. `k562` y `tahoe` no dependen del arreglo.
