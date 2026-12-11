# BioLab InSilico — contrato juego ↔ backend (v1.0.0)

> **Procedencia de cada afirmacion** (convencion acordada con el propietario,
> 2026-12-10). Toda afirmacion sobre CellGemma lleva su origen:
> **[repo]** medido o leido en este repositorio · **[paper M.x]** verificado en el
> informe tecnico de CellGemma (con ecuacion, tabla o seccion) ·
> **[docs]** verificado en gemma.ai (model card o guia de inferencia) ·
> **[hipotesis]** propuesta de diseno sin verificar. Sin etiqueta, es **[repo]**.

Código: `biolab/contracts.py` (schemas), `biolab/boss.py` (matemática), `biolab/dataset.py`
(parquet), `game_backend/adapter_v2.py` (puente al motor actual).
JSON Schema generado en `schema/` con `scripts/export_json_schema.py`.

```powershell
.venv\Scripts\python -m pytest tests -q; .venv\Scripts\python scripts\smoke_test.py
```

---

## 1. `PlayerAction` — lo que el jugador manipula

| Campo | Tipo | Por qué está |
|---|---|---|
| `perturbations[1..3]` | `gene_symbol`, `mode`, `intensity`, `chembl_id` | **El cardinal es el diseño.** 1 = efecto simple (calibración); 2–3 = combinatorio, el único régimen donde la epistasis existe. >3 hace el espacio de contrafactuales inviable. |
| `mode` | `silence_full` / `silence_partial` / `amplify` / `ligand` | `silence_full` fuerza `intensity=1.0`; `ligand` exige `chembl_id` (el target se resuelve en el servidor, no lo elige el cliente). |
| `context` | Cell Ontology + UBERON + MONDO + `baseline_id` | Ontologías, no texto libre: sin esto el dataset final no es agrupable ni comparable entre sesiones. |
| `horizon_steps`, `n_samples` | 1–128, 4–32 | `n_samples` es lo que hace calculable el SNR. Con `n_samples=1` no hay forma de distinguir señal de varianza de muestreo. |
| `rng_seed` | uint32 | Reproducibilidad bit a bit → requisito para `verified` en el dataset. |
| `combo_key()` | derivado | Clave canónica **ordenada**: dedup y asignación de split sin fuga. |

Lo que deliberadamente **no** está: nada de topología de red ni de pesos de modelo.
El cliente no debe poder influir en el solver, solo en la biología simulada.

## 2. `SimulationState` — lo que devuelve el backend

- `residual_degs: list[GeneResidual]` — **top-K esparso**, nunca el vector de 20k.
  Cada fila lleva `delta_combo`, `delta_additive`, `residual`, `robust_z`, `snr`,
  `network_degree` (STRING) y `embed_cluster` (ESM-2 → "elemento" del boss).
  `delta_additive` viaja junto al residual: sin la hipótesis nula al lado, el
  residual no es interpretable ni auditable aguas abajo.
- `ppi_subnetwork: list[PPIEdge]` — `network_score` (STRING/1000) y `embed_cosine`
  como *prior* para pares sin evidencia experimental.
- `forecasts: list[Forecast]` — por observable: `history`, `quantiles[horizon][niveles]`,
  `critical_threshold` + `threshold_direction`. Cuantiles, no punto: el riesgo vive
  en la anchura del fan, no en la mediana.
- `epistasis_index`, `instability_index` — escalares para HUD.
- `provenance` — repo@revisión de los tres modelos + release de la red + `deterministic`.
  Un dataset de reentrenamiento sin trazabilidad del generador caduca en semanas.

## 3. `trigger_boss_encounter(residual_degs, timesfm_forecast)`

Dos ejes ortogonales, cada uno normalizado a [0,1], fusionados con OR probabilístico.

**Eje A — epistasis no lineal** (`score_epistasis`)

```
r_g = Δ_combo,g − Σ_i Δ_simple,i,g           # H0: aditividad
z_g = (r_g − med(r)) / escala_robusta(r)
significativo ⟺ |z_g| ≥ 3.5  ∧  snr_g ≥ 2.0
E = ‖r‖₂ / (‖aditivo‖₂ + ε)                  # E>1 ⟹ respuesta dominada por no linealidad
E_norm = E / (E + 1)
```

`escala_robusta` es una cascada: MAD global → MAD del soporte → IQR/1.349 → 0.
Es imprescindible: **los vectores residuales de perturbación son esparsos** y el MAD
clásico colapsa a cero cuando más de la mitad del vector es cero exacto; dividir por
~0 convierte todo gen en hallazgo. Si no hay escala estimable devuelve z=0 (ceguera
antes que falsos positivos). Verificado en el motor actual: 20 genes, 16 ceros, MAD=8.9e-16.

**Eje B — inestabilidad crítica** (`score_instability`)

```
σ_t = (q90_t − q10_t) / (2·1.2816)            # gaussiana implícita del fan
p_t = Φ((thr − med_t)/σ_t)        [below]  |  1 − Φ(·)  [above]
P   = max_t p_t                               # riesgo, SIN descuento
U   = max_t p_t·γ^t   (γ=0.93)                # urgencia → velocidad del boss
W   = pendiente_norm(q90−q10) · ρ,   ρ = min(1, σ_fin/|thr − med_fin|)
I   = 1 − (1−P)(1 − 0.5·W)
```

Dos decisiones que salieron de los tests y no del papel:

1. **El descuento no va en el riesgo.** Mezclarlos hacía que un colapso *seguro* pero
   tardío (paso 7 de 12) nunca superara el umbral duro: `γ^7≈0.6`. Riesgo y urgencia
   son preguntas distintas; la segunda alimenta `speed`, no la decisión de disparar.
2. **El *critical slowing down* se pondera por proximidad** (`ρ`). Una banda que crece
   un 50% es inofensiva si mide 0.04 y el umbral está a 0.5. Sin `ρ`, un forecast
   plano y sano daba `I≈0.13` por puro ensanchamiento relativo.

**Disparo**

```
S = 1 − (1 − E_norm)(1 − I)
triggered ⟺ I ≥ 0.90                         → "inestabilidad_critica"
          ∨ (S ≥ 0.60 ∧ n_significativos ≥ 3) → "epistasis_no_lineal"
```

`n_significativos ≥ 3` es el filtro antifolclore: un gen raro aislado es casi siempre
artefacto. Un colapso poblacional dispara **solo**, aunque la respuesta sea aditiva:
es un hallazgo distinto, no uno menor.

**Top-5 → estadísticas de combate**

| Stat | Fórmula | Lectura científica |
|---|---|---|
| `hp` | `scale(Σ\|r\|/(Σ\|r\|+2), 400, 12000) · (1+E_norm)` | masa de señal inexplicada |
| `attack` | `scale(\|z_core\|/(\|z_core\|+6), 20, 200) · (1+0.3·max(0,balance))` | gen más extremo; sesgo a ganancia de función |
| `defense` | `scale(mean(network_degree), 5, 150)` | hub en la red PPI = redundante = difícil de tumbar |
| `speed` | `scale(urgencia, 10, 140)` | cuánto falta para el umbral crítico |
| `phases` | `1 + n_sig//2`, cap 4 | riqueza del hallazgo |
| `element` | `ESM_cluster(core) mod 6` | familia funcional por embedding de secuencia |
| `weak_point` | `argmax \|r\|·(1−degree)` **excluyendo el núcleo** | nodo periférico sin rutas de rescate: el vector explotable |
| `minions` | top-2..5 → `tank` si degree>0.6, `attacker` si \|z\|≥3.5, else `support` | contexto de red del hallazgo |

Determinista y **invariante al orden** de `residual_degs` (ambos en tests). El mismo
hallazgo da el mismo boss en cualquier cliente y en cualquier replay.

## 4. Export `.parquet`

`biolab/dataset.py` → 40 columnas, `pa.Table.from_pylist(..., schema=SOLUTION_SCHEMA)`.
Una fila por `action_id`. Particionado `dataset_split / cell_type / partition_date`.

- **Listas nativas, no JSON en string.** `residual_top` es `LIST<STRUCT<…>>` y
  `forecasts` lleva `LIST<LIST<float>>`. Un dataloader lee solo la columna que necesita;
  con JSON empaquetado tendrías que deserializar la fila entera por muestra.
- **`dictionary(int16, string)`** en `cell_type`, `tissue`, `disease`, `organism`,
  `outcome_label`, `boss_reason`, `mode`: cardinalidad baja, se comprime y se filtra sin descomprimir.
- **Split por hash de `combo_key`, no aleatorio** (`assign_split`, 80/10/10). La fuga
  clásica en datasets de perturbación es el mismo combo en train y test vía réplicas
  con semilla distinta. El hash es invariante al orden de los genes (test incluido).
- **`player_hash`, no `player_id`**: `sha256(salt:id)[:32]`. El dataset es redistribuible.
- **Puerta de admisión explícita** (`is_clean`): `outcome_label=="solved"` ∧ `verified`
  ∧ `snr_median≥2.0` ∧ `residual_top` no vacío ∧ `n_samples≥5` (`MIN_SAMPLES_CLEAN`, v2.5.0; antes 4). `write_solutions`
  devuelve el conteo de rechazos por motivo — el filtrado es auditable, no silencioso.
- Separa **`outcome_label`/`reward`** (el jugador ganó) de **`verified`** (el hallazgo se
  replicó con otra semilla). Solo lo segundo justifica entrar al entrenamiento; premiar
  al jugador y creerle son cosas distintas.
- `zstd`. Columnas de trazabilidad (`model_*`, `network_release`, `deterministic`,
  `rng_seed`) obligatorias.

## 5. Estado del backend actual y el adaptador

`game_backend/server.py` usa `anomaly_score = ‖residual_vector‖` con umbral 2.5. Eso mide
**magnitud**, no no-linealidad: dispara igual con un efecto simple fuerte (aditivo, aburrido)
que con una interacción real. Y su `PlayerAction` tiene un solo `target`: **la epistasis no es
medible con ese payload**, falta el contrafactual.

`game_backend/adapter_v2.py` lo arregla sin tocar el motor: ejecuta las N perturbaciones
simples + el combo (N+1 inferencias), memoiza los simples con `lru_cache` — `Δ(A)` solo
depende de `(cell_line, mode, target, dosage)`, no del combo, así que el coste amortizado
tiende a 1 inferencia por turno — y emite `SimulationState` v2 + `BossEncounter`.
Marca `status="degraded"` y un warning con `combo_order=1`, y otro por el SNR aproximado
(el surrogate es determinista: no hay `n_samples` reales que medir).

---

# v1.1.0 — fotobiología y optogenética

Añadido: `05_photobiology_engine/photon_physics.py` (motor), `biolab/photobiology.py`
(puente de importación), `tests/test_photon_physics.py`, `tests/test_optical_integration.py`.
Diffs de `game_backend/adapter_v2.py` y `biolab/dataset.py` en `DIFFS.patch`.

## 1. `PlayerAction` v1.1.0

Dos modos nuevos y un submodelo `OpticalParams` colgando de cada `Perturbation`:
`opsin`, `wavelength_nm` (350–750), `power_mw` (≤500), `pulse_hz` (0 = continuo),
`duty_cycle`, `tissue_depth_mm` (≤20), `mechano_shear_stress` (dyn/cm²),
`luciferin_conc` (µM), `duration_s`.

`gene_symbol` sigue significando algo en modo óptico: **es el gen que cuelga del
promotor dependiente de actividad**. La opsina no edita un gen, lo transcribe.

Validación cruzada en `Perturbation._coherence`: `optogenetic` exige `power_mw>0`;
`mechano_bioluminescent` exige estrés **y** luciferina y rechaza el láser; un modo
no óptico rechaza `optics`. `schema_version` acepta `["1.0.0","1.1.0"]` — la
extensión es aditiva y los payloads viejos siguen validando.

`combo_key()` **incluye la física**. Sin eso, 5 mW y 10 mW sobre el mismo gen
colapsaban en la misma clave: irían al mismo split como si fueran réplicas, y dos
experimentos distintos se repartirían entre train y test.

## 2. `photon_physics.py`

**Transporte.** `μ_eff = √(3·μ_a·(μ_a+μ_s'))` sobre tabla de corteza interpolada
log-lineal, más la divergencia geométrica de fibra (Aravanis):
`I(z) = I0 · (r0/(r0+z·tanθ))² · e^(−μ_eff·z)`. Beer-Lambert puro sobreestima la
irradiancia a 1 mm en casi un orden de magnitud para una fibra de 200 µm.
Verificado: penetración 1/e de 0.61 mm a 470 nm y 1.87 mm a 625 nm; a 2 mm el
azul entrega 0.27 mW/mm² y el rojo 2.47.

**Cinética 3 estados, dt = 0.1 ms, Euler.**

```
dC/dt = −k_on(t)·C + k_off·O + k_r·D
dO/dt =  k_on(t)·C − k_off·O − k_d·O
dD/dt =  k_d·O               − k_r·D
k_on(t) = σ_eff · Φ(λ,I) · espectro(λ)   solo con el pulso encendido
```

El estado abierto tiene **dos** salidas: cierre rápido `O→C` (τ_off ≈ 10 ms) e
inactivación lenta `O→D`. Mi primera versión las fusionó en una sola rama y el
resultado fue que la meseta del fotocorriente caía al 1% del pico y
`duty_cycle` dejaba de tener efecto alguno: desensibilización 0.95 para cualquier
protocolo. Con las ramas separadas, la meseta queda en 0.29 del pico (medido: ChR2
real 0.25–0.40) y la desensibilización va de 0.07 a 0.46 según el duty.

Limitación asumida y documentada: 3 estados **no puede** dar a la vez meseta del
30% e inactivación rápida (τ≈40 ms), porque ambas dependen del par (k_d, k_r). Se
prioriza la amplitud de la meseta; la inactivación sale lenta (~300 ms). Las dos
cosas exigen 4 estados con O1/O2 de conductancia distinta.

**Salidas:** corriente de pico y de meseta (pA, signo conservado: entrante
despolariza), ΔVm sobre compartimento pasivo (C=100 pF, g_leak=5 nS, V_rest=−70 mV),
cruce de umbral, fracciones O y D, y `activation_drive` — densidad de carga
saturante `q̇/(q̇+60 pC/s)`, la única cifra que consume el motor de expresión.
**Es saturante a propósito: ahí nace la epistasis física con fármacos.** Dos
efectos que se suman en el papel no se suman en la membrana.

**Fototoxicidad** = 0.55·dosis radiante ponderada por penalización azul
(`e^(−(λ−400)/150)`, ROS vía flavinas) + 0.30·tiempo en desensibilizado +
0.15·carga térmica (`ΔT = μ_a·I·t/ρc`). Monótona en dosis y mayor en azul que en
rojo a igual potencia (en test).

**Mecano-bioluminiscencia.** Hill mecanosensible (K50 = 10 dyn/cm², n = 2.5) ×
Michaelis-Menten en luciferina (Km = 25 µM) → fotones/s/célula. La fuente es
**distribuida**, no puntual: losa de espesor efectivo `1/μ_eff(475)`, así que
`I_local = v·E_fotón·ρ_emisores/μ_eff`.

**Resultado que no he maquillado:** con luciferasa realista (10⁶ fotones/s/célula,
10⁵ células/mm³) la irradiancia local queda **3.6 órdenes de magnitud** por debajo
de la media activación de ChR2. El acoplamiento mecano-optogenético sin láser es
real pero exige amplificar (densidad de emisor, luciferasa de alto rendimiento, u
opsina ultrasensible). El motor lo reporta como `bl_deficit_log10` en vez de
ajustar las constantes para que el mecanismo "funcione". Es una decisión de diseño
de juego, no un número que deba tocarse en la física.

## 3. Acoplamiento en `adapter_v2.py`

- `_solve_optics_cached(modality, key)` con `lru_cache(4096)` sobre
  `OpticalParams.cache_key()`, que **cuantiza** (λ a 5 nm, potencia a 0.1 mW,
  duty a 0.01, profundidad a 0.05 mm…). Sin cuantizar, un float continuo da 0% de
  aciertos. Medido en un combo óptico+fármaco: 1 resolución física, no 2.
- `_legacy_parts` convierte física en dosis: `dosage = 30 · activation_drive ·
  intensity`. La dosis óptica **no la elige el jugador**, la calcula la física —
  más profundidad, menos dosis; rojo a 2 mm entrega más que azul a 2 mm (en test).
- Opsina hiperpolarizante (`E_rev < V_rest`) entra como `stabilizer`: el empuje
  apaga el promotor en vez de encenderlo.
- `photo_stress_gain` se aplica **por igual al aditivo y al combo**. Aplicarla solo
  al combo inventaría epistasis: el residual mediría el artefacto del acoplamiento.
- La fototoxicidad estrecha el umbral crítico del forecast (×(1−0.4·tox)): el mismo
  nivel de anomalía es más peligroso en tejido ya dañado por la luz.
- `SimulationState.optics: OpticsReadout | None` para el HUD.

**Dos defectos que la óptica destapó y están corregidos:**

1. `embed_cluster = abs(hash(g))%6` usaba `hash()`, **salado por proceso**: el
   elemento del boss cambiaba al reiniciar el servidor y el dataset no era
   reproducible. Ahora `sha256` (`_stable_cluster`, con test en subprocesos).
2. `Forecast.absorbing` (nuevo). `max_t p_t` solo vale si cruzar el umbral es
   irreversible. Para un observable que revierte a la media, `max_t p_t` se evalúa
   en t=0 —donde la serie está trivialmente fuera de rango— y marcaba **inestable
   absolutamente todo**: los 8 casos de prueba daban `I=1.000`. Con `absorbing=False`
   el riesgo es `p` en el horizonte (no haber recuperado), e `I` pasa a repartirse
   entre 0.41 y 0.68. Además el umbral `2.5` heredado del server legado es absoluto
   sobre una magnitud que vale ~30: ahora es `1.5·‖aditivo‖`, en las unidades de la
   serie. Es el mismo defecto de umbral absoluto que ya tenía `/evaluate_boss`.

## 4. `SOLUTION_SCHEMA`: 40 → 59 columnas

`optics` como struct anidado dentro de `perturbations` (lo que el jugador fijó) y
**19 columnas físicas planas** `opt_*`/`bl_*` (lo que la física devolvió):
irradiancia efectiva y total, eficiencia espectral, corriente de pico, carga, ΔVm,
hiperpolarizante, cruce de umbral, fracciones O y D, fototoxicidad, ΔT,
`activation_drive`, irradiancia bioluminiscente, activa-opsina y déficit log10.

Planas y no en struct porque son las que se filtran y se usan como features o
covariables de corrección, y Arrow empuja los predicados a columnas de primer
nivel, no al interior de un struct.

Cuando el turno no es óptico, **todas** van a `None`: el esquema no cambia de forma
según el contenido — un parquet de esquema variable rompe a quien concatena
particiones.

`is_clean` y el particionado quedan intactos. Se añaden dos reglas que solo miran
filas con `opt_modality is not None`: `estimulo_optico_inefectivo`
(`activation_drive < 0.01`, una sesión a oscuras no es una solución) y
`fototoxicidad_letal` (`> 0.9`). Hay test de que una fila no óptica pasa la puerta
exactamente como antes.

## 5. Lo que no funciona y por qué

Con el motor surrogate actual, **la puerta rechaza el 100% de las filas** por
`snr_bajo`: `snr_median` sale ≈1.2 frente al mínimo de 2.0. No es un fallo de la
puerta, es la puerta haciendo su trabajo — el surrogate es determinista y no hay
`n_samples` réplicas reales que medir, así que el SNR es una aproximación de `|z|`.
Mientras no haya inferencia estocástica real, el dataset de reentrenamiento se
queda vacío, y eso es lo correcto. Para inspeccionar el parquet:
`write_solutions(rows, root, filter_clean=False)`.

Igual de importante: `n_significativos` es 0 en todos los combos ópticos probados.
El surrogate cuantizado es casi lineal salvo el clip en 0, así que no hay epistasis
que detectar. La tubería está completa y verificada de punta a punta; la biología
no lo está hasta que entre el checkpoint multi-target real.

---

# v1.2.0 — capa fisiológica de organismo vivo

Añadido: `biolab/homeostasis.py` (`CellularHomeostasisEngine`), `tests/test_homeostasis.py`.
Diffs acumulados de `adapter_v2.py`, `dataset.py` y `shared_data/basal_profiles.json`
en `DIFFS.patch` (verificado con `git apply`). 112 tests.

## 0. Bloqueo de datos resuelto primero

El Source traía 20 genes y **ninguno** era `MT-*`, antioxidante ni receptor
hormonal. "Inicializar `atp_stock` desde los genes MT-\*" no era ejecutable.
`ensure_physiology_genes()` extiende el panel a 29 genes de forma determinista
(semilla fija, `MT-*` a 1.8× la mediana del perfil por ser de los transcritos más
abundantes) sin tocar `game_backend/server.py`, es idempotente, y el motor degrada
con warning si aun así faltan. **Extender el panel cambia la longitud del vector
de expresión: los residuales de corridas anteriores no son comparables.**

## 1. Por qué una sola clase y no tres

```
corriente iónica → gasto ATP → menos ATP → menos detox
→ más carga tóxica → más bombeo → más gasto ATP
```

Realimentación positiva. Tres clases separadas obligarían a cablear el bucle por
fuera, que es donde se rompe.

`CellularHomeostasisEngine` **no tiene estado mutable propio**: `step(state) →
HomeostasisResult`. Eso permite evaluar los tres brazos (simple A, simple B, combo
AB) desde el **mismo** estado de partida, que es exactamente lo que el cálculo de
residuales necesita. Si cada brazo arrancara donde acabó el anterior, el residual
mediría el orden de evaluación (test incluido).

## 2. `atp_stock` — bioenergética

```
coste_iónico = (Q/e) / 3 / pool_ATP
```

**La única constante que no está inventada.** Q en pC, `e` la carga elemental, 3
la estequiometría de la Na⁺/K⁺-ATPasa, pool ≈ 10⁹ moléculas. Q = 100 pC → 2.1×10⁸
ATP → **21% de la reserva en un turno**. Sale de la física y de la estequiometría,
y es lo que hace que la optogenética agresiva tenga precio.

Los otros dos costes sí tienen constante calibrada: síntesis proteica
`C_SYNTH·Σ|δ|` y bombeo `C_DETOX·drenado`.

Síntesis como **control proporcional**:
```
atp_mid = atp − coste
synth   = min(capacidad, ganancia · max(0, 1 − atp_mid))
ganancia = 0.65 · ganancia_hormonal
equilibrio: atp* = 1 − coste·(1−g)/g
```

Tres iteraciones hasta acertar, y las dos primeras estaban mal:

1. `ATP_SYNTH_MAX = 0.35` (fracción de pool/turno). Una célula de mamífero
   recambia su pool en segundos; con un turno de ~1 s la capacidad son **varios
   pools**, no una fracción. Medido: el ATP caía a 0 en el turno 1 ante cualquier
   estímulo óptico y no volvía. Un acantilado absorbente, no una espiral.
2. `capacidad · (1 − atp_stock)`. Con el pool lleno la síntesis valía exactamente
   0, así que el turno 1 gastaba sin ingreso y **cualquier** jugada colapsaba. Una
   célula llena no deja de fosforilar: mantiene el pool porque la síntesis iguala
   al consumo.
3. Refill perfecto (`ganancia = 1`). El pool quedaba clavado en 1.000 y
   desaparecía **toda** la dinámica del stock — sin dinámica no hay oscilación
   posible por mucho retardo que tenga el eje endocrino. Con ganancia 0.65 el
   equilibrio es sub-máximo y depende del gasto: ahí está el margen que el jugador
   gestiona.

## 3. `toxic_load` — carga y detoxificación

```
influx  = 0.18·químico + 0.55·fototoxicidad + 0.30·daño_boss
drenado = min(tasa_detox · carga,  presupuesto_ATP / C_DETOX)
tasa_detox = 0.45 · capacidad_antiox · atp/(atp + 0.20)
```

Doble limitación por ATP: la **tasa** satura en Michaelis y el bombeo se **paga**,
y no se puede pagar más de lo que hay. Ahí está la espiral.

**Orden corregido: acumular → drenar → acotar.** Recortar a 1.0 *antes* de drenar
hacía que la detoxificación fuese una fracción de un valor ya truncado, y el punto
fijo quedaba en 0.66 — por debajo del umbral de 0.75, así que
`cell_danger_response` era **inalcanzable a ATP pleno** por mucha carga que metiera
el jugador. Lo destapó un test que fallaba.

`toxic_load > 0.75` → `cell_danger_response`: citocinas (`IL6`, `TNF`, `NFKB1`)
×1.8 y recorte del umbral de supervivencia en el forecast. La fototoxicidad **ya
no** recorta ese umbral por separado: entra como ROS que alimenta `toxic_load`, y
contarla dos veces era doble penalización.

## 4. `hormone_state` — eje con retardo

`mode="endocrine"` + `EndocrineParams(hormone, level, delay_turns)`. Una dosis
aplicada en `t` actúa desde `t+k` y decae exponencialmente. **No se traduce al
motor de expresión**: enviarla como perturbación del receptor inventaría una
respuesta transcripcional directa que en ese turno no existe — su efecto llega con
el retardo.

| | retardo | ganancia ATP | coste | sensibilidad | antiinflam. |
|---|---|---|---|---|---|
| cortisol | 2 | 1.25 | 1.00 | 0.80 | 0.60 |
| insulin | 1 | 1.35 | 1.00 | 1.15 | 0.00 |
| t3 | 4 | 1.40 | **1.30** | 1.10 | 0.00 |

`t3` es el único con penalización: sube la tasa metabólica, **no** la eficiencia.
Usarlo para salir de un déficit puede empeorarlo.

La hormona actúa sobre la **ganancia** del control, no solo sobre el techo de
capacidad. Mientras la capacidad no sea el límite, tocar solo el techo no mueve el
equilibrio y la hormona no hace **nada** observable — medido: amplitud de
oscilación 0.000. Verificado en partida de 10 turnos: cortisol aplicado en t=2 con
k=3 dispara en t=5, la ganancia salta 0.65→0.81 y el ATP rebota 0.351→0.645 antes
de volver a caer con el decaimiento.

**Limitación de `hormone_modifier`**: es la media geométrica de ganancia y
sensibilidad descontando coste, y para el cortisol se **cancela** (√(1.25·0.80)≈1.0),
así que la columna marca ~1.005 mientras el efecto real es grande. Colapsar tres
ejes en un escalar tiene ese precio; los tres ejes por separado están en el
`HomeostasisResult`, no en el parquet.

## 5. Colapso y epistasis fisiológica

`atp < 0.20` o `toxic > 0.90` → `homeostatic_collapse`, y la respuesta
transcripcional se atenúa:

```
atenuación = max(f_atp · f_tóxico · f_tensión, 0.02) · sensibilidad_receptor
tensión = coste_del_turno / capacidad_de_síntesis,  franquicia 0.50
```

**`f_tensión` es la pieza que hace visible el acoplamiento.** La carga metabólica
es un fenómeno de **flujo**, no de stock: una célula que consume el 95% de su
capacidad está tensionada aunque su pool marque lleno. Mirando solo el stock, la
atenuación valía 1.000 en toda jugada no letal y la epistasis fisiológica solo
aparecía justo en el acantilado del colapso.

El suelo (0.02) va en el **producto**, no por factor: con tres factores a 0.05 el
producto caía a 10⁻⁴ y el vector quedaba borrado → residual degenerado y la cascada
de escala robusta devolviendo z=0 para todo.

**La atenuación se calcula POR BRAZO** desde su propio estado energético:

```
r = δ(AB)·aten(AB) − [δ(A)·aten(A) + δ(B)·aten(B)]
```

El combo gasta más que cualquier simple, se atenúa más, y `r ≠ 0` **incluso con un
motor de expresión perfectamente aditivo**. Es competencia por recurso compartido
(carga metabólica), un mecanismo documentado en biología sintética. Medido:

| caso | tensión | atenuación | E sin capa | E con capa | ×  |
|---|---|---|---|---|---|
| solo CRISPR | 0.49 | 1.000 | 0.2074 | 0.2074 | 1.00 |
| óptico suave + fármaco | 0.64 | 0.723 | 0.3557 | 0.4388 | 1.23 |
| óptico fuerte + fármaco | 0.78 | 0.437 | 0.3554 | 0.6078 | 1.71 |
| brutal 200 mW 10 s | 3.78 | 0.020 | 0.3562 | 0.9980 | 2.80 |

La distinción con `photo_stress_gain` es la clave y está en el docstring: ese es un
multiplicador **global** sin base por brazo, y por eso se aplica **simétrico** a
ambos. Un factor global aplicado solo al combo fabricaría epistasis de la nada. El
criterio es si el factor se **deriva del estado de cada brazo** o se **impone desde
fuera**.

Corrección de una premisa mía: creí que sin carga iónica ni química la epistasis
fisiológica sería exactamente cero. Es falsa — la síntesis proteica ya es recurso
compartido y Σ|δ| difiere entre brazos. El test ahora comprueba lo correcto: que la
carga iónica **amplifica** el efecto, no que lo cree.

## 6. `SOLUTION_SCHEMA`: 59 → 79 columnas

Las 5 pedidas (`atp_initial`, `atp_final`, `toxic_load_final`, `hormone_modifier`,
`cell_danger_response`) más 15 que hacen el dataset auditable: desglose del coste
(`atp_cost_ionic` / `_synthesis` / `_detox` — si el ATP se hunde, esto dice por
dónde), `energetic_strain`, `synthesis_capacity`, `detox_rate`, `mito_capacity`,
`antiox_capacity`, `hormones_active`/`hormones_pending` como
`LIST<DICTIONARY<string>>`, `homeostatic_collapse`, `transcriptional_attenuation`,
`survival_penalty`.

Misma regla que las ópticas: si el motor no corrió, **todas** a `None` y el esquema
no cambia de forma. `is_clean` y el particionado intactos; dos reglas nuevas que
solo miran filas con `atp_final is not None`: `colapso_homeostatico` y
`respuesta_demasiado_atenuada` (<0.25) — una jugada atenuada al suelo tiene un
residual que mide el apagón, no la biología. Hay test de que una fila sin
fisiología pasa la puerta exactamente como antes.

`survival_penalty` incluye el suelo por colapso **en el motor**, no en el consumidor
del forecast: antes la columna reportaba 0.00 mientras el umbral sí se recortaba, y
el parquet contradecía a la serie.

## 7. Estado de la tubería

Sigue vacío el dataset: `snr_bajo` rechaza las 10 filas de la partida de prueba.
Causa sin cambios — el motor surrogate es determinista, no hay `n_samples`
réplicas, el SNR es una aproximación de `|z|`. La capa fisiológica no arregla eso
y no pretende: el Monte Carlo sobre `rng_seed` sigue siendo el siguiente paso real.

---

# v2.0.0 — ejes desacoplados, SNR real vs prueba de tubería, portabilidad

Añadido: `biolab/config.py`, `biolab/inference.py`, `tests/test_portability.py`,
`requirements.txt`, `requirements-gpu.txt`, `Dockerfile`, `.dockerignore`,
`.env.example`, `.gitattributes`, `.devcontainer/`, `.github/workflows/tests.yml`.
**`DIFFS_v2.patch`**: patch acumulativo único, 30 ficheros, aplica con `git apply`
sobre el estado base (tus `server.py`, `test_server.py`, `basal_profiles.json`,
`player_datasets.parquet`). 151 tests.

```powershell
git apply DIFFS_v2.patch
```

## 1. Ejes hormonales desacoplados

`hormone_modifier` se conserva **marcado como con pérdida** y solo para HUD. Las
tres columnas nuevas llevan la **ocupación** de cada eje (nivel × decaimiento, 0 si
está en el retardo), más los dos gains mecanísticos:

| | `hormone_modifier` | `cortisol_axis_mod` | `receptor_sensitivity` |
|---|---|---|---|
| cortisol activo, nivel 1.0 | **1.000** (se cancela) | **1.000** | **0.800** |
| t+5 (decaído) | 1.062 | 0.513 | 0.897 |
| t+15 | 1.012 | 0.018 | 0.981 |

La ocupación **no** se puede cancelar porque no mezcla ejes: la cancelación venía
de `(gain·sens/cost)^0.5`, que para el cortisol da `(1.25·0.80)^0.5 = 1.0`.
Verificado en el parquet: `hormone_modifier=1.0` junto a `cortisol_axis_mod=1.0` y
`receptor_sensitivity=0.8` en la misma fila.

## 2. Dos modos excluyentes, y la regla que protege el dataset

```
INFERENCE_BACKEND=cellgemma   → M réplicas reales, NF4, T=0.7, N genes + STRING
                                snr_provenance="empirical", admits_clean=True
SYNTHETIC_SMOKE_TEST=1        → surrogate + jitter de semilla, solo tubería
                                snr_provenance="synthetic_smoke", admits_clean=False
```

Excluyentes, y se valida **al construir el sampler**, no al usarlo: un error de
configuración aparece al arrancar, no en la fila 40.000.

**`is_clean` tiene el muestreo como PRIMERA regla y no se puede desactivar.** El
criterio es la **procedencia**, nunca el valor, y el motivo es medible: perturbar
la semilla de una función determinista da desviación ≈0 entre réplicas y por tanto
`snr_median = 100.0`, el tope del estimador. **Cualquier puerta basada en umbral de
SNR dejaría pasar el modo smoke.** Por eso `admits_clean` es un atributo de clase y
ninguna variable de entorno lo alcanza (hay test).

El modo científico **falla ruidoso**, nunca cae al surrogate:

```
InferenceUnavailable: backend cellgemma pedido pero falta una dependencia:
No module named 'torch'. Instala el extra: pip install -r requirements-gpu.txt.
NO se cae al surrogate: eso contaminaria el dataset.
```

Un respaldo silencioso metería ruido de nuestras propias fórmulas con
`is_clean=True`. Sin dataset es preferible a un dataset falso.

Detalles que importan para que el SNR signifique algo:
- `snr_g = |mean_m r_g| / sd_m r_g` con **ddof=1**: con M pequeño, ddof=0 infla el
  SNR justo donde menos margen hay.
- El **prompt es idéntico entre réplicas**: si variara, la dispersión mediría dos
  cosas a la vez y dejaría de ser atribuible al muestreo.
- El **panel de genes es determinista** (orden por expresión basal, corte a
  `n_genes`): si el panel cambiara entre brazos, los vectores no serían restables.
- Una réplica mal formada **lanza**, no se rellena con ceros: rellenar sesgaría la
  varianza a la baja y subiría el SNR artificialmente.
- Modo científico exige `n_samples ≥ 2`: con una réplica no hay desviación.

El veredicto se graba en la propia fila (`is_clean`, `reject_reason`), así que el
parquet se audita sin volver a ejecutar la puerta y la puerta puede versionarse sin
reescribir el histórico. En modo smoke: `reject_reason="synthetic_smoke_test"` en
las 3 filas de prueba, y `write_solutions(..., filter_clean=False)` las escribe
marcadas para poder inspeccionar el esquema sin confundirlas nunca con datos.

## 3. Portabilidad

`biolab/config.py` resuelve todo como *variable de entorno → respaldo relativo al
repo*. `REPO_ROOT` se deduce de `__file__` y **no** de `os.getcwd()`: el cwd cambia
según quién lance el proceso (pytest, uvicorn, docker, un cron de Codespaces) y
usarlo como ancla es el motivo clásico de que algo funcione en local y no en la
nube. Hay un test que recorre `biolab/` buscando rutas absolutas de Windows o
`/home/...`.

`ensure_dirs()` **no** crea `HF_HOME`: crearlo a ciegas enmascara un `HF_HOME` mal
apuntado y la librería de modelos descargaría gigabytes al sitio equivocado sin
avisar. `as_dict()` reporta la sal como presente/ausente, nunca su valor.

`load_settings()` relee el entorno en cada llamada: un singleton congelado al
importar haría mentir a los tests y a cualquier proceso que cambie el entorno.

## 4. Despliegue

`pyproject.toml` + `uv.lock` sin torch: los tests y el backend FastAPI corren en CPU.
`requirements-gpu.txt` aparte, instalado encima con `uv pip` tras
`uv sync --locked --inexact` (sin `--inexact` uv desinstala torch). `torch` sale del
índice CUDA de PyTorch: `cu128` (torch 2.7–2.11) o `cu130` (torch ≥ 2.12) para
Blackwell/sm_120; `cu124`/`cu126` no tienen kernels sm_120. `bitsandbytes ≥ 0.45.3`
por el mismo motivo. Fuentes en el propio fichero. `Dockerfile` ligero (python:3.12-slim), dependencias en su
propia capa antes del código, usuario sin privilegios con los directorios de
escritura cedidos antes de bajar de usuario, `exec` en el CMD para que uvicorn sea
PID 1 y reciba SIGTERM. `.gitattributes` con `eol=lf`: sin eso un Dockerfile con
CRLF falla dentro del contenedor y el error ("not found") no dice por qué.

## 5. Qué está verificado y qué no

**Verificado:** `git apply --check` limpio sin un solo aviso; 33 ficheros
reconstruidos idénticos byte a byte; 151 tests sobre el árbol reconstruido **en un
venv limpio con solo `requirements.txt`**; el app FastAPI importa con las variables
del Dockerfile; el healthcheck parsea como Python; el modo científico falla ruidoso
sin GPU.

**NO verificado, y es importante:**
- **No hay ninguna generación real con el checkpoint.** No hay GPU ni pesos en esta
  máquina. La ruta de carga (NF4, doble cuantización, bfloat16, comprobación de
  VRAM) e inferencia está implementada pero **no ejecutada**. Los tests cubren la
  resolución de modo, el panel, el prompt y el fallo ruidoso; **no** una generación.
- **`google/cellgemma-e4b` no está comprobado contra el Hub.** Es el valor por
  defecto de `CELLGEMMA_MODEL_ID` tomado de tu petición. Si no existe con ese id o
  requiere aceptar licencia, la carga fallará con el error del Hub.
- **La imagen Docker no se ha construido**: docker no está instalado aquí. Lo que
  sí se comprobó es la condición que decide si funciona (que `requirements.txt`
  baste en un entorno limpio).
- El presupuesto de 12 GB para NF4 es una **estimación**; la comprobación de VRAM
  aborta con el número en el mensaje en vez de con un OOM opaco, pero el umbral
  (6 GiB) no se ha calibrado contra el modelo real.

---

# v2.1.0 — `POST /commit_solution_v2`

La ruta v2 pasa a vivir en `game_backend/server.py`. **Los endpoints legados no se
tocan**: `git diff` sobre ese fichero da 125 inserciones y **0 borrados**.
Convivencia por separacion completa, no por compatibilidad negociada:

| | legado | v2 |
|---|---|---|
| modelo de peticion | `PlayerAction` (9 campos) | `PlayerAction` v2 + veredicto |
| esquema de salida | ad-hoc, 13 columnas | `SOLUTION_SCHEMA`, 90 columnas |
| fichero | `shared_data/player_datasets.parquet` | `BIOLAB_DATASET_DIR`, particionado |

## El import perezoso no es pereza

`game_backend.adapter_v2` importa **de** `server.py` (`load_basal_profile`,
`QuantizedCellGemmaEngine`, `TimesFMProjector`). Importarlo a nivel de modulo en
`server.py` seria un ciclo. Va dentro del handler, y de paso difiere al primer uso
la extension idempotente del panel fisiologico del Source.

Lo que **si** va a nivel de modulo es `biolab.*`: ese paquete no importa
`game_backend` (solo `biolab.inference`, y perezosamente), asi que no hay ciclo y
FastAPI puede usar `PlayerActionV2` como modelo de peticion al decorar.

## Mapeo de errores

| causa | codigo | por que |
|---|---|---|
| `InferenceUnavailable` (falta torch, sin VRAM, replica mal formada) | **503** | el servicio no puede dar el modo pedido; el motivo viaja verbatim |
| `ValueError` (modos excluyentes, backend desconocido) | **503** | configuracion imposible, se para al arrancar la peticion |
| accion incoherente (modo optico sin optica) | **422** | lo para Pydantic; nunca produce una fila a medias |

**Nunca 200 con un muestreo degradado.** Esa es la unica propiedad que protege el
dataset, y esta probada por mutacion: al introducir a proposito un respaldo
silencioso al surrogate en el handler, fallan exactamente los dos tests que la
vigilan (`test_el_503_propaga_el_motivo_verbatim` y
`test_el_modo_cientifico_sin_gpu_devuelve_503_real`) y nada mas. Revertida la
mutacion, 170 en verde.

## Tests: 170 (154 + 16)

`tests/test_endpoint_v2.py` cubre, por HTTP:
- modo smoke: `is_clean=False`, `reject_reason="synthetic_smoke_test"`, 90 columnas
  releidas del parquet en disco, y las tres familias de columnas llenas (base,
  fisica, fisiologica) en una sola peticion
- `filter_clean=True` (produccion): **cero** filas escritas
- el veredicto no depende de `outcome_label` ni de `reward`: la regla del muestreo
  es la primera y manda
- cada peticion relee el entorno (detecta un singleton de configuracion congelado)
- rechazo del modo cientifico: uno determinista por inyeccion de la causa (prueba
  el mapeo a 503 con el texto intacto) y uno **real sin mocks** que pide el backend
  cientifico de verdad; este ultimo se salta con razon declarada si `torch` esta
  instalado, porque la suite no ejercita la carga del checkpoint
- regresion del contrato legado: `/simulate_turn` sigue devolviendo 200 con sus
  claves propias (`anomaly_score`, `residual_vector`, `upregulated_deg`,
  `downregulated_deg`, `timesfm_projection`) y **sin** las columnas de procedencia v2

Sin dependencias nuevas: `requirements.txt` sin torch sigue bastando para los 170.

---

# v2.2.0 — memoria fisiologica entre turnos

Hasta v2.1.0, `/commit_solution_v2` llamaba a `resolve_turn_v2(action)` sin
estado: cada fila partia de ATP = 1, toxina = 0 y sin dosis previas. La toxina no
acumulaba entre turnos y una hormona con `delay_turns >= 1` se quedaba siempre en
`hormones_pending`, porque la dosis no sobrevivia al turno en que se aplico.

Ahora el servidor guarda el `HomeostasisState` de salida de cada turno en
`HOMEOSTASIS_STORE` (`game_backend/session_state.py`), con clave
`(session_id, turn)`. El turno t parte del estado guardado para t-1.

| caso | comportamiento |
|---|---|
| turno 1 | celula fresca, sin aviso |
| turno t con t-1 guardado | parte del estado de t-1; `homeostasis_carried=True` |
| reintento del turno t | parte otra vez de t-1: misma fila, la fisiologia no se aplica dos veces |
| falta t-1 (reinicio, turno saltado, sesion expulsada) | celula fresca + `homeostasis_warning` en la respuesta y en `warnings` |

El estado se guarda en cuanto el turno se resuelve, antes del filtro de
limpieza: la celula vivio el turno aunque la fila no entre al dataset.

`resolve_turn_v2_with_state` devuelve tambien el estado de salida del combo, asi
que el servidor no resuelve el turno dos veces (lo que haria
`homeostasis_state_after`). `resolve_turn_v2` conserva su firma.

Limites declarados: el almacen es en memoria y por proceso. Se pierde al
reiniciar, y con `uvicorn --workers N` cada worker tiene el suyo. Para eso hace
falta un backend compartido (Redis, SQLite) detras de la misma interfaz
(`start_state`, `save`). Acotado a 10.000 sesiones (LRU) y 4 turnos por sesion.

Tests: `tests/test_session_state.py` (7 de unidad, 4 por HTTP). Con el servidor
sin encadenar, fallan los dos que miran ATP/toxina y la hormona con retardo.

---

# v2.3.0 — balance cerrado e integrador exacto de ChR2

## Homeostasis: nada se crea ni se destruye en un clip

Antes, `step` descontaba los costes sin presupuesto y borraba el deficit con
`clip(atp, 0, 1)`; la toxina por encima de 1.0 tambien se recortaba en silencio.
En 2.000 turnos de regimen duro eso creaba ~4.700 pools de ATP y perdia ~990
unidades de toxina, y `TurnCost` reportaba gastos que nadie pago.

Ahora cada turno cierra dos balances exactos:

    atp_out   = atp_in   + atp_synthesized - cost.total
    toxic_out = toxic_in + toxic_influx    - toxic_drained - toxic_overflow

- `cost` es lo PAGADO; `cost_demanded`, lo pedido; `atp_deficit`, la diferencia.
- Si la demanda supera stock + sintesis, todas las partidas se racionan en la
  misma proporcion (incluido el drenaje de toxina, que se paga). No hay una
  prioridad biologica defendible entre bombear iones y detoxificar, y elegir una
  seria un parametro oculto.
- `toxic_overflow` registra la carga expulsada por encima de la capacidad.
- La tension energetica pasa a medirse con la DEMANDA: una celula que no puede
  pagar esta mas tensionada, no menos.

`atp_deficit`, `toxic_overflow` y `cost_demanded` viven en `HomeostasisResult`;
todavia no son columnas del parquet (eso exige subir `DATASET_VERSION`).

## ChR2: propagador exacto en vez de Euler

Euler explicito solo es positivo con `dt*k_on < 1`. A 10-50 mW y 0.5 mm,
`dt*k_on` vale 1-6, y a 300 mW/mm^2 vale ~23: `C` salia negativo, la proyeccion
al simplex lo ocultaba y la fraccion desensibilizada media salia 0.017 en vez de
0.31. Como `k_on` es constante a trozos, `x(t+dt) = expm(A dt) x(t)` es exacto;
solo hay dos matrices y se calculan una vez (`_expm`, escalado y cuadrado, sin
SciPy). Coste por llamada igual que antes (~7 ms por segundo simulado).

## Criterios de aceptacion (tests/test_acceptance_engine.py, test_session_state.py)

| criterio | test |
|---|---|
| 1. balance de ATP y toxina < 1e-9 tras 2.000 turnos | `test_balance_cerrado_2000_turnos_*`, `test_sistema_cerrado_sin_entradas` |
| 2. ChR2 sin NaN/inf ni divergencia hasta 300 mW/mm^2 (probado hasta 1.000) | `test_chr2_estable_sin_nan_ni_inf`, `test_el_propagador_conserva_la_probabilidad`, `test_convergencia_en_dt_a_300_mw` |
| 3. el estado se acumula entre turnos de la misma sesion | `test_el_estado_acumula_durante_toda_la_sesion` |
| 4. sesiones aisladas | `test_dos_sesiones_no_se_interfieren` |

---

# v2.4.0 (PR A) — ajustes del motor y validacion de entrada

`DATASET_VERSION` pasa a 2.1.0: cambian los valores, no las columnas. Las filas
2.0.0 no se mezclan con las nuevas.

| Fallo | Antes | Ahora |
|---|---|---|
| A1. Suelo de atenuacion | `max(producto, 0.02) * sensibilidad`: con cortisol bajaba a 0.017, y con 20 dosis apiladas a 0.00023 | `max(producto * sensibilidad, 0.02)`. Con sensibilidad 1 no cambia ningun valor |
| A2. Dosis repetidas | ganancias multiplicadas dosis a dosis: 8 dosis de insulina = 11x, 20 dosis = 404x | ganancias desde la ocupacion de cada eje, ya acotada a 1. Una dosis da exactamente lo mismo que antes; dos medias dosis, lo mismo que una plena |
| A2. Dosis acumuladas | `state.doses` crecia sin limite (500 tras 500 turnos) | se podan las ya disparadas con peso < 1e-3; las pendientes se conservan |
| A3. Fototoxicidad del combo | maximo de los brazos | union `1 - prod(1 - p_i)`, con cada p recortado a [0, 1] y rechazo de no finitos |
| Entradas no finitas | NaN en el motor salia como ATP 0 o atenuacion NaN, sin aviso | `step()` y `HormoneDose` lanzan `ValueError` |

Validacion de la API (decision 7): `1 <= turn <= 10_000` (turn=0 rompia la
continuidad sin avisar; turn >= 32_768 desbordaba `turns_used` int16 con un
500), una dosis por hormona y turno, `player_id` de 1 a 128 caracteres y
`client_version` de 1 a 64.

Regresiones de las pruebas de estres en `tests/test_engine_fixes.py` (s1, s2,
s3). Las de SQLite (s4, s5) van con el PR C.

---

# v2.5.0 (PR A') — duracion del turno, densidad celular y descanso

`DATASET_VERSION` pasa a 2.2.0: cinco columnas nuevas (`turn_kind`,
`turn_duration_s`, `cell_density`, `idle_turns`, `elapsed_s`), 95 en total.

## `turn_duration_s` (s, (0, 3600], por defecto 1.0)

Las tasas por turno estan escritas para un turno de 1 s (`REFERENCE_TURN_S`,
ver el comentario de `ATP_SYNTH_MAX`). No se anade ninguna constante nueva.

- **dt = 1.0**: se ejecuta el mapa de main, operacion por operacion. Probado bit a
  bit contra `tests/golden/homeostasis_step_main.json` (400 casos generados con
  `scripts/gen_homeostasis_golden.py` sobre main@9b98faa) y de punta a punta
  (12 turnos encadenados por `resolve_turn_v2_with_state`, salida JSON identica).
- **dt != 1.0**: subpasos de 1 s completos mas un resto, todos <= 1 s.
  - Lineales de primer orden (fraccion de toxina drenada, ganancia del control
    de sintesis): exacta, `f_d = 1 - (1 - f)^d`, coeficiente congelado en el
    subpaso. Dos subpasos componen igual que uno de su suma.
  - Techo de sintesis (orden cero): `capacidad * d`.
  - Terminos saturables y acoplados (Michaelis del ATP sobre la detox,
    racionamiento, freno toxico): se reevaluan en cada subpaso.
  - Estimulos (carga ionica, sintesis proteica, influjo toxico): son cantidades
    y entran enteros en el primer subpaso.
- **Continuidad**: el resto va al final y tiende a la identidad, asi que la
  salida es continua en dt. Medido, `max |salida(1.0 +- 0.001) - salida(1.0)|`:
  2.6e-4 en reposo, 5.0e-4 con estimulo tipico, 9.7e-4 con deficit de ATP.
  Con n = ceil(dt) subpasos iguales, 1.001 s daria dos medios pasos y un salto.
- **Limitacion declarada**: el eje endocrino (retardo y decaimiento) sigue en
  turnos de juego. Pasarlo a segundos exige semividas con fuente por hormona.
- Coste: 3600 s son 3600 subpasos, unos 25 ms por brazo.
- `combo_key` recibe el sufijo `@dt<valor>` solo si dt != 1.0: ninguna fila
  historica cambia de split.

## `cell_density` ((0, 1], por defecto 0.5)

En `CellContext`, en el estado y en el parquet. Sin efecto en la dinamica: no
hay constante de inhibicion por contacto calibrada. Hay un test que lo garantiza.

## Descanso e `idle_turns`

- `turn_kind="rest"` con `perturbations=[]`: avanza la fisiologia sin estimulo
  y suma 1 a `idle_turns`. Mandar perturbaciones con `rest` da 422.
- Un turno con solo dosis hormonales devuelve 200 (antes 503), encola la dosis
  con su retardo y pone `idle_turns` a 0: la dosis es un estimulo. Las dosis
  anteriores siguen actuando durante el descanso; eso se ve en `*_axis_mod`.
- Ninguno de los dos muestrea ni usa el backend de inferencia, y su fila se
  rechaza con `reject_reason="turno_solo_fisiologia"` (regla anterior a la de
  muestreo, para que el motivo sea el real).
- El campo no se llama `mode` porque ese nombre queda para el origen del
  cliente (playtest), que es ortogonal.

## Codigos HTTP

`get_sampler` lanza `InferenceConfigError` (subclase de `ValueError`) y solo eso
da 503 "configuracion de inferencia invalida". Cualquier otro `ValueError` del
motor es un problema de la peticion y da 422.

---

# v2.6.0 (PR C) — estado de sesion en SQLite, 409 y origen playtest

`DATASET_VERSION` pasa a 2.3.0: columna `client_origin` (96 en total). Los
valores numericos no cambian.

## Estado de sesion

- `game_backend/session_state.py`: interfaz `StateBackend` con dos
  implementaciones. `SqliteStateStore` es la de por defecto
  (`BIOLAB_STATE_BACKEND=sqlite`); `SessionStateStore` (memoria) queda para
  desarrollo.
- Clave `SessionKey(origin, principal, session_id)` + `turn`. Hoy `principal`
  es siempre `"local"`; la clave ya tiene la forma que necesitara el PR D, asi
  que la tabla no habra que migrarla.
- SQLite en WAL con `busy_timeout = 5000 ms`. Regresion s5: 8 hilos + 2
  procesos, 1500 escrituras, 0 perdidas (con `busy_timeout = 0` el mismo test
  falla; antes se perdia el 71%). Corre en Linux y Windows (CI); usa
  multiprocessing `spawn`, porque `fork` no existe en Windows.
- `PRAGMA synchronous=NORMAL` (aprobado 2026-12-10). Con el FULL por defecto,
  en Windows cada commit hace `FlushFileBuffers`; el lock de escritura duraba
  tanto que s5 perdia 1-3 de 1500 escrituras por `SQLITE_BUSY` (3 de 4 jobs).
  Trade-off: en WAL, NORMAL no corrompe la base, pero un corte de luz o caida
  del SO puede deshacer el ultimo commit. Efecto: ese turno no se encuentra y
  el siguiente parte de celula fresca con aviso (o el 409 ve un turno menos).
  El Parquet cientifico no depende de esta base. Descartados: `BEGIN IMMEDIATE`
  (sin mejora medida) y lock por proceso (2-4x mas lento).
- TTL 24 h (`BIOLAB_STATE_TTL_S`). Se valida al ARRANCAR (lifespan de FastAPI):
  0, negativo, NaN, infinito, no numerico o mas de un ano (error de unidades
  tipico: milisegundos) tumban el proceso. Las filas caducadas se purgan al
  abrir la base y no cuentan para el 409.
- El payload es JSON con `allow_nan=False`: un NaN se rechaza al escribir.
  Estado corrupto, de otro `STATE_FORMAT_VERSION` o caducado: celula fresca y
  aviso en `homeostasis_warning`, nunca un 500.
- Se guardan los 4 ultimos turnos por sesion.

## 409

Reenviar un turno MENOR que el ultimo guardado de la sesion devuelve 409 sin
escribir nada. Reenviar el MISMO ultimo turno se permite: es un reintento,
parte del mismo estado t-1 y da la misma fisiologia. Limitacion conocida: la
comprobacion y el guardado no son atomicos; dos peticiones simultaneas de la
misma sesion pueden cruzarse.

## Origen playtest (lo que declara el cliente)

- `client_mode: "playtest"` en el cuerpo o `X-Client-Mode: playtest` (sin
  distinguir mayusculas). Basta una de las dos senales; un valor de cabecera
  desconocido da 422.
- Regla cero de `is_clean()`: `client_origin != "science"` →
  `(False, "external_playtest")`, antes que cualquier otra regla.
- Doble barrera: las filas de playtest se escriben en
  `BIOLAB_PLAYTEST_DATASET_DIR` (por defecto `data/playtest`) y nunca en
  `BIOLAB_DATASET_DIR`; la configuracion rechaza que sean el mismo directorio.
  Se guardan siempre, con o sin `filter_clean`.
- El estado de playtest vive en SQLite con su propio `origin`: la misma
  `session_id` en ciencia y en playtest son dos celulas distintas.

**Limite de seguridad:** hasta el PR D, un cliente que no declara nada cuenta
como ciencia. Mientras tanto el servidor debe escuchar solo en 127.0.0.1.

---

# Fase siguiente (PRIORIDAD CRITICA antes de abrir a terceros) — PR D

Despliegue previsto: FastAPI y Streamlit en la workstation (RTX 5070), solo en
127.0.0.1, expuestos a los probadores unicamente con `tailscale serve` (nunca
Funnel) y ACL de la tailnet. Los probadores no ven el codigo.

El PR C deja hecho lo que depende del contrato (columna `client_origin`, regla
cero, directorio separado, clave compuesta). Falta que **el origen lo decida el
servidor y no el cliente**, con denegar por defecto:

| Senal | Origen |
|---|---|
| Token de cliente `playtest` (`Authorization: Bearer`), que Streamlit manda en todas sus llamadas | `playtest` |
| `Tailscale-User-Login` de un usuario distinto del propietario (solo fiable detras de `tailscale serve`, que borra la que mande el cliente) | `playtest` |
| Token `science`, o local sin token con `BIOLAB_ALLOW_LOCAL_SCIENCE=1` | `science` |
| Cualquier otra cosa | `playtest` |
| `client_mode` / `X-Client-Mode` | solo puede bajar a `playtest` (ya implementado) |

Ademas: `principal` real en `SessionKey` (login de Tailscale o id del token) y
403 si otro principal usa la sesion; semaforo de GPU con 429 y `Retry-After`;
`/docs` oculto para playtest. Alternativa a valorar: dos instancias (ciencia y
playtest) si la GPU aguanta dos copias del modelo.

---

# v2.7.0 (PR E) — decisiones del 2026-12-10, puntos 2 a 4

- **Estimulo mas largo que el turno → 422.** `optics.duration_s >
  turn_duration_s` es fisicamente incoherente (la carga de toda la ventana
  entraria en el primer subpaso de 1 s). Para estimular mas tiempo se alarga
  el turno.
- **La carga optica se reparte sobre su ventana.** Al exigir la ventana dentro
  del turno aparecio el artefacto: con un turno de 10 s y 10 s de estimulo, los
  1467 pC entraban enteros en el primer subpaso de 1 s y se racionaba un ATP que
  la celula si podia pagar a lo largo de la ventana. Ahora la carga ionica y la
  ROS se reparten en proporcion al solape de cada subpaso con
  `[0, optics.duration_s]`; lo quimico, el boss y la sintesis proteica siguen
  entrando en el primer subpaso. Con `turn_duration_s = 1.0` no cambia nada (el
  golden y la comparacion de punta a punta contra main siguen identicos). En el
  combo, la carga sumada se reparte sobre la ventana mas larga de sus brazos:
  aproximacion declarada, exacta cuando comparten ventana. `DATASET_VERSION`
  pasa a 2.4.0 porque cambian los valores de las filas con dt != 1.
- Consecuencia medida: el test que forzaba un colapso con 10 s de estimulo en
  un turno de 1 s ya no es valido. Con la ventana dentro del turno, una celula
  sana no colapsa de un solo golpe (ATP final 0.55 con 1 s y 200 mW; 0.82 con
  10 s); el test parte ahora de una celula ya castigada (ATP 0.3, toxina 0.7).
- **Constantes provisionales, sin fuente.** No salen de ningun dato; se
  mantienen hasta tener uno y se marcan asi en el codigo:

  | Constante | Valor | Uso |
  |---|---|---|
  | `ATTENUATION_FLOOR` | 0.02 | suelo del factor de atenuacion transcripcional |
  | `DOSE_ACTIVITY_THRESHOLD` | 1e-3 | peso por debajo del cual una dosis disparada deja de actuar y se poda |

- **Playtest aislado fisicamente.** Ademas de `is_clean=False`, ciencia
  (`BIOLAB_DATASET_DIR`, `data/solutions`) y playtest
  (`BIOLAB_PLAYTEST_DATASET_DIR`, `data/playtest`) no pueden coincidir ni estar
  uno dentro del otro: pyarrow lee un dataset de forma recursiva, y con playtest
  dentro de ciencia una lectura del Parquet cientifico arrastraria sus filas. El
  servidor no arranca con esa configuracion y, si cambia en caliente, responde
  503 sin escribir. Las salidas viven en `data/` (ignorado por git) y no en
  `shared_data/`, que es entrada versionada.

---

# v2.5.0 — puerta M ≥ 5 y primera carga en GPU

- **Puerta `n_samples ≥ 5`** (`MIN_SAMPLES_CLEAN` en `biolab/dataset.py`; antes 4),
  decidido por el propietario para alinearla con la regla del proyecto (M ≥ 5 a
  T = 0.7). El contrato de entrada sigue aceptando 4..32 por compatibilidad: una
  fila con 4 muestras se guarda pero sale `muestreo_insuficiente`. Los valores
  numéricos son los de 2.4.0; cambia qué filas son `is_clean`, por eso sube la
  versión.
- **`transformers ≥ 4.56`** en `requirements-gpu.txt`: `inference.py` pasa
  `dtype=` a `from_pretrained`, que no existe antes de esa versión.
- **`scripts/gpu_first_load.py`**: diagnóstico de entorno, Hub, carga NF4 e
  inferencia mínima por la ruta real del juego; falla con código y causa
  probable, nunca cae al surrogate. No escribe en el Parquet.
- **Dependabot** ya no toca la pila GPU (`exclude-paths` + `ignore`).
- **Sin offload, todo en la GPU 0** (`device_map={"": 0}`, antes `"auto"`): con un
  solo GPU es lo mismo cuando cabe, y cuando no cabe falla en vez de planificar
  offload. Plan [2b] medido: ~8.85 GiB frente a 10.78 libres.
- **`CELLGEMMA_CPU_OFFLOAD`** (vacío por defecto), plan B. Primera carga real en la RTX 5070:
  NF4 con `device_map="auto"` no cabe en 11.9 GiB porque bnb deja los embeddings en
  bf16. Con la variable, `device_map_from_names` asigna a CPU (fp32,
  `llm_int8_enable_fp32_cpu_offload`) los módulos cuyo nombre contiene algún patrón y
  el resto a la GPU 0; nunca disco. Un patrón que no coincide con nada es error.

## Modo juego y modo traslacional (propuesta, sin implementar)

`[hipotesis]` Nada de esta sección está en el código. Queda escrita para que la decisión se tome una
vez y no se mezclen dos cosas que hoy conviven en la misma fila.

El motor aplica `HomeostasisState` —ATP, fototoxicidad, ejes hormonales con semividas comprimidas,
constantes 0.02 y 1e-3 marcadas **[provisional, sin fuente]**— *encima* de la predicción
transcriptómica. Eso es coherente como sistema dinámico de exploración, y es exactamente lo que no
puede estar en una salida con pretensión traslacional: una heurística sin calibrar contaminaría una
predicción que sí tiene procedencia.

La separación propuesta:

- **Modo juego** (hoy): `HomeostasisState` encima de la predicción. Es el simulador.
- **Modo traslacional**: CellGemma sobre perfiles basales reales (`controls_sample.json`, `x_ctrl`
  más el prior empírico `Δ̄`) y el decoder del dataset, sin ninguna capa heurística encima.

Dos salidas distintas, nunca la misma fila. Antes de escribir código hay que decidir si el modo
traslacional es un `INFERENCE_BACKEND` aparte o un indicador de la fila, porque lo segundo cambia la
distribución de salidas y sube `DATASET_VERSION`.

### Lo que el contrato oficial pide y el repositorio no construye

Medido comparando `biolab/cellgemma.py` con el informe técnico y la guía:

| Campo | Guía oficial `[docs]` | Informe `[paper M.1.1, Tablas M.1 y M.3]` | Aquí |
|---|---|---|---|
| Frase de interactoma STRING | sí (`kg_sentences.json`) | sí | sí |
| `Gene description:` | no | sí | no |
| `Cell name:` y `Cell line description:` | no | sí | no |
| `Drug name/SMILES/Concentration` | sí | sí | sí (`drug_text`, sin usar) |
| `Drug description:` | no | sí | no |

`[paper M.1.1]` El bloque de metadatos biológicos del informe dice, literalmente para las
perturbaciones genéticas, que aporta los símbolos de los genes diana, **resúmenes funcionales** y las
triples de STRING serializadas, y remite a la Tabla M.3; esa tabla muestra los campos
`Gene description:`, `Cell name:` y `Cell line description:`. La guía de inferencia no los incluye y
nosotros seguimos la guía. No es un error, pero significa que nuestro
prompt es un subconjunto del que vio el modelo en entrenamiento, y eso puede costar exactitud. Queda
en `TODO.md`; medirlo exige el conjunto retenido, que tampoco tenemos.
