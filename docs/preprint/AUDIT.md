# Auditoría fría del borrador de preprint (2026-12-15)

Revisión adversarial de las afirmaciones del borrador `PREPRINT_DRAFT.md` contra lo que hay medido
en este repositorio (`main` en `cff9f62`, rama de trabajo `claude/project-thread-udj551`). El
criterio es uno solo: **si un revisor pidiera el número, ¿existe y dice lo que decimos?** Donde la
respuesta es no, está aquí.

Nada de esto se arregla escribiendo mejor. Diez de los catorce puntos son mediciones que faltan o
etiquetas de procedencia que no cuadran.

---

## A1. Las dos citas estaban mal, y una de ellas mal del todo — CORREGIDO

Verificado contra la API de bioRxiv (`mcp__bioRxiv__get_preprint`, 2026-12-15).

| Lo que decía el encargo | Lo que es |
|---|---|
| `10.1101/2026.12.05.771555v2` | **`10.64898/2026.12.05.771555`, v1, publicado 2026-12-08** |
| `10.1101/2026.12.06.771668v2` | **`10.64898/2026.12.06.771668`, v1, publicado 2026-12-08** |
| «Mechanistic OOD audit of static-prior anchoring» | **«Out-of-distribution audit and post-hoc calibration of the CellGemma single-cell foundation model»** |

- El prefijo DOI **no es `10.1101`** en ninguno de los dos, y **no existe la v2** de ninguno: los
  dos son v1 del 8 de diciembre. Citar `10.1101/...v2` habría sido una cita inexistente.
- El título del segundo es otro. Autores reales: Pham TL, Nguyen DK, Dang Dinh PD (Hanoi Medical
  University). El primero es de un solo autor: Lee OK (MacKay Memorial Hospital).
- El número que sí cuadra: **Jaccard 0,52 en K562** está literalmente en el resumen de Lee, junto a
  ~0,30 en entradas de motoneurona y correlación de rango > 0,94 al cambiar de precisión.

> **Corrección fechada (2026-12-23, `v1.4`):** la afirmación histórica «no existe la v2 de ninguno»
> queda desactualizada. Ambos preprints publicaron **`v2`** en bioRxiv (prefijo `10.64898/` intacto):
> `Lee (2026)` `doi:10.64898/2026.12.05.771555` **`v2` (`2026-12-10`)** y `Pham et al. (2026)`
> `doi:10.64898/2026.12.06.771668` **`v2` (`2026-12-14`**, título actualizado *Mechanistic
> out-of-distribution audit of static-prior anchoring and post-hoc calibration in CellGemma*, **5
> autores**: Pham TL, Nguyen DK, Dang Dinh PD, Nguyen Dang LC, Pham CP — consistente con
> `docs/notebook_context.md:28,46`). El texto original de `§A1` se conserva como registro histórico.

**Lo que dicen de verdad, y que conviene más que lo que suponíamos:**

- Pham et al. no «auditan el anclaje al prior»: miden CellGemma en 5 cohortes OOD (225.517 células,
  63 unidades) y encuentran que **pierde contra el mean-shift por −0,1435** y contra Geneformer por
  −0,1540 (FDR < 0,0001), con autoconsistencia Jaccard = 0,1121 y colapso por permutación de genes.
  Eso es un **contraste de regímenes** con nuestro +0,0144 en el split oficial, y es una serie
  coherente (publicado +0,116 → nosotros +0,0144 → RPE1 −0,0158 → ellos −0,1435). Ese encuadre es
  más fuerte que el que pedía el encargo y además es verdad.
- Pham et al. también reportan que **la atenuación estática por lista de genes NO generaliza** a
  genes de órgano vital retenidos. Eso es una advertencia directa contra `ATTENUATION_FLOOR`, que
  está aparcado en este proyecto. Conviene citarlo como razón para no implementarlo.
- Lee añade que «la inferencia en media precisión falla de plano en los modelos Gemma 4». Nosotros
  corremos bf16 sin problema, así que **no cites eso como contradicción**: casi seguro habla de
  fp16, no de bf16, y no lo hemos comprobado.

## A2. Los resultados de HepG2 y RPE1 no existen en el repositorio

Comprobado: `RISK_ASSESSMENT_AND_MITIGATION.md` termina en la §21 y **todo lo que documenta es
K562**. `TODO.md` línea 544 marca el Paso 4 (HepG2/RPE1) como **«EN CURSO»**. El repositorio tiene
las listas de dianas y las células control (PRs #100, #102, #104) pero **ni un solo JSON de
resultados ni una sección de prerregistro** para esas dos líneas. El dispositivo del propietario no
está conectado a esta sesión, así que no he podido abrir `D:\AI\stuffforai\runs\informes_nf4\`.

Consecuencia práctica, y es la más grave de todo este documento: **el 60 % del manuscrito se apoya
en números que no tienen rastro de auditoría**, justo lo que hizo fuerte al resultado de la §9.
Antes de publicar hacen falta **RISK §22 (HepG2) y §23 (RPE1)** con el prerregistro, el criterio
Go/No-Go y los números medidos, igual que §9 a §21. Marcado en el borrador como
`[UNVERIFIED IN REPO]` en cada sitio donde aparece.

## A3. La etiqueta de precisión del bloque K562 no cuadra

El mensaje encabeza los resultados de hoy con «NF4 3 células × 2 réplicas, tope 400» y luego lista
K562 como «bf16 + NF4». Medido en RISK:

- `rho_partial = +0,4179` (§19.1), `flip top50 = 73,21 %` y `consenso = 57,14 %` (§20.1) y
  `upper half top50 = 92,0 %` (§21.1) se calculan **todos sobre `*_bf16.json`**.
- `41/61` (§9.2) viene de `holdout_k562_oficial`, que es **bf16 y una sola célula con 6 réplicas**,
  no 3 × 2.
- Lo único NF4 de K562 son la réplica de §14 y la calibración pareada de §15.4.

Los números son correctos; la etiqueta de procedencia no. En el borrador cada bloque lleva su
precisión y su lote. Si un revisor cruza «NF4 3 × 2» con el JSON `bf16` del lote de una célula, el
manuscrito pierde credibilidad entera por una etiqueta.

## A4. El encuadre que pedía el encargo es falso, y lo he escrito al revés

Pedido: posicionar el consenso de 3 células + sign-flip + calibración como «solución empírica
directa» a 771555 y 771668.

Lo que mide nuestra §14: al cambiar la **célula control**, `jaccard_topk` cae de 0,336 a 0,260
(bf16) y de 0,338 a 0,255 (NF4), q < 0,0001. Eso **confirma** la inestabilidad de listas que
reporta Lee; no la resuelve. Un resultado que reproduce el problema en un eje nuevo no es una
solución del problema, por mucho que en el mismo trabajo haya un filtro que lo mitigue.

Escrito en el borrador como: **confirmación independiente en un segundo eje y en dos precisiones**
(§3.2) + **mitigación con coste cuantificado** (§3.3: +5,22 pp de exactitud direccional a cambio de
descartar ~60 % de los genes nombrados). Nunca «solución».

## A5. Nuestra auditoría de precisión está escrita en las métricas que el paper de Lee acusa

Esta es la objeción técnica que más daño hace y no la veo mencionada en ningún sitio del proyecto.

Lee dice, literalmente en su resumen: la correlación de rango se mantiene **> 0,94** mientras la
lista nombrada cambia, con **Jaccard ~0,52** en K562. Nuestra respuesta a ese paper consiste en
reportar `sign_agreement = 99,54 %` y `lfc_spearman = 0,9862 / 0,9868`, que son **exactamente
métricas del tipo que su paper declara insuficientes**, medidas sobre el vector decodificado.

**No tenemos `jaccard_topk` entre bf16 y NF4 emparejados en el contrato actual.** Lo único que hay
es la calibración del 12 de diciembre (intra ≈ 0,38, inter 0,4526, ninguna sobrevive al FDR), sobre
un contrato superado y con las colas degeneradas dentro: su propio archivo de memoria dice que hay
que recalcularla sobre prefijos aprovechables antes de usarla como línea base.

Es una medición **gratis, en CPU, sin GPU**: los 5 centinelas por línea ya existen en disco. Hasta
que esté, el manuscrito no puede decir que responde a Lee en el eje de precisión; solo que lo
confirma en el eje de célula. Así está escrito (§3.5, último párrafo).

**Recomendación:** correr `jaccard_topk` emparejado bf16 vs NF4 sobre los centinelas de las tres
líneas antes de publicar. Si sale ~0,5 como en Lee, el manuscrito gana su resultado más citable:
replicación independiente del número exacto de otro grupo. Si sale alto, tenemos una discrepancia
real con un preprint publicado, que también es publicable. En los dos casos ganamos.

## A6. RPE1: el criterio primario FALLA y el titular es un subgrupo post-hoc

Medido (según su mensaje): Pearson Δ global **16/39, −0,0158** → el modelo **pierde**. El 99,35 % y
el 100,00 % salen del filtro de consenso, aplicado **después** de saber que el global falla.
*(Nota de actualización 2026-12-22: tras la auditoría en `main` (`PREPRINT_DRAFT.md`), los valores
actualizados son `94.2 %` para RPE1 y `83.1 %` para HepG2 — antes `81.25 %`; el texto histórico se
conserva intacto.)*

Bajo su propia regla (RISK §6.4, que es la que da valor a la §9), eso es **exploratorio, no
confirmatorio**. Un preprint que abra con «99,35 % de precisión de signo en célula sana» y entierre
el 16/39 es exactamente el tipo de lectura que este proyecto lleva dos semanas evitando. En el
borrador RPE1 abre con el fallo del criterio primario y el filtrado va etiquetado como subgrupo.

Y tres objeciones concretas al 99,35 %:

1. **Falta el mean-shift pareado sobre los mismos 321 genes.** En K562, la misma comparación dio
   69,47 % (modelo) vs 67,78 % (prior): una brecha de 1,69 pp. Sin el número del prior, un 99,35 %
   absoluto no es evidencia de señal del modelo, puede ser una propiedad de los genes de consenso.
   **Es la medición que más falta de todo el manuscrito** y es gratis.
2. Se calcula sobre mediana 321 genes de 8.072 compartidos, ~4 % del transcriptoma medido, y un 4 %
   seleccionado. No se cita junto a una exactitud transcriptómica sin decirlo.
3. 100,00 % es una métrica en su techo. Ya aprendimos con `sign_agreement` (§14) que una métrica
   saturada no discrimina. Hace falta la **mediana de flips por diana** al lado; en K562
   `top50_named` era 6. Con 6 flips, un 100 % es «6 de 6».

## A7. HepG2: el ensamble de 3 células cambia el signo del resultado, y no está controlado

c0 −0,0096, c1 −0,0018, c2 −0,0103, ensamble **+0,0109** (24/35, p = 0,0015). Promediar tres
células invierte el signo del criterio primario. Dos explicaciones encajan igual de bien:

- diversidad de estado celular acercándose a la media poblacional que pide la métrica
  `[paper M.3.3.2]`, o
- **simple reducción de varianza**: cada célula promedia 2 réplicas y el ensamble promedia 6.

**El diseño no las separa**, porque el control correcto es 6 réplicas de UNA célula —que es
justamente lo que es `holdout_k562_oficial` y lo que no existe para HepG2. Mientras no exista, la
frase defendible es «el ensamble de 3 células gana donde cada célula con 2 réplicas pierde», no «la
diversidad celular rescata la señal». Escrito así en §3.6.

## A8. La regla de selección de dianas cambia entre tejidos, y el encargo la describe mal

Medido en los ficheros del repo:

| Línea | Unión de folds | Intersección 3 folds | n corrido |
|---|---|---|---|
| K562 | 838 | 33 | **61, sorteadas (semilla 20261213) de 768 con efecto** |
| HepG2 | 822 | **36** | **35** |
| RPE1 | 967 | **39** | **39** |

K562 es un **sorteo aleatorio de un pool filtrado por efecto**. HepG2 y RPE1 coinciden con la
**intersección de los tres folds**, que es una muestra determinista y estructuralmente distinta
(genes retenidos en *todos* los folds). Por tanto la réplica multi-tejido es una réplica de la
**prueba**, no del **procedimiento de muestreo**, y el encargo describe los tres como «subconjuntos
sorteados», que solo es cierto en K562.

Dos preguntas abiertas que debe contestar usted:
- **¿Cuál de las 36 dianas de HepG2 se cayó, y por qué?** (vocabulario, verdad, o generación).
- **¿Se aplicó el prefiltro por fuerza de efecto en HepG2 y RPE1, como en K562?** Si no se aplicó,
  los tres números no se comparan como iguales y hay que decirlo; si se aplicó, hay que decir
  cuál fue el corte.

## A9. No hay prerregistro para HepG2 ni para RPE1

El valor entero de la §9 vino de que el umbral (39 aciertos) estaba escrito antes de generar.
Para HepG2 y RPE1 no hay nada escrito. Dos lecturas posibles, y son muy distintas de cara a un
revisor:

- **Réplica de una prueba ya prerregistrada** (misma métrica, mismo tope, misma convención, mismo
  criterio de victoria, solo cambia el tejido): es legítimo y fuerte. Basta decir en métodos que
  el endpoint se hereda de §7–§8 y no se prerregistró de nuevo.
- **Métrica elegida después de mirar**: no lo es. El caso de RPE1 tiene exactamente esa forma (el
  global falla, el filtrado se reporta).

**Lo que hay que hacer**: escribir §22 y §23 declarando cuál de las dos lecturas aplica a cada
tejido, antes de publicar. No es cosmética: es la diferencia entre «réplica preregistrada en tres
líneas» y «un acierto y dos exploraciones».

## A10. Los centinelas n = 5 no sostienen la palabra «equivalencia»

`lfc_spearman = 0,9862 / 0,9868` y acuerdo de signo 99,88 % / 100,00 % con **n = 5 dianas**. El
ABIERTO 1 de la calibración de precisión (12 de diciembre) ya dice que un Wilcoxon no significativo
no prueba equivalencia y que falta TOST con margen predefinido o IC bootstrap. Con n = 5 eso no ha
mejorado: cinco dianas no establecen equivalencia de nada. En el manuscrito dice **«no degradation
detected»**, nunca «equivalent». La única afirmación de equivalencia con algo de base es la de
K562 (§15.4: 61 dianas × 3 células, q ≥ 0,615, ρ = 0,8473), y aun esa es «no significativo», no
«equivalente».

## A11. Métricas saturadas: la regla ya la fijamos y hay que aplicarla a todos

`sign_agreement` quedó excluida de toda inferencia en §14 por estar saturada en 1,0. La misma
objeción vale para el **100 % de HepG2 Top-50** y el **100,00 % de RPE1 sign-flip**: hay que dar el
denominador (flips/diana) al lado de cada porcentaje. Si no, un revisor supondrá —con razón— que el
100 % es sobre unos pocos genes. En K562 la mediana era de 6 flips en `top50_named` y 14 en
`consensus_3cells`.

> **Estado `v1.4` (2026-12-23):** **CERRADO en medición CPU** (`RISK §35.3`; `torch 2.15.0+cpu` instalado
> localmente en `.venv`, no en `uv.lock`): los `100.00 %` de `Top-50` en `HepG2` y `RPE1` descansan efectivamente sobre
> medianas de `0.0–1.0` flips/diana (p. ej. `RPE1 union80 NF4 top50`: mediana `0.0` flips/diana,
> `58/80` con cero flips, `147/155 = 94.84 %` agrupado; `consensus_3cells`: `89.13 %`, `p = 0.0791`,
> NS). **Sigue abierto a nivel de script** por la deuda `read_bulk_truth()` → `read_truth()` en
> `scripts/sign_flip_eval.py:156` (`RISK §23.2`).

## A12. La verdad de referencia es la misma limitación en los tres tejidos

Una fila de pseudobulk por diana, sin `p_adj`, con top-200 por magnitud en lugar de significativos,
y construida igual en K562, HepG2 y RPE1. Por tanto **la réplica multi-tejido no es independiente
de esa limitación**: un error sistemático de la verdad se propagaría idéntico a los tres
resultados. Está en la limitación 6 del borrador. Es la objeción que yo haría como revisor.

## A13. Afirmaciones del encargo que el borrador ha rebajado deliberadamente

| Encargo / mensaje | Borrador |
|---|---|
| «solución empírica directa» a 771555 y 771668 | confirmación en un segundo eje + mitigación con coste medido |
| «validación multi-tejido completa en 3 líneas humanas» | tres líneas inmortalizadas, dos transformadas; RPE1 falla el primario |
| «RPE1 sana da 99,35 % de precisión» | el primario pierde 16/39; el 99,35 % es subgrupo post-hoc sobre ~4 % del transcriptoma |
| «auditoría pareada NF4 vs bf16 cerrada en los 3 tejidos» | cerrada en K562 (n=61×3); en HepG2 y RPE1 son 5 centinelas y no cierra nada |
| «el ensamble de 3 células rescata la señal» (HepG2) | gana donde cada célula con 2 réplicas pierde; M y célula están confundidos |

Si alguna de esas rebajas le parece excesiva, dígalo y la escribo como usted quiera: son decisiones
científicas suyas. Lo que no haré es dejarlas en la versión fuerte sin que usted lo haya decidido.

## A14. DepMap HepG2/RPE1: el cambio de signo contra K562 NO existe — son cantidades distintas

Comprobado en el código antes de escribir nada, como pedía el encargo:

- K562 `rho_partial = +0,4179` (§19.1) sale de `scripts/mito_confounder_check.py`, que correlaciona
  **`pred_resid_score` contra `true_resid_score`** residualizando los rangos contra `gene_effect`.
  Es *acuerdo modelo-verdad controlando por esencialidad*; positivo = bueno.
- Los de hoy, −0,185 y −0,150, salen del esquema de `scripts/depmap_essentiality.py`, que
  correlaciona **`gene_effect` contra el margen**. Es *dependencia rendimiento-esencialidad*;
  cero = bueno.

**No son comparables y no hay inconsistencia entre tejidos.** El número homólogo de K562 es el del
PR 78: `Spearman(gene_effect, margen) = −0,167` (p = 0,20, n = 60). Puesto al lado:

| Línea | ρ(gene_effect, margen) | p | n |
|---|---|---|---|
| K562 (`ACH-000551`, PR 78) | −0,167 | 0,20 | 60 |
| HepG2 (`ACH-000739`) | −0,185 | 0,286 | 35 |
| RPE1 (`ACH-002464`) | −0,150 | 0,363 | 39 |

Los tres coinciden en signo y magnitud, y los tres son no significativos. Eso es una **ausencia
consistente de dependencia detectada**, que es un resultado más limpio que el que temía el
encargo, pero no es «el margen no está confundido»: es «con n de 35 a 60 no lo detectamos».
Escrito así en §3.8, con el precedente del PR 78 citado en el propio texto para que nadie lo lea
como prueba de ausencia. Nota: el resultado del PR 78 **sigue sin estar escrito en RISK**, así que
el manuscrito lo cita de un PR y no de una sección; conviene llevarlo a RISK con §22/§23.

## A15. La estratificación esencial / no esencial puede ser la estratificación por fuerza, medida dos veces

Es el punto que más me preocupa de los números nuevos, y no lo he visto planteado.

La §21 ya midió que la exactitud direccional sigue a la fuerza de la perturbación: `top50_named`
pasa de 62,0 % en `lower_half` a **92,0 %** en `upper_half` (p = 0,0006). Los genes esenciales
producen, por construcción, respuestas transcriptómicas más fuertes. Por tanto el salto
99,1 % / 60,3 % (HepG2) y 100 % / 80,7 % (RPE1) **puede ser el mismo eje**: no un control
independiente de confusión, sino `delta_l2` con otro nombre.

Diagnóstico barato, sin GPU: dar la mediana de `delta_l2` por estrato, o la parcial de la exactitud
contra `gene_effect` controlando `delta_l2`. Si los estratos difieren en fuerza, la lectura
«DepMap blinda frente a un revisor biólogo» se invierte: un revisor biólogo preguntará
exactamente esto.

El 60,3 % sobre **13 dianas** de HepG2, además, está cerca del azar para una tasa de acierto de
signo, y **por debajo** de la línea base del mean-shift medida en conjuntos comparables de K562
(62–68 %). En el borrador va en Resultados con la n a la vista y en Limitaciones como «no
afirmamos señal superviviente ahí», no como «sobrevive señal real». Y falta, otra vez, lo mismo que
en §A6.1: **el mean-shift pareado sobre los mismos estratos**. Sin él no se puede atribuir ni el
99,1 % ni el 60,3 % al modelo.

## A16. `multicell_consensus_filter.py` tenía `k562` cableado: ¿de dónde salen el 99,35 % y el 81,25 %?

Hallazgo al ir a medir la línea base que falta en §A6.1. Hasta este PR,
`scripts/multicell_consensus_filter.py` llamaba a `cg.load_decoder("k562", ...)` y
`cg.load_control_cell("k562", ...)` **con la cadena literal**, sin ninguna bandera para cambiarla.

Esa es la parte del hallazgo que no depende de nada más: apuntado a un lote de HepG2 o de RPE1, el
script cargaría igualmente el **decoder de k562** y las **células control de k562**, y decodificaría
los deltas de otra línea con el decoder equivocado. El resultado no sería un número peor: sería otro
número.

Corrección de un argumento mío más débil: escribí antes que `controls_sample.json` del hub «no trae»
`hepg2` ni `rpe1`. Eso lo **inferí** de que los PRs #102 y #104 añadieran células control locales
(`shared_data/hepg2_controls_sample.json`, `shared_data/rpe1_controls_sample.json`), y no lo he
verificado: el fichero del hub pesa 65 MB y desde este hilo no lo descargo. El log del lote Tahoe de
hoy muestra que ese mismo fichero **sí** trae `tahoe`, así que la inferencia era floja y queda
retirada. La conclusión no cambia, porque se sostiene sobre el decoder cableado.

Es decir: **tal como está en `main`, ese script no puede haber producido los números de consenso de
HepG2 ni de RPE1.** O se corrió una copia local modificada, o salieron de otro script.

### A16.1 Resuelto por el propietario (2026-12-15 18:04Z): la ciencia está bien, la auditabilidad no

Confirmado por él, y esto **cierra el riesgo científico**:

- **Generación:** `holdout_hepg2_cellidx_nf4` (35) y `holdout_hepg2_centinela5_bf16` (5) con
  `--dataset hepg2 --controls-json shared_data/hepg2_controls_sample.json`; los dos de RPE1 (39 y 5)
  con `--dataset rpe1` y su fichero de controles.
- **Evaluación:** no se usaron los scripts cableados a `k562`. Se cargó explícitamente
  `cg.load_decoder("hepg2"/"rpe1")`, `decoders/{hepg2,rpe1}/mean_delta_global.json`,
  `shared_data/{hepg2,rpe1}_controls_sample.json` y sus `.h5ad`.

Lo que **no** cierra, y es lo único que queda de este punto: **el código que produjo esos números no
está en el repositorio.** La evaluación la hizo Antigravity con carga explícita, fuera de los
scripts versionados, así que hoy un revisor no puede reproducir el 99,35 % ni el 81,25 % desde
`main`. No es una duda sobre el número: es que el número no es auditable todavía.

**Comprobación gratis que lo cierra del todo, y que además valida el PR 107:** correr
`scripts/multicell_consensus_filter.py --dataset hepg2|rpe1 --controls-json ...` sobre esos mismos
lotes. Si reproduce las cifras de Antigravity, el resultado queda auditable desde el repositorio y
el `[UNVERIFIED IN REPO]` del manuscrito se cae; si no las reproduce, hay una diferencia de método
entre su carga explícita y la del repo que hay que encontrar antes de publicar. En los dos casos se
sabe algo que ahora no se sabe, y de paso sale la línea base del `mean-shift` de §A6.1, que es el
número que de verdad falta.

Este PR añade `--dataset` y `--controls-json` al script para que esa comprobación sea posible desde
`main`, sin cambiar nada del cálculo.

> **Estado `v1.4` (2026-12-23):** **CERRADO en `multicell_consensus_filter.py` (PR #107) y en el
> decoder de los 6 scripts auxiliares (PR #133)** (`RISK §23.1–§23.2`). **Sigue abierto** el lado de
> la verdad en **10** scripts que aún invocan `read_bulk_truth()` (9 con `--dataset`: `confirm_truncation`,
> `margin_by_cell`, `module_response_eval`, `named_gene_enrichment`, `named_genes_accuracy`,
> `normalized_recovery`, `sign_flip_eval`, `source_phrase_effect`, `truncation_sweep`; más `select_effect_targets`) y
> fallan con `TruthBulkError` sobre los `.h5ad` de `HepG2`/`RPE1` (`RISK §23.2`).

## A17. Mediciones que faltan, por orden de rendimiento (todas sin GPU)

Las tres primeras ya tienen script en el repo y solo necesitan una corrida en su máquina, porque
los lotes viven en su disco y en su Drive y este hilo no los alcanza. Comandos exactos en
`docs/preprint/MEDICIONES_PENDIENTES.md`.

1. **`jaccard_topk` pareado bf16 vs NF4** (§A5) → `scripts/precision_jaccard_paired.py`. Es la que
   convierte el manuscrito en una réplica directa de Lee (2026). Coste: CPU, minutos.
2. **Mean-shift pareado sobre los genes de `consensus_3cells` en RPE1 y HepG2** (§A6.1) →
   `scripts/multicell_consensus_filter.py --dataset hepg2|rpe1 --controls-json ...`, que ya emite
   `consensus_3cells_ms_acc`. Sin ella el 99,35 % no es atribuible al modelo. Coste: CPU, minutos.
3. **Línea base y `delta_l2` por estrato DepMap** (§A15) → `scripts/depmap_strata_baseline.py`.
   Decide si la estratificación por esencialidad es un control independiente o la de fuerza con
   otro nombre. Coste: CPU, minutos.
4. **Mediana de flips por diana** en los Top-50 de HepG2 y RPE1 (§A11). Coste: trivial.
5. **RISK §22 y §23** con prerregistro declarado y números medidos, incluido el DepMap n=60 del
   PR 78, que sigue sin estar escrito (§A2, §A9, §A14). Coste: escritura.
6. **Control de 6 réplicas en una célula para HepG2** (§A7), para separar M de diversidad celular.
   Coste: GPU, ~2 h. Es la única de la lista que necesita GPU, y puede esperar a después de Tahoe.

| Ítem §A17 | Estado `v1.4` (2026-12-23) | Evidencia |
| :---: | :--- | :--- |
| 1 | **COMPLETADO** en HepG2, RPE1 y Tahoe *(pend. K562 `NF4` `cellidx` si no está archivado localmente)* | `RISK §23–§24, §26–§27, §29, §33.1` |
| 2 | **COMPLETADO** (`inter` `bf16`/`NF4` + `union80` `NF4`) | `RISK §23.1–§23.2, §33.1–§33.2` (PR #107) |
| 3 | **PARCIAL** (`mean-shift` listo; `delta_l2` por estrato pendiente; `ACH-002464` = `RPE1-SS6`) | `RISK §23.1–§23.2, §35.4` |
| 4 | **CERRADO en medición CPU** *(deuda `read_bulk_truth()` abierta en 10 scripts)* | `RISK §23.2, §35.3` |
| 5 | **COMPLETADO** (`RISK §22–§24` en PR #113; `PR #78` K562 registrado en `RISK §35.4`) | `RISK §22–§24, §35.4` |
| 6 | **PENDIENTE** (`HepG2` y `RPE1` `1×6`, GPU) | `MEDICIONES_PENDIENTES.md` §6 |

---

## Cierre de auditoría (2026-12-15, `main` @ `aded17c` + PR #113)

Todos los marcadores `[UNVERIFIED IN REPO]` y `[TAHOE_RESULTS]` de `PREPRINT_DRAFT.md` han sido
cerrados con código versionado en `main` (PRs #107, #108, #109, #110, #111, #112) y documentados en
`RISK_ASSESSMENT_AND_MITIGATION.md` §23–§24 (PR #113):

- **Reproducibilidad y determinismo:** `diff = 0` bit-a-bit en re-ejecuciones de
  `scripts/multicell_consensus_filter.py`, `missing_truth = 0`, `NaN = 0`, 521/521 tests en verde.
- **Cobertura completa (4 dominios, `n = 229` perturbaciones oficiales):** K562 (`n = 60`),
  HepG2 (`n = 35`), RPE1 (`n = 39`), Tahoe A549 (`n = 95`, veredicto prerregistrado §22.4:
  **`FALSA`**, `+9.41 pp`, `q_BH = 8.05e-7`).
- **`jaccard_topk` pareado `bf16` vs `NF4`:** ejecutado con `scripts/precision_jaccard_paired.py --pair-by cell`
  en HepG2, RPE1 y Tahoe (`n = 5` centinelas cada uno); sin degradación detectada (todos `q >= 0.283`, NS).
  *(Nota 2026-12-22: el centinela inicial de Tahoe `n = 5` fue superado por el barrido pareado
  completo `n = 95` en `RISK §27`, con `q = 6.12e-7 / 2.43e-5`.)*
- **Anclaje criptográfico:** manifiesto SHA-256 completo de todos los lotes y tablas de verdad en
  `RISK_ASSESSMENT_AND_MITIGATION.md` §24.4.

### Actualización `v1.4` (2026-12-23, `RISK §25–§35`, PRs #131–#139)

- **Suite de tests actualizada:** el conteo histórico `521/521` queda sustituido por **`669` tests
  recolectados** en `main @ 0cf63ed`.
- **Nuevas auditorías cerradas:** control `M = 6` + DiD `§3.10` en `Tahoe NF4` (`+1.75 pp`, `62/32/0`,
  `p = 1.934e-4`, `RISK §25, §34`); lotes completos `HepG2/RPE1 bf16` y `union80 NF4` (`A–C`, con
  empate honesto `0.00 pp` en `RPE1 union80` frente a `mean-shift`, `RISK §33`); corrección `q_BH` de
  `§28–§29` (`RISK §30`, adenda `§28` `"exclusivamente"` en `§35.4`); suelo del decoder
  **`SUELO_DESCARTADO`** (`RISK §31, §35.1`); eco invariante **`umbral ≥ 90 %`
  `CONSENSO_INDEPENDIENTE`** en K562/Tahoe/union80 e `INDETERMINADO (SIN_DATOS)` en `inter35/inter39` tras PR #141 (`RISK §32.7, §35.2`) frente a `top-1000` (`CONSENSO_PARCIALMENTE_ECO` en Tahoe, `INDETERMINADO_LISTA_CORTA` en CRISPRi);
  denominadores `Top-50` (`RISK §35.3`); flujo auditado `scripts/audit_workflow.py` (PR #138) y
  **Virtual Cell Studio** (PR #139).
- **Manifiesto SHA-256 ampliado:** `RISK_ASSESSMENT_AND_MITIGATION.md` §35.5 (incluye desambiguación
  del ZIP `RPE1 union80` completo `80/80` vs parcial `67/80`).
- **Pendientes explícitos:** ver `docs/preprint/MEDICIONES_PENDIENTES.md` §6 (`HepG2`/`RPE1` `1×6`
  GPU, muestras aleatorias de unión, `tahoe_bf16` en `§31`/`§32` resuelto (`RISK §36.1–§36.2`), `delta_l2` por estrato DepMap y
  deuda `read_bulk_truth()` → `read_truth()` resuelta en PR #142 (`RISK §36.3`); `revision=` en `biolab/cellgemma.py` `§A3`).
