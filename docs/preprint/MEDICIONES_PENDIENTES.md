# Mediciones que faltan para el preprint: comandos exactos

Las tres primeras son **CPU, minutos, cero GPU**, y no las puedo correr yo: los lotes viven en
`D:\AI\stuffforai\runs\` y en su Drive, y este hilo no alcanza su máquina. Los scripts ya están en
el repo. Corra las tres en la 5070 **mientras Tahoe sigue** (no compiten por la GPU) o en Colab CPU.

Regla que respetan los tres: **una precisión por corrida y por informe**. El único sitio donde bf16
y NF4 aparecen en la misma tabla es el informe de calibración del punto 1, que es un informe de
calibración y no de resultados (RISK §5.1).

---

## 1. `jaccard_topk` pareado bf16 vs NF4 — la que más rinde

Es la medición que convierte el manuscrito en una **réplica directa** de Lee (2026): él reporta
Jaccard 0,52 en K562 al cambiar de precisión mientras la correlación de rango se mantiene > 0,94.
Nuestra auditoría de precisión está escrita hoy en `sign_agreement` y `lfc_spearman`, que son justo
las métricas que su paper acusa de ocultar el problema.

Empareja cada réplica bf16 con la NF4 de **su misma semilla y su misma célula**, y contrasta las
parejas entre precisiones contra las parejas dentro de cada precisión, que es el fondo de ruido del
muestreo a T=0,7.

```powershell
uv run python scripts/precision_jaccard_paired.py `
  --bf16-dir <ruta al lote bf16 de K562 cellidx> `
  --nf4-dir  D:\AI\stuffforai\runs\holdout_k562_cellidx_nf4 `
  --dataset k562 `
  --out D:\AI\stuffforai\runs\informes_nf4\precision_jaccard_k562.json
```

Para HepG2 y RPE1, igual, añadiendo `--dataset hepg2|rpe1` y
`--controls-json shared_data\hepg2_controls_sample.json` (o `rpe1_...`).

Las dos salidas son publicables: si `inter` baja respecto a `intra`, hemos reproducido a Lee de
forma independiente; si no baja, tenemos una discrepancia con un preprint publicado. Lo que no se
puede es seguir sin medirlo.

## 2. Línea base del `mean-shift` en los genes de consenso de HepG2 y RPE1

Sin esto, **el 99,35 % de RPE1 y el 81,25 % de HepG2 no son atribuibles al modelo**: en K562 la
misma comparación dio 69,47 % del modelo contra 67,78 % del prior, una brecha de 1,69 pp. El script
ya emite `consensus_3cells_ms_acc`; lo que faltaba era poder apuntarlo a otro dataset.

```powershell
uv run python scripts/multicell_consensus_filter.py `
  --run-dir D:\AI\stuffforai\runs\holdout_hepg2_cellidx_nf4 `
  --truth-bulk <ruta a nadig24_hepg2_preprocessed.h5ad> `
  --dataset hepg2 --controls-json shared_data\hepg2_controls_sample.json `
  --out D:\AI\stuffforai\runs\informes_nf4\multicell_consensus_filter_nf4_hepg2.json
```

Y lo mismo con `--dataset rpe1`, `--controls-json shared_data\rpe1_controls_sample.json` y
`replogle22_rpe1_preprocessed.h5ad`.

> **Antes de correrlo, conteste a §A16 del AUDIT:** hasta este PR el script tenía `k562` cableado en
> `load_decoder` y `load_control_cell`, sin bandera para cambiarlo, así que apuntado a un lote de
> HepG2 o RPE1 cargaba el decoder y las células de **k562**.
> Tal como estaba en `main` **no puede** haber producido los números de consenso de esas dos líneas.
> Si salieron de una copia local, tráigala al repo; si salieron con el decoder de k562 sobre lotes
> de HepG2/RPE1, hay que rehacerlos.

## 3. Línea base y `delta_l2` por estrato de esencialidad DepMap

Dos cosas a la vez: la exactitud del `mean-shift` en cada estrato (sin ella, el 99,1 % y el 60,3 %
no se atribuyen al modelo) y la mediana de `delta_l2` por estrato, que decide si la estratificación
por esencialidad es un control independiente o la estratificación por fuerza de RISK §21 medida dos
veces. Los genes esenciales dan respuestas más fuertes, y §21 ya midió 62 % → 92 % con `delta_l2`.

```powershell
uv run python scripts/depmap_strata_baseline.py `
  --consensus-json D:\AI\stuffforai\runs\informes_nf4\multicell_consensus_filter_nf4_hepg2.json `
  --depmap <ruta a CRISPRGeneEffect.csv> --model-id ACH-000739 `
  --effect-targets <JSON de dianas con delta_l2 de HepG2> `
  --out D:\AI\stuffforai\runs\informes_nf4\depmap_strata_baseline_nf4_hepg2.json
```

RPE1: `--model-id ACH-002464`. Si no tiene el JSON con `delta_l2`, omita `--effect-targets`: el
script da la línea base igual y deja el diagnóstico de confusión en blanco en lugar de inventarlo.

## 4. Lo que sigue necesitando escritura, no cómputo

- **RISK §22 (HepG2) y §23 (RPE1)** con el prerregistro declarado (heredado de §7–§8 o no
  prerregistrado) y los números medidos, más el DepMap n=60 del PR 78, que sigue sin escribirse.
  Sin eso, todo el bloque multi-tejido del manuscrito va marcado `[UNVERIFIED IN REPO]`.
- **Mediana de flips por diana** junto a cada porcentaje saturado (el 100 % de los Top-50 de HepG2
  y RPE1). En K562 era 6 en `top50_named`: con 6 flips, un 100 % es «6 de 6».

## 4b. La medición que cierra §3.10, y es la más barata de todas (CPU, sin generar nada)

**Diferencia de diferencias por fármaco:** `(3×2 − mean-shift) − (1×6 − mean-shift)`, pareada por
fármaco sobre los `n = 94` ya evaluados, Wilcoxon + IC bootstrap como el resto.

Por qué hace falta. El cierre de §3.10 se apoyaba en que `3×2` bate al prior (`p = 0.0021`) y `1×6`
no (`p = 0.2152`). Eso es una **diferencia de significación, no una diferencia significativa**: dos
pruebas a distintos lados de `0.05` no establecen que los brazos difieran entre sí. El cara a cara
es el `+1.26 pp`, y ese tiene el IC del `57/94` pegado al azar (`[0.5002, 0.7056]`) y las marginales
yendo al revés (`74.79 %` vs `74.92 %`).

Por qué esta cantidad y no el cara a cara a secas. **No** se reduce al cara a cara, aunque lo
parezca: el `mean-shift` se evalúa sobre el conjunto de genes de **cada brazo**, que son distintos
(mediana `239.5` vs `292.5`), así que restar los dos márgenes contra el prior **neutraliza la
diferencia de dificultad entre los dos conjuntos**. Es decir, es el único estimador de esta sección
que separa diversidad celular de selectividad de cobertura, que es el confound abierto desde el
2026-12-19.

Qué hace falta: los valores por fármaco que ya escribe `scripts/eval_m6_vs_diversity.py` para los
dos brazos (`holdout_tahoe_a549_cellidx_nf4` y `holdout_tahoe_a549_cell0_m6_nf4`). Están en su disco
y en Drive, no en el repositorio, así que esta medición no se puede hacer desde un clon limpio.
Coste: minutos de CPU. Si sale del mismo signo, §3.10 queda cerrada y la palabra
`DIVERSIDAD_CELULAR_CONFIRMADA` pasa a estar respaldada por el estadístico que le corresponde.

## 5. Lo único que necesita GPU, y puede esperar a después de Tahoe

**Control de 6 réplicas en UNA célula para HepG2** (~2 h). Su ensamble de 3 células invierte el
signo del criterio primario (cada célula sola pierde, el ensamble gana 24/35), pero las células
promedian 2 réplicas y el ensamble promedia 6: diversidad celular y M están confundidos. El control
correcto es 6 réplicas de una célula, que es justo lo que es `holdout_k562_oficial` y lo que no
existe para HepG2.
