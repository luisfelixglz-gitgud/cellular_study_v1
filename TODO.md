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
