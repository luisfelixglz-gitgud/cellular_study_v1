# TODO

Prioridades: **CRITICA** bloquea abrir el juego a terceros · **ALTA** siguiente
fase · **MEDIA** mejora sin bloqueo. Detalle de diseno en `DESIGN.md`.

## En curso: consolidar el motor cientifico, la persistencia y el analisis

Plan revisable: https://claude.ai/artifact/WVgrYQzh1Ytj3XVEPEp62L

- [x] **ALTA · PR A** Ajustes del motor: suelo de atenuacion tras
      `receptor_sensitivity`, ganancias hormonales desde `occupancy` acotada y
      poda de dosis, fototoxicidad del combo por union `1 - prod(1 - p_i)`,
      valores finitos en `step()`, validacion de `turn`, dosis y cadenas.
      `DATASET_VERSION` 2.1.0.
- [ ] **ALTA · PR A'** Contexto del turno: `turn_duration_s`, `cell_density`,
      `idle_turns`. Propuesta pendiente de aprobar antes de escribir codigo.
- [ ] **MEDIA · PR B** `ruff format` + reglas I/UP/B (134 avisos). B905 a mano,
      UP042 ignorado (protege `combo_key()`). Mergear sin otras ramas abiertas.
- [ ] **ALTA · PR C** Estado de sesion en SQLite (WAL, `busy_timeout` 5 s,
      TTL 24 h validado al arrancar) detras de `StateBackend`; 409 al reenviar
      un turno ya superado; `mode="playtest"` / `X-Client-Mode: playtest`
      persiste en SQLite y marca `is_clean=False`,
      `reject_reason="external_playtest"`. Regresiones s4 y s5.
- [ ] **MEDIA** `atp_deficit`, `toxic_overflow` y `cost_demanded` como columnas
      del Parquet (exige otra subida de `DATASET_VERSION`).

## Fase siguiente: playtest con usuarios externos (NO implementar todavia)

Ver `DESIGN.md`, seccion "Fase siguiente — playtest externo".

- [ ] **CRITICA · PR D** Origen decidido por el servidor (`client_origin`):
      token de cliente + identidad de Tailscale, denegar por defecto. El cliente
      solo puede bajar a `playtest`, nunca subir a `science`.
- [ ] **CRITICA · PR D** Regla cero en `is_clean()`:
      `client_origin != "science"` → `is_clean=False`,
      `reject_reason="external_playtest"`, antes de la regla del muestreo.
- [ ] **CRITICA · PR D** Filas de playtest a `BIOLAB_PLAYTEST_DATASET_DIR`; el
      Parquet cientifico nunca se abre desde esa ruta.
- [ ] **CRITICA · PR D** Tests: un cliente que omite modo y cabecera acaba como
      playtest; un cliente que pide `science` sin token de ciencia acaba como
      playtest; ninguna fila de playtest aparece en `BIOLAB_DATASET_DIR`.
- [ ] **CRITICA** FastAPI y Streamlit escuchando solo en 127.0.0.1; exposicion
      unicamente con `tailscale serve` (nunca Funnel); ACL de la tailnet.
- [ ] **ALTA** Sesion ligada a su `principal`: 403 si otro la usa.
- [ ] **ALTA** Semaforo de GPU + 429 con `Retry-After`; cuota por probador.
- [ ] **ALTA** UI ligera en Streamlit (o cliente empaquetado) que envia el
      token `playtest` en todas las llamadas y reenvia la identidad de Tailscale.
- [ ] **MEDIA** `/docs` y `/openapi.json` ocultos para `playtest`.
- [ ] **MEDIA** Registro de auditoria y copia de seguridad del Parquet cientifico.

## Decisiones pendientes del propietario

Ver la seccion "Decisiones abiertas" del plan. Ademas:

- [ ] Clasificacion por token en una sola instancia, o dos instancias separadas
      (ciencia / playtest) si la RTX 5070 aguanta dos copias del modelo.
- [ ] Guardar siempre las filas de playtest (recomendado) o solo con
      `filter_clean=False`.
