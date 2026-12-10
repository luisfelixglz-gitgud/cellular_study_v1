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

## Motor

- [ ] **ALTA** Eje endocrino en segundos: hoy retardo y decaimiento estan en
      turnos de juego. Necesita semividas con fuente por hormona.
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
