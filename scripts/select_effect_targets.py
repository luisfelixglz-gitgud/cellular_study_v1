"""Elige las dianas del lote de 25 por EFECTO EN LA VERDAD, nunca por prediccion.

Por que hace falta
------------------
El piloto de 20 dio |Pearson Delta| < 0.18 en 19 de 20 dianas para los DOS
competidores, modelo y mean-shift. La causa esta medida: el benchmark del
informe filtra las perturbaciones por Score >= 3.7 de Wilcoxon [paper Tabla
A.3] y nosotros no, asi que estabamos correlacionando ruido contra ruido. La
unica diana con efecto real, PGAM1, reprodujo las cifras publicadas (modelo
0.341 y mean-shift 0.303, contra 0.453 y 0.337), de modo que el arnes funciona
y lo que falta son dianas donde haya algo que recuperar.

El criterio, declarado ANTES de generar
---------------------------------------
1. Solo dianas del conjunto RETENIDO (test de VCC 2025, en cuarentena dentro de
   Nadig&Replogle [paper M.2.3]). Eso es lo que mantiene la casilla en "Unseen
   Gene": elegir genes esenciales cualesquiera daria efecto de sobra, pero el
   modelo los vio en entrenamiento y el numero no mediria generalizacion.
2. Solo dianas presentes en la verdad genome-wide de Replogle 2022, que cubre
   93 de las 96 retenidas.
3. Solo dianas con `energy_test_p_value` por debajo de `--effect-p`. Es el proxy
   del filtro del benchmark que trae el archivo; se declara como proxy porque no
   es la misma cantidad que el Score.
4. De las que quedan, las `--n` de mayor norma L2 del delta verdadero.

Nada de esto mira ninguna prediccion del modelo: el orden es verdad primero,
generacion despues. Lo contrario (elegir donde el modelo acierta) convierte el
Go/No-Go en una tautologia.

Sesgo que SI introduce, y por que es admisible: quedarse con los efectos mas
grandes sube las dos correlaciones, la del modelo y la del mean-shift, porque
las dos se miden sobre las mismas dianas. Lo que se compara es el MARGEN entre
ellas, que no se infla por esto. Y es exactamente lo que hace el benchmark.

Las dianas que ya tienen replicas generadas se ponen delante en caso de empate
de criterio, porque reutilizarlas no cuesta GPU: `generate_holdout_batch.py` se
las salta.

Por que el lote nuevo va en SU directorio y no en el del piloto: el calculo del
Normalized Recovery lee todos los JSON de `--run-dir`, asi que dejarlos juntos
volveria a meter en la mediana las 20 dianas sin efecto. `--stage-into` copia al
directorio nuevo solo los JSON de las dianas elegidas que ya existen, con lo que
no se regeneran y el lote queda limpio.

Uso:
    uv run python scripts/select_effect_targets.py \
        --holdout data/holdout/k562_holdout_targets.json \
        --truth-bulk /content/truth_gwps/K562_gwps_raw_bulk_01.h5ad \
        --n 25 --already-dir /content/drive/MyDrive/cellgemma/holdout_k562 \
        --out data/holdout/effect_25.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

from biolab import cellgemma as cg  # noqa: E402
from biolab.truth_bulk import TruthBulkError, read_bulk_truth  # noqa: E402

EFFECT_P_MAX = 0.05
EXIT_ENV, EXIT_TRUTH, EXIT_VACIO = 2, 5, 6


def read_targets(path: Path) -> list[str]:
    """Las dianas usables del JSON de `build_holdout_set.py`, o un gen por linea."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return [str(g).upper() for g in json.loads(text)["usable"]]
    return [ln.strip().upper() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def already_generated(run_dir: Path | None) -> set[str]:
    """Dianas con un JSON en el directorio del lote anterior."""
    if run_dir is None or not run_dir.is_dir():
        return set()
    return {p.stem.upper() for p in run_dir.glob("*.json")}


def rank_targets(truth, candidatos: list[str], *, effect_p_max: float, ya: set[str]) -> list[dict]:
    """Candidatos con efecto, ordenados por magnitud del delta verdadero.

    Devuelve una fila por candidato presente en la verdad, con `pasa` diciendo
    si cumple el umbral de efecto. Las descartadas se devuelven igual para que
    el informe deje constancia de cuantas y por que.
    """
    import numpy as np

    filas = []
    for símbolo in candidatos:
        if símbolo not in truth.delta:
            continue
        p = truth.effect_p.get(símbolo)
        filas.append(
            {
                "target": símbolo,
                "effect_p": None if p is None else float(p),
                "delta_l2": float(np.linalg.norm(truth.delta[símbolo])),
                "n_rows": int(truth.n_rows[símbolo]),
                "ya_generada": símbolo in ya,
                "pasa": p is not None and p < effect_p_max,
            }
        )
    # Primero las que pasan; dentro, magnitud descendente y las ya generadas
    # delante en caso de empate, que no cuestan GPU.
    filas.sort(key=lambda f: (not f["pasa"], -f["delta_l2"], not f["ya_generada"], f["target"]))
    return filas


def elegir(pasan: list[dict], n: int, *, seed: int | None) -> list[dict]:
    """Las `n` dianas que se generan, por magnitud o al azar.

    Sin `seed` se cogen las `n` de mayor delta. Eso vale cuando el filtro de
    efecto deja pocas candidatas, pero NO cuando deja casi todas: con 768 de
    837 pasando el umbral, ordenar por magnitud ya no selecciona efecto, sino
    genes esenciales (ribosoma, exosoma, Mediator), donde el delta verdadero
    mide en parte muerte celular y donde ya medimos que el modelo va peor
    (Spearman margen contra fuerza = -0,484, p = 0,014; RISK 4y). Ademas el
    informe excluye esenciales en su propio cribado `[paper M.4.1]`, asi que un
    lote de efecto maximo no reproduce su denominador.

    Con `seed` se muestrea al azar de forma reproducible: ese es el conjunto
    comparable con el pool retenido del informe. El orden del sorteo no depende
    del orden de llegada, solo del nombre, para que la misma semilla de el mismo
    conjunto en cualquier maquina.
    """
    if seed is None:
        return pasan[:n]
    por_nombre = sorted(pasan, key=lambda f: f["target"])
    if n >= len(por_nombre):
        return por_nombre
    elegidas = random.Random(seed).sample(por_nombre, n)
    return sorted(elegidas, key=lambda f: (-f["delta_l2"], f["target"]))


def contract_mismatch(existente: dict) -> list[str]:
    """Campos del contrato guardado que no cuadran con el contrato vigente.

    Solo los dos que han cambiado desde que se genero el piloto, y que este
    script puede comprobar sin cargar el modelo. `generate_holdout_batch.py`
    compara el contrato COMPLETO: lo que aqui sale limpio puede saltar alli.
    """
    contrato = existente.get("contract") or {}
    esperado = {
        "max_genes": cg.OFFICIAL_GENE_SLOTS,
        "max_new_tokens": cg.OFFICIAL_MAX_NEW_TOKENS,
    }
    return sorted(k for k, v in esperado.items() if contrato.get(k) != v)


def stage_reusable(elegidas: list[dict], already_dir: Path | None, destino: Path) -> tuple[list[str], list[str]]:
    """Copia al lote nuevo los JSON de las dianas elegidas que ya existen.

    Devuelve (copiadas, rechazadas_por_contrato).

    Por que la guardia: el piloto se genero ANTES del tope de 1.000 ranuras de
    gen [paper Tabla A.3], asi que sus ficheros tienen otro contrato. Copiarlos
    al lote nuevo no los repara: `generate_holdout_batch.py` los saltaria por
    contrato distinto, la diana se quedaria con datos viejos y el analisis
    mezclaria dos contratos. Mezclar asi no rompe una diana por dentro, pero
    mete un confusor en la comparacion entre dianas, que es justo lo que mide el
    margen. Mas vale regenerarlas.

    No sobreescribe lo que ya este en el destino: si una diana se regenero ahi,
    la version del destino es la del contrato vigente.
    """
    import shutil

    if already_dir is None:
        return [], []
    destino.mkdir(parents=True, exist_ok=True)
    copiados, rechazados = [], []
    for fila in elegidas:
        if not fila["ya_generada"]:
            continue
        origen = already_dir / f"{fila['target']}.json"
        final = destino / origen.name
        if not origen.exists() or final.exists():
            continue
        try:
            existente = json.loads(origen.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rechazados.append(f"{fila['target']} (ilegible)")
            continue
        difieren = contract_mismatch(existente if isinstance(existente, dict) else {})
        if difieren:
            rechazados.append(f"{fila['target']} ({', '.join(difieren)})")
            continue
        shutil.copy2(origen, final)
        copiados.append(fila["target"])
    return copiados, rechazados


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", type=Path, required=True, help="JSON de build_holdout_set.py, o lista de genes")
    ap.add_argument("--truth-bulk", type=Path, required=True, help="K562_gwps_raw_bulk_01.h5ad (figshare 20029387)")
    ap.add_argument("--n", type=int, required=True, help="cuantas dianas generar (presupuesto de GPU)")
    ap.add_argument("--effect-p", type=float, default=EFFECT_P_MAX, help="umbral de energy_test_p_value")
    ap.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="muestrea las --n al azar entre las que pasan, con esta semilla, en vez de coger las de "
        "mayor delta. Es lo correcto cuando casi todas pasan el umbral: ordenar por magnitud "
        "selecciona genes esenciales y no reproduce el denominador del informe",
    )
    ap.add_argument("--already-dir", type=Path, default=None, help="lote anterior, para reutilizar sus dianas")
    ap.add_argument("--core-control", action="store_true", help="control solo con las filas core_control")
    ap.add_argument(
        "--stage-into",
        type=Path,
        default=None,
        help="directorio del lote nuevo: copia ahi los JSON de las dianas elegidas que ya existan "
        "en --already-dir, para no regenerarlas y no arrastrar las que no se eligieron",
    )
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "holdout" / "effect_targets.json")
    a = ap.parse_args(argv)

    if not a.holdout.exists():
        print(f"FALLO: no existe {a.holdout}")
        return EXIT_ENV
    if not a.truth_bulk.exists():
        print(f"FALLO: no existe la verdad {a.truth_bulk}")
        return EXIT_ENV

    candidatos = read_targets(a.holdout)
    ya = already_generated(a.already_dir)
    try:
        truth = read_bulk_truth(a.truth_bulk, set(candidatos), core_control_only=a.core_control)
    except TruthBulkError as e:
        print(f"FALLO leyendo la verdad: {e}")
        return EXIT_TRUTH

    filas = rank_targets(truth, candidatos, effect_p_max=a.effect_p, ya=ya)
    pasan = [f for f in filas if f["pasa"]]
    elegidas = elegir(pasan, a.n, seed=a.sample_seed)

    print(f"retenidas en el fichero       {len(candidatos)}")
    print(f"presentes en la verdad        {len(filas)}")
    print(f"con efecto (p < {a.effect_p})        {len(pasan)}")
    print(
        f"elegidas                      {len(elegidas)}  (de ellas ya generadas: "
        f"{sum(1 for f in elegidas if f['ya_generada'])})"
    )
    if a.sample_seed is not None and pasan:
        import statistics as st

        todas = [f["delta_l2"] for f in pasan]
        muestra = [f["delta_l2"] for f in elegidas]
        print(
            f"muestreo al azar semilla {a.sample_seed}: mediana de delta_l2 {st.median(muestra):.3f} "
            f"en la muestra contra {st.median(todas):.3f} en las {len(pasan)} que pasan"
        )
    print(f"\n{'diana':<12}{'effect_p':>12}{'delta_l2':>10}{'filas':>7}  ya")
    for f in elegidas:
        p = "None" if f["effect_p"] is None else f"{f['effect_p']:.3g}"
        print(f"{f['target']:<12}{p:>12}{f['delta_l2']:>10.3f}{f['n_rows']:>7}  {'si' if f['ya_generada'] else ''}")

    if not elegidas:
        print(
            f"\nFALLO: ninguna diana retenida pasa el umbral de efecto. Subir --effect-p "
            f"solo porque no salen dianas seria elegir el criterio por el resultado: antes de eso, "
            f"revisar si la verdad trae la columna de efecto ({len(truth.effect_p)} dianas la traen)."
        )
        return EXIT_VACIO
    if len(elegidas) < a.n:
        print(f"\nAVISO: pedidas {a.n} dianas y solo {len(elegidas)} pasan el umbral. El poder baja con n.")

    if a.stage_into is not None:
        copiados, rechazados = stage_reusable(elegidas, a.already_dir, a.stage_into)
        print(f"\ncopiados al lote nuevo        {len(copiados)}: {', '.join(copiados) or '(ninguno)'}")
        if rechazados:
            print(
                f"NO copiados por contrato      {len(rechazados)}: {', '.join(rechazados)}\n"
                "  Esos ficheros son de otro contrato. Copiarlos mezclaria dos contratos en el "
                "mismo analisis, asi que se regeneran."
            )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(
            {
                "criterio": (
                    "dianas retenidas (test VCC 2025 en cuarentena) presentes en la verdad genome-wide "
                    f"de Replogle 2022, con energy_test_p_value < {a.effect_p} (proxy declarado del filtro "
                    "Score >= 3.7 del benchmark [paper Tabla A.3]), las de mayor norma L2 del delta verdadero. "
                    "Ninguna prediccion del modelo entra en la seleccion."
                ),
                "effect_p_max": a.effect_p,
                "n_pedidas": a.n,
                "verdad": str(a.truth_bulk),
                "core_control_only": bool(a.core_control),
                "usable": [f["target"] for f in elegidas],
                "detalle": filas,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nEscrito {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
