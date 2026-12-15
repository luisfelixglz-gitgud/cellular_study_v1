"""Generacion por lote de replicas CellGemma sobre el conjunto retenido de K562.

Esto NO es calibracion: `scripts/calibrate_precision.py` compara NF4 con bf16 y
escribe un solo informe al final. Aqui el objetivo es el paso 2 del plan del
propietario: juntar, para cada diana retenida, al menos MIN_SAMPLES_CLEAN
replicas con PREFIJO APROVECHABLE (criterio unico de `biolab/degeneration.py`),
con el contrato oficial y la parada por densidad activa.

Tres propiedades que el script de calibracion no tiene y aqui hacen falta:

- **Reanudable por diana.** Un fichero JSON por diana en `--out-dir`. Al
  reconectar, una diana que ya tiene sus replicas aprovechables se salta sin
  cargar nada. Pensado para Colab, donde la sesion se corta sola.
- **Fragmentable.** `--shard i/N` reparte las dianas entre maquinas de forma
  determinista y disjunta (round-robin, para que cada fragmento recorra el
  orden del conjunto en vez de quedarse con un bloque).
- **Replicas de mas hasta llegar a M aprovechables.** Medido el 2026-12-12: a
  T=0.7 la mitad de las replicas degeneran. Pedir exactamente M deja la diana
  por debajo de la puerta, asi que se generan semillas nuevas hasta M
  aprovechables o hasta `--max-attempts`.

La precision se registra en CADA fila (`precision`). La calibracion del
2026-12-12 dejo NF4 y bf16 indistinguibles frente al ruido intra, pero eso NO es
una prueba de equivalencia (RISK seccion 4m): no se mezclan precisiones dentro de
una misma diana, y al agregar hay que estratificar por `precision`.

Uso:
    uv run python scripts/generate_holdout_batch.py --dry-run
    uv run python scripts/generate_holdout_batch.py --precision nf4 --shard 0/2
    uv run python scripts/generate_holdout_batch.py --precision bf16 --shard 1/2 \
        --out-dir /content/drive/MyDrive/cellgemma/holdout_k562
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts import calibrate_precision as cal  # noqa: E402

EXIT_ENV, EXIT_LOAD, EXIT_GEN = 2, 4, 5


# ------------------------------------------------------------------ entradas
def read_targets(path: Path) -> list[str]:
    """Dianas del fichero de `scripts/build_holdout_set.py` (campo `usable`) o de
    un .txt con un simbolo por linea. Se respeta el ORDEN del fichero: es el que
    fija el criterio de seleccion declarado antes de mirar resultados."""
    # utf-8-sig: `Out-File -Encoding utf8` de PowerShell 5.1 escribe BOM y
    # `json.loads` lo rechaza con "Unexpected UTF-8 BOM".
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("usable", "targets"):
                if key in data:
                    return [str(g).strip().upper() for g in data[key] if str(g).strip()]
            raise ValueError(f"{path}: el JSON no trae 'usable' ni 'targets'")
        if isinstance(data, list):
            return [str(g).strip().upper() for g in data if str(g).strip()]
        raise ValueError(f"{path}: JSON de tipo inesperado {type(data).__name__}")
    return [ln.strip().upper() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def shard(targets: Sequence[str], index: int, total: int) -> list[str]:
    """Fragmento `index` de `total`, round-robin. Disjunto y exhaustivo: la union
    de los fragmentos es el conjunto entero, sin repetir ninguna diana."""
    if total < 1:
        raise ValueError("el numero de fragmentos debe ser >= 1")
    if not 0 <= index < total:
        raise ValueError(f"fragmento {index} fuera de rango para {total}")
    return [t for i, t in enumerate(targets) if i % total == index]


def parse_shard(spec: str) -> tuple[int, int]:
    """'0/2' -> (0, 2). Sin fragmentar es '0/1'."""
    try:
        a, b = spec.split("/")
        return int(a), int(b)
    except ValueError as exc:
        raise ValueError(f"--shard espera 'i/N', no {spec!r}") from exc


def target_path(out_dir: Path, target: str) -> Path:
    return out_dir / f"{target}.json"


# ------------------------------------------------------------------ reanudado
@dataclass(frozen=True)
class Resume:
    """Que hacer con una diana vista el estado en disco.

    `skip_reason` no es None cuando la diana se deja como esta: o ya cumple, o el
    fichero existente es de otra precision o de otro contrato y mezclarlos
    falsearia el agregado.
    """

    done: bool
    seeds: tuple[int, ...] = ()
    n_usable: int = 0
    skip_reason: str | None = None
    kept_rows: tuple[dict, ...] = field(default_factory=tuple)


def n_usable_rows(rows: Sequence[dict]) -> int:
    """Filas con prefijo aprovechable. Una fila sin `stats` NO cuenta: no se sabe
    si sirve, y suponer que si seria admitir a ciegas (igual que `count_usable`)."""
    return sum(1 for r in rows if (r.get("stats") or {}).get("usable"))


def parse_cell_idx(texto: str) -> tuple[int, ...]:
    """Las celulas control de `--cell-idx`, en orden y sin repetir.

    Una sola celula deja el contrato identico al de los lotes anteriores, que es
    lo que permite que `scripts/contract_diff.py` los siga dando por
    comparables. Varias se escriben separadas por comas.
    """
    partes = [p.strip() for p in str(texto).split(",") if p.strip()]
    if not partes:
        raise ValueError("--cell-idx no puede quedar vacio")
    try:
        celdas = tuple(int(p) for p in partes)
    except ValueError as exc:
        raise ValueError(f"--cell-idx solo admite enteros separados por comas, no {texto!r}") from exc
    if any(c < 0 for c in celdas):
        raise ValueError("--cell-idx no admite indices negativos")
    if len(set(celdas)) != len(celdas):
        raise ValueError(f"--cell-idx trae indices repetidos: {texto!r}")
    return celdas


def replicas_minimas(pedidas: int | None, n_celdas: int, minimo: int) -> int:
    """Replicas aprovechables exigidas por diana.

    Si el usuario no pide un numero, el defecto `MIN_SAMPLES_CLEAN` se SUBE al
    siguiente multiplo del numero de celulas, para que cada una reciba las mismas.
    Si lo pide explicitamente y no es multiplo, no se toca: cambiarlo en silencio
    seria generar un contrato distinto del que escribio."""
    if pedidas is not None:
        return int(pedidas)
    return -(-minimo // n_celdas) * n_celdas


def cuota_por_celula(min_usable: int, n_celdas: int) -> int:
    """Replicas aprovechables que necesita CADA celula.

    Sin esto, una cuenta global de replicas se llena con las celulas que van
    primero y las ultimas se quedan a cero: con 6 replicas y 3 celulas, el lote
    del 2026-12-14 salio 4 + 2 + 0 (RISK 11.4)."""
    return -(-int(min_usable) // int(n_celdas))


def usables_por_celula(rows: Sequence[dict], celdas: Sequence[int]) -> dict[int, int]:
    """Replicas aprovechables que ya tiene cada celula.

    Una fila sin `cell_idx` es de un lote anterior al PR 80, donde habia una sola
    celula: cuenta para la primera de `celdas`."""
    cuenta = {int(c): 0 for c in celdas}
    for r in rows:
        if not (r.get("stats") or {}).get("usable"):
            continue
        c = r.get("cell_idx")
        c = int(celdas[0]) if c is None else int(c)
        if c in cuenta:
            cuenta[c] += 1
    return cuenta


def celula_de(seed: int, celdas: Sequence[int]) -> int:
    """Celula que le toca a una semilla. Determinista y sin estado: una semilla
    reanudada cae siempre en la misma celula que si se hubiera generado del
    tiron, asi que una desconexion no cambia el reparto."""
    return celdas[seed % len(celdas)]


def grupos_por_celula(seeds: Sequence[int], celdas: Sequence[int], batch: int) -> list[tuple[int, list[int]]]:
    """Semillas agrupadas PRIMERO por celula y luego en lotes de `batch`.

    El orden importa por coste, no por correccion: las replicas de un mismo
    grupo comparten el prompt, y el prompt depende de la celula. Agrupar al
    reves obligaria a batch 1 y mediria lo mismo al doble de tiempo (en la L4,
    9,4 tok/s contra 18,3 de grupo).
    """
    salida: list[tuple[int, list[int]]] = []
    for c in celdas:
        suyas = [s for s in seeds if celula_de(s, celdas) == c]
        salida.extend((c, g) for g in cal.batches(suyas, batch))
    return salida


def plan_target(
    existing: dict | None,
    *,
    precision: str,
    min_usable: int,
    max_attempts: int,
    contract: dict,
    celdas: Sequence[int] = (0,),
) -> Resume:
    """Semillas que quedan por generar para una diana, a partir de lo que hay.

    Reglas:
    - Sin fichero: semillas 0..max_attempts-1, generadas de una en una.
    - Con fichero de otra precision o de otro contrato (modelo, dataset,
      temperatura, tope de tokens): se salta y se avisa. Mezclar dentro de una
      diana rompe el emparejamiento y la equivalencia NF4/bf16 no esta probada.
    - Con fichero de la misma configuracion: se cuentan las aprovechables y se
      continua en la semilla siguiente a la mayor vista, nunca reutilizando una.
    """
    if max_attempts < min_usable:
        raise ValueError("--max-attempts no puede ser menor que las replicas pedidas")
    if existing is None:
        return Resume(done=False, seeds=tuple(range(max_attempts)))
    if existing.get("precision") != precision:
        return Resume(
            done=False,
            skip_reason=f"el fichero existente es de precision {existing.get('precision')!r}, no {precision!r}",
            n_usable=n_usable_rows(existing.get("replicates") or []),
        )
    differing = [k for k, v in contract.items() if existing.get("contract", {}).get(k) != v]
    if differing:
        return Resume(
            done=False,
            skip_reason=f"el fichero existente se genero con otro contrato ({', '.join(sorted(differing))})",
            n_usable=n_usable_rows(existing.get("replicates") or []),
        )
    rows = list(existing.get("replicates") or [])
    n_ok = n_usable_rows(rows)
    cuota = cuota_por_celula(min_usable, len(celdas))
    if all(v >= cuota for v in usables_por_celula(rows, celdas).values()):
        return Resume(done=True, n_usable=n_ok, kept_rows=tuple(rows))
    used = {int(r["seed"]) for r in rows if r.get("seed") is not None}
    start = max(used) + 1 if used else 0
    remaining = max_attempts - len(rows)
    if remaining <= 0:
        return Resume(
            done=False,
            n_usable=n_ok,
            kept_rows=tuple(rows),
            skip_reason=f"agotadas {len(rows)} tentativas con solo {n_ok} aprovechables",
        )
    return Resume(done=False, seeds=tuple(range(start, start + remaining)), n_usable=n_ok, kept_rows=tuple(rows))


def write_atomic(path: Path, payload: dict) -> None:
    """Escritura atomica: primero un temporal al lado, luego replace. En Drive
    montado, un corte a mitad de escritura dejaria un JSON ilegible y la diana
    tendria que repetirse entera."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def read_existing(path: Path) -> dict | None:
    """El fichero de la diana, o None si no existe o esta ilegible. Un JSON roto
    se trata como ausente: se regenera, que es mas barato que arrastrar basura."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def payload(
    target: str,
    precision: str,
    contract: dict,
    rows: Sequence[dict],
    n_usable: int,
    min_usable: int,
    error: str | None = None,
) -> dict:
    """Contenido del fichero de una diana. `complete` es lo unico que mira el
    reanudado rapido; `n_usable` se recalcula igual desde `replicates`."""
    out = {
        "target": target,
        "precision": precision,
        "contract": contract,
        "replicates": list(rows),
        "n_usable": n_usable,
        "min_usable": min_usable,
        "complete": n_usable >= min_usable,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if error is not None:
        out["error"] = error
    return out


# ---------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--targets",
        type=Path,
        default=REPO_ROOT / "data" / "holdout" / "k562_holdout_targets.json",
        help="salida de scripts/build_holdout_set.py, o un .txt con un gen por linea",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "holdout_runs" / "k562",
        help="un JSON por diana. En Colab, una ruta de Drive montado",
    )
    ap.add_argument(
        "--dataset",
        default="k562",
        help="dataset del decoder/control (p.ej. k562, hepg2, rpe1; def. k562)",
    )
    ap.add_argument(
        "--controls-json",
        type=Path,
        default=None,
        help="JSON local de celulas control (mismo esquema que controls_sample.json; opcional)",
    )
    ap.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")
    ap.add_argument("--replicates", type=int, default=None, help="M aprovechables por diana (def. MIN_SAMPLES_CLEAN)")
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=12,
        help="tope de replicas generadas por diana. Medido: a T=0.7 la mitad degenera, "
        "asi que pedir M exactas deja la diana corta",
    )
    ap.add_argument("--shard", default="0/1", help="'i/N': fragmento disjunto de dianas para esta maquina")
    ap.add_argument("--limit", type=int, default=None, help="procesar solo las primeras dianas del fragmento")
    ap.add_argument(
        "--cell-idx",
        default="0",
        help="celulas control de controls_sample.json, separadas por comas. Una sola (p.ej. 0) deja el contrato IDENTICO al de los lotes anteriores. Varias reparten las semillas entre ellas, "
        "de forma que las replicas de una misma celula midan ruido de muestreo y las de celulas distintas midan ademas variacion de estado celular (RISK 8.5)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=None, help="red de seguridad; por defecto 8192")
    ap.add_argument(
        "--max-genes",
        type=int,
        default=None,
        help="tope de genes nombrados. Por defecto el del informe (1000 ranuras de gen, Tabla A.3): "
        "es el limite dentro del cual existen las medidas publicadas, y la degeneracion medida empieza "
        "justo ahi. 0 lo desactiva",
    )
    ap.add_argument("--offload", default="embed_tokens_per_layer", help="modulos a CPU en bf16")
    ap.add_argument(
        "--no-stop-on-density",
        dest="stop_on_density",
        action="store_false",
        help="no cortar la cola degenerada mientras genera (por defecto SI se corta)",
    )
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="replicas por pasada (num_return_sequences). En una GPU con VRAM de sobra (A100 en bf16) "
        "varias secuencias cuestan casi lo mismo que una, porque la decodificacion la limita el ancho de "
        "banda de los pesos. El fichero de la diana se escribe al cerrar cada grupo, asi que un grupo "
        "grande es tambien lo que se pierde en una desconexion",
    )
    ap.add_argument(
        "--probe",
        action="store_true",
        help="MEDIDA CORTA: una sola replica de la primera diana del fragmento, con tok/s y pico de VRAM. "
        "No escribe en --out-dir. Sirve para elegir --batch antes de lanzar el lote",
    )
    ap.add_argument("--dry-run", action="store_true", help="plan y coste, sin cargar el modelo")
    args = ap.parse_args(argv)

    from biolab import cellgemma as cg
    from biolab.config import load_settings
    from biolab.dataset import MIN_SAMPLES_CLEAN

    if args.batch < 1:
        ap.error("--batch debe ser >= 1")
    try:
        celdas = parse_cell_idx(args.cell_idx)
    except ValueError as exc:
        ap.error(str(exc))
    min_usable = replicas_minimas(args.replicates, len(celdas), MIN_SAMPLES_CLEAN)
    if min_usable < MIN_SAMPLES_CLEAN:
        ap.error(f"--replicates debe ser >= MIN_SAMPLES_CLEAN={MIN_SAMPLES_CLEAN}")
    if args.max_attempts < min_usable:
        ap.error("--max-attempts no puede ser menor que --replicates")
    if len(celdas) > 1 and min_usable % len(celdas):
        ap.error(
            f"--replicates ({min_usable}) no es multiplo de las {len(celdas)} celulas: "
            "el reparto quedaria desequilibrado y los dos terminos de varianza no se separan"
        )
    if args.replicates is None and min_usable != MIN_SAMPLES_CLEAN:
        print(f"replicas subidas de {MIN_SAMPLES_CLEAN} a {min_usable} para repartir entre {len(celdas)} celulas")
    try:
        idx, total = parse_shard(args.shard)
    except ValueError as exc:
        ap.error(str(exc))
    if not args.targets.exists():
        print(f"FALLO: no existe {args.targets}. Generalo con scripts/build_holdout_set.py")
        return EXIT_ENV
    all_targets = read_targets(args.targets)
    try:
        mine = shard(all_targets, idx, total)
    except ValueError as exc:
        ap.error(str(exc))
    if args.limit is not None:
        mine = mine[: args.limit]

    st = load_settings()
    max_new = args.max_new_tokens or cg.OFFICIAL_MAX_NEW_TOKENS
    max_genes = cg.OFFICIAL_GENE_SLOTS if args.max_genes is None else args.max_genes
    contract = {
        "model_id": st.model_id,
        "dataset": args.dataset,
        "temperature": st.temperature,
        "max_new_tokens": max_new,
        "max_genes": max_genes,
        "cell_idx": celdas[0] if len(celdas) == 1 else list(celdas),
        "stop_on_density": args.stop_on_density,
        # Politica de la linea `Source:`. Los lotes anteriores al 2026-12-14 no
        # llevan esta clave porque reconstruian la frase con una regla de
        # desempate que no es la del contrato (RISK 12), asi que no se reanudan
        # ni se comparan con estos: son otro prompt.
        "source_sentence": "oficial_si_existe",
    }
    plan = {
        "targets_total": len(all_targets),
        "shard": f"{idx}/{total}",
        "targets_in_shard": len(mine),
        "precision": args.precision,
        "replicates_usable": min_usable,
        "max_attempts": args.max_attempts,
        "batch": args.batch,
        "cuota_por_celula": cuota_por_celula(min_usable, len(celdas)),
        "out_dir": str(args.out_dir),
        **contract,
    }
    for k, v in plan.items():
        print(f"  {k:<22} {v}")

    pending: list[tuple[str, Resume]] = []
    for target in mine:
        res = plan_target(
            read_existing(target_path(args.out_dir, target)),
            precision=args.precision,
            min_usable=min_usable,
            max_attempts=args.max_attempts,
            contract=contract,
            celdas=celdas,
        )
        pending.append((target, res))
    done = [t for t, r in pending if r.done]
    skipped = [(t, r.skip_reason) for t, r in pending if r.skip_reason]
    todo = [(t, r) for t, r in pending if not r.done and r.skip_reason is None]
    print(f"\n  ya completas            {len(done)}")
    print(f"  saltadas con aviso      {len(skipped)}")
    print(f"  por generar             {len(todo)}")
    for t, why in skipped:
        print(f"    AVISO {t}: {why}")
    if args.dry_run:
        print(f"\nPlan: {len(todo)} dianas por generar en el fragmento {idx}/{total}")
        return 0
    if not todo:
        print("\nNada que generar en este fragmento.")
        return 0

    try:
        kg = cg.load_hub_json("kg_sentences.json", st.model_id)
        controls = (
            json.loads(args.controls_json.read_text(encoding="utf-8"))
            if args.controls_json is not None
            else cg.load_hub_json("controls_sample.json", st.model_id)
        )
        _decoder, mean_deltas = cg.load_decoder(args.dataset, st.model_id)
        controles = {c: cg.load_control_cell(args.dataset, c, controls, mean_deltas) for c in celdas}
    except Exception as exc:
        print("".join(traceback.format_exception(exc)).rstrip())
        print(f"\nFALLO cargando los ficheros del contrato: {type(exc).__name__}: {exc}")
        return EXIT_LOAD
    # Un alias aplicado NUNCA es silencioso: se imprime cual y a que simbolo,
    # porque sustituir el nombre de una diana sin decirlo es cambiar el
    # experimento sin que se note (RISK 8.6).
    alias_usados = {t: a for t, _ in todo if (a := cg.resolve_symbol(t, kg)[1])}
    if alias_usados:
        print("\nalias HGNC aplicados para encontrar la frase del contrato:")
        for viejo, nuevo in sorted(alias_usados.items()):
            print(f"  {viejo} -> {nuevo}")
    missing = [t for t, _ in todo if cg.resolve_symbol(t, kg)[0] not in kg]
    if missing:
        print(f"\nFALLO: {missing} no estan en kg_sentences.json (el contrato exige su frase)")
        return EXIT_ENV

    try:
        smp = cal.load_for_precision(args.precision, args.offload)
    except Exception as exc:
        print("".join(traceback.format_exception(exc)).rstrip())
        print(f"\nFALLO cargando en {args.precision}: {type(exc).__name__}: {exc}")
        return EXIT_LOAD
    print(f"\n[{args.precision}] modelo cargado")
    if args.probe:
        target = todo[0][0]
        prompt = cg.build_prompt(cg.knockdown_text(target, kg), controles[celdas[0]])
        got = cal.generate(
            smp,
            prompt,
            list(range(args.batch)),
            max_new,
            args.batch,
            stop_on_density=args.stop_on_density,
            max_genes=max_genes or None,
        )
        gene_to_idx = {g: i for i, g in enumerate(controles[celdas[0]].genes)}
        for row in got:
            s_ = cal.parse_stats(row["text"], gene_to_idx)
            print(
                f"  SONDA {target:<10} semilla {row['seed']:<3} {row['seconds']:6.1f}s  "
                f"{row['n_new_tokens']:5d} tokens  {row['tokens_per_s']} tok/s  "
                f"grupo {row['tokens_per_s_group']} tok/s  pico {row['peak_gib_allocated']} GiB  "
                f"libre {row['free_gib_after']} GiB  prefijo {s_['n_genes_prefix']} genes  "
                f"{'aprovechable' if s_['usable'] else 'DESCARTADA'}"
            )
        print("\nSonda terminada: no se ha escrito nada en --out-dir.")
        return 0
    # `genes` es del dataset, no de la celula: todas las celulas de
    # controls_sample.json comparten la lista, asi que un solo indice vale.
    genes = controles[celdas[0]].genes
    for c, ctl in controles.items():
        if ctl.genes != genes:
            raise AssertionError(f"la celula {c} trae otra lista de genes")
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    cuota = cuota_por_celula(min_usable, len(celdas))
    for target, res in todo:
        rows = [dict(r) for r in res.kept_rows]
        n_ok = res.n_usable
        por_celda = usables_por_celula(rows, celdas)
        prompts = {c: cg.build_prompt(cg.knockdown_text(target, kg), ctl) for c, ctl in controles.items()}
        path = target_path(args.out_dir, target)
        for celda, group in grupos_por_celula(res.seeds, celdas, args.batch):
            prompt = prompts[celda]
            # La cuenta es POR CELULA: una global se llena con las primeras y
            # deja las ultimas a cero (RISK 11.4).
            if all(v >= cuota for v in por_celda.values()):
                break
            if por_celda[celda] >= cuota:
                continue
            try:
                # un grupo a la vez: cada grupo se persiste en cuanto existe, asi
                # una desconexion de Colab no se lleva la diana entera
                got = cal.generate(
                    smp,
                    prompt,
                    group,
                    max_new,
                    args.batch,
                    stop_on_repeat=False,
                    stop_on_density=args.stop_on_density,
                    max_genes=max_genes or None,
                )
            except Exception as exc:
                print("".join(traceback.format_exception(exc)).rstrip())
                print(f"\nFALLO generando {target}/{args.precision} semillas {group}: {type(exc).__name__}: {exc}")
                write_atomic(
                    path,
                    payload(target, args.precision, contract, rows, n_ok, min_usable, f"{type(exc).__name__}: {exc}"),
                )
                return EXIT_GEN
            for row in got:
                row["precision"] = args.precision
                row["cell_idx"] = celda
                row["stats"] = cal.parse_stats(row["text"], gene_to_idx)
                row["off_contract_repeat"] = row["stats"]["first_repeat"]
                rows.append(row)
                if row["stats"]["usable"]:
                    n_ok += 1
                    por_celda[celda] += 1
                s_ = row["stats"]
                flag = "aprovechable" if s_["usable"] else "DESCARTADA"
                flag += " " + {
                    "eos": "eos",
                    "density": "cortada-densidad",
                    "gene_cap": "tope-genes",
                    "max_tokens": "TRUNCADA-tope",
                }.get(row["stop_reason"], row["stop_reason"])
                print(
                    f"  {target:<10} semilla {row['seed']:<3} celula {celda:<3} {row['seconds']:6.1f}s  "
                    f"{row['n_new_tokens']:5d} tokens  prefijo {s_['n_genes_prefix']} genes  "
                    f"{row['tokens_per_s']} tok/s  pico {row['peak_gib_allocated']} GiB  {flag}  [{n_ok}/{min_usable}]"
                )
            write_atomic(path, payload(target, args.precision, contract, rows, n_ok, min_usable))
        if n_ok < min_usable:
            print(f"  AVISO {target}: {n_ok} aprovechables de {min_usable} tras {len(rows)} tentativas")

    complete = sum(1 for t, _ in todo if (read_existing(target_path(args.out_dir, t)) or {}).get("complete"))
    print(f"\nDianas completas en esta pasada: {complete} de {len(todo)}")
    print(f"Salida: {args.out_dir}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.exit(main())
