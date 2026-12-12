"""Reconstruye el conjunto de dianas RETENIDAS contra el que medir en K562.

Por que hace falta
------------------
`Normalized Recovery` [paper Ec. M.13] necesita verdad observada: su suelo es el
control sin perturbar y su techo el split-half de las replicas REALES del
dataset, no de nuestras generaciones. Y para que el numero signifique algo, la
perturbacion no puede haberse visto en el entrenamiento de CellGemma.

El informe tecnico da la via (seccion de armonizacion de holdouts de los cribados
geneticos, [paper M.2]): todas las dianas de test, simples o combinatorias, de
Virtual Cell Challenge 2025 y de Norman Combinatorial CRISPRa quedan EN CUARENTENA
en la particion de test de las CUATRO lineas celulares de Nadig & Replogle, K562
incluida. El pool retenido de N&R no se enumera en el informe, pero el split de
VCC si es publico, asi que con esas listas se reconstruye un SUBCONJUNTO de genes
que sabemos retenidos en N&R K562, cuya verdad CRISPRi es publica (GEO GSE264667).

De las dos listas, solo una es verificable
-----------------------------------------
El informe llama al split CRISPRi de VCC 2025 "el publico fijo", asi que esa
lista de dianas de test se puede leer de la fuente (Arc Virtual Cell Atlas /
`arcinstitute/PIE_arc_vcc_25`) y comprobar. VCC se midio en celulas madre
embrionarias, no en K562, pero eso da igual aqui: lo que importa es que sus
dianas quedan en cuarentena TAMBIEN en N&R K562, y es ahi donde hay verdad
CRISPRi publica contra la que medir. El split de test de Norman, en cambio, lo
define el propio informe y NO lo enumera: pasar una lista de Norman solo es
valido si se documenta de donde sale. Con VCC sola el script ya funciona.

Lo que este script NO puede saber
---------------------------------
Que el pool retenido sea exactamente este subconjunto: solo que estos genes estan
dentro de el. Un gen que no aparezca aqui puede estar retenido igualmente.
Etiquetar los resultados como "subconjunto verificado del pool retenido".

Excepcion documentada: `ARID1A`, `PTPN1` y `TGFBR2` se citan en el informe como
RETENIDOS EN ENTRENAMIENTO para Norman, asi que salen por defecto (`--exclude`).

Uso (necesita red hacia huggingface.co para el vocabulario y kg_sentences, o los
dos ficheros en local con `--vocabulary` y `--kg`):

    uv run python scripts/build_holdout_set.py \
        --targets listas/vcc_2025_test_targets.txt listas/norman_test_targets.txt \
        --out data/holdout/k562_holdout_targets.json

Cada fichero de `--targets` es un simbolo por linea, o un CSV/TSV con cabecera y
una columna de simbolos (`--column`). Lineas vacias y las que empiezan por `#` se
ignoran. Los simbolos se normalizan a mayusculas y se deduplican conservando el
orden de aparicion, para que el JSON sea reproducible.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Citados en el informe como retenidos en entrenamiento para Norman: no sirven
# como holdout aunque aparezcan en las listas de test.
RETAINED_IN_TRAINING = ("ARID1A", "PTPN1", "TGFBR2")


@dataclass(frozen=True)
class HoldoutSet:
    """Resultado de los cruces, con las cuentas de cada paso.

    Las listas se guardan enteras a proposito: el coste es despreciable y sin
    ellas no se puede auditar por que un gen cayo.
    """

    dataset: str
    usable: tuple[str, ...]
    n_declared: int
    excluded_retained: tuple[str, ...] = ()
    missing_from_vocabulary: tuple[str, ...] = ()
    missing_from_kg: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_usable(self) -> int:
        return len(self.usable)


def normalize_symbols(symbols: Iterable[str]) -> list[str]:
    """Mayusculas, sin espacios, sin duplicados y en orden de aparicion."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = raw.strip().upper()
        if not s or s.startswith("#") or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def read_symbols(path: Path, column: str | None = None) -> list[str]:
    """Un simbolo por linea, o la columna `column` de un CSV/TSV con cabecera."""
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if column is None:
        return normalize_symbols(lines)
    if not lines:
        return []
    sep = "\t" if "\t" in lines[0] else ","
    header = [h.strip().strip('"').upper() for h in lines[0].split(sep)]
    try:
        idx = header.index(column.upper())
    except ValueError as exc:
        raise ValueError(f"{path}: no tiene la columna {column!r}; cabecera: {header}") from exc
    values = []
    for ln in lines[1:]:
        cells = ln.split(sep)
        if len(cells) > idx:
            values.append(cells[idx].strip().strip('"'))
    return normalize_symbols(values)


def build_holdout(
    declared: Sequence[str],
    vocabulary: Iterable[str],
    kg_keys: Iterable[str] | None,
    *,
    dataset: str,
    excluded: Sequence[str] = RETAINED_IN_TRAINING,
    sources: Sequence[str] = (),
) -> HoldoutSet:
    """Cruza las dianas declaradas con el vocabulario del dataset y con kg_sentences.

    Los dos cruces son condiciones duras distintas y se cuentan aparte: sin el gen
    en el vocabulario el decoder no puede emitir su residual, y sin su frase en
    `kg_sentences.json` el prompt no se puede construir con el contrato oficial.
    """
    declared = normalize_symbols(declared)
    vocab = {g.strip().upper() for g in vocabulary}
    kg = None if kg_keys is None else {g.strip().upper() for g in kg_keys}
    drop = {g.strip().upper() for g in excluded}

    excluded_hits = tuple(g for g in declared if g in drop)
    kept = [g for g in declared if g not in drop]
    no_vocab = tuple(g for g in kept if g not in vocab)
    kept = [g for g in kept if g in vocab]
    no_kg: tuple[str, ...] = ()
    if kg is not None:
        no_kg = tuple(g for g in kept if g not in kg)
        kept = [g for g in kept if g in kg]

    notes = ["subconjunto verificado del pool retenido, no el pool completo"]
    if kg is None:
        notes.append("sin cruce con kg_sentences.json: cuenta superior, puede caer al construir el prompt")
    return HoldoutSet(
        dataset=dataset,
        usable=tuple(kept),
        n_declared=len(declared),
        excluded_retained=excluded_hits,
        missing_from_vocabulary=no_vocab,
        missing_from_kg=no_kg,
        sources=tuple(sources),
        notes=tuple(notes),
    )


def _vocabulary_from_hub(dataset: str, model_id: str) -> list[str]:
    from biolab import cellgemma as cg

    controls = cg.load_hub_json("controls_sample.json", model_id)
    try:
        genes = controls[dataset]["genes"]
    except KeyError as exc:
        raise ValueError(f"controls_sample.json no trae el dataset {dataset!r}; hay: {sorted(controls)}") from exc
    return [str(g) for g in genes]


def _kg_from_hub(model_id: str) -> list[str]:
    from biolab import cellgemma as cg

    return [str(k) for k in cg.load_hub_json("kg_sentences.json", model_id)]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--targets", nargs="+", type=Path, required=True, help="ficheros con las dianas de test")
    p.add_argument("--column", default=None, help="columna de simbolos si los ficheros son CSV/TSV")
    p.add_argument("--dataset", default="k562", help="dataset del decoder (def. k562)")
    p.add_argument("--model-id", default="google/cellgemma-e4b")
    p.add_argument("--vocabulary", type=Path, default=None, help="vocabulario en local (un gen por linea)")
    p.add_argument("--kg", type=Path, default=None, help="kg_sentences.json en local")
    p.add_argument("--no-kg", action="store_true", help="salta el cruce con kg_sentences (da una cota superior)")
    p.add_argument("--exclude", nargs="*", default=list(RETAINED_IN_TRAINING))
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    declared: list[str] = []
    for path in a.targets:
        got = read_symbols(path, a.column)
        print(f"{path}: {len(got)} simbolos")
        declared.extend(got)

    vocabulary = read_symbols(a.vocabulary) if a.vocabulary is not None else _vocabulary_from_hub(a.dataset, a.model_id)
    if a.no_kg:
        kg_keys = None
    elif a.kg is not None:
        kg_keys = list(json.loads(a.kg.read_text(encoding="utf-8")))
    else:
        kg_keys = _kg_from_hub(a.model_id)

    hs = build_holdout(
        declared,
        vocabulary,
        kg_keys,
        dataset=a.dataset,
        excluded=a.exclude,
        sources=[str(t) for t in a.targets],
    )
    print(f"\ndeclaradas (unicas): {hs.n_declared}")
    print(f"fuera por estar retenidas en entrenamiento: {len(hs.excluded_retained)} {list(hs.excluded_retained)}")
    # Se imprimen los nombres, no solo la cuenta: cada gen que cae hay que poder
    # explicarlo (alias, gen no expresado en la linea, simbolo retirado), y
    # abrir el JSON para verlos es un paso de mas que nadie da.
    print(
        f"fuera del vocabulario de {hs.dataset} ({len(vocabulary)} genes): "
        f"{len(hs.missing_from_vocabulary)} {list(hs.missing_from_vocabulary)}"
    )
    print(f"sin frase en kg_sentences: {len(hs.missing_from_kg)} {list(hs.missing_from_kg)}")
    print(f"USABLES: {hs.n_usable}")
    for n in hs.notes:
        print(f"  aviso: {n}")
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(asdict(hs), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"escrito: {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
