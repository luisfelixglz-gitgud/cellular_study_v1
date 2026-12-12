"""Lectura por modulos sobre el vector completo del modelo.

POR QUE EXISTE ESTE MODULO. El motor leia 29 genes nominales de
`shared_data/basal_profiles.json`. Medido el 2026-12-12 (R11 en
`RISK_ASSESSMENT_AND_MITIGATION.md`): de esos 29, solo 26 estan en el vocabulario
del dataset k562, y de los 26 medibles **22 no aparecen en ninguna de las cinco
replicas** de un knockdown de MYC. La prueba hipergeometrica da p = 0.062 en la
union y p = 0.247 en la interseccion, o sea que el panel esta al nivel de un
sorteo aleatorio del transcriptoma. Pedirle 29 genes nominales a un predictor de
listas DEG, cuyo umbral de entrada es Wilcoxon >= 3.7 [paper Tabla M.4], es un
error de interfaz: el modelo nombra los genes que SI cambian, no los que le
pidamos.

QUE HACE EN SU LUGAR. Lee CONJUNTOS de genes sobre los 18.238 del dataset. Los
conjuntos no se escriben en el codigo: se cargan de `shared_data/gene_sets/`,
donde cada archivo lleva su cita, su version y su fecha de acceso, para que
cambiar de conjunto sea un cambio de dato auditable y no un parche (CLAUDE.md
§1: no inventar constantes).

DOS CANTIDADES QUE NO SE CONFUNDEN:

- **Capacidad** (`module_capacity`): estatica, sobre la expresion BASAL. Responde
  "cuanta maquinaria tiene esta linea celular". Un conjunto de VIA no sirve aqui,
  porque mezcla produccion con defensa y entonces una linea con mucho complejo I
  leeria como mas capacidad antioxidante. Para capacidad hace falta un conjunto
  cuya semantica sea la funcion, no la via.
- **Respuesta** (`module_response`): por turno, sobre el LFC. Es competitiva y
  SIN signo por gen: mediana del LFC de los miembros frente a la mediana del
  fondo. Asi no hay que repartir signos gen a gen, que seria criterio nuestro y
  no de la fuente.

TRAZABILIDAD OBLIGATORIA. Las dos cantidades devuelven `n_present` (miembros del
conjunto que existen en el vocabulario) y `n_named` (los que el modelo nombro en
esta replica). Un modulo leido con 3 de 44 miembros no es el mismo dato que uno
leido con 40, y sin esos dos numeros la cifra no es interpretable (R8).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GENE_SETS_DIR = "gene_sets"


@dataclass(frozen=True)
class GeneSet:
    """Conjunto de genes con su procedencia. `prefix` es la alternativa a una
    lista: un criterio que se evalua sobre el vocabulario, como "MT-" para los
    genes codificados en el ADN mitocondrial. Un prefijo es una DEFINICION y no
    caduca, asi que no necesita cita de miembros."""

    name: str
    members: tuple[str, ...]
    meta: Mapping[str, str]
    prefix: str | None = None

    @property
    def citation(self) -> str:
        return self.meta.get("cita", "")

    def resolve(self, vocabulary: Sequence[str]) -> tuple[str, ...]:
        """Miembros que existen en el vocabulario, en el orden del vocabulario."""
        if self.prefix is not None:
            return tuple(g for g in vocabulary if g.upper().startswith(self.prefix))
        wanted = {g.upper() for g in self.members}
        return tuple(g for g in vocabulary if g.upper() in wanted)


MITOCHONDRIAL_DNA = GeneSet(
    name="mtdna_encoded",
    members=(),
    prefix="MT-",
    meta={
        "cita": "genes codificados en el ADN mitocondrial humano; el prefijo MT- es la "
        "nomenclatura HGNC de ese locus. Es una definicion, no una seleccion.",
        "uso": "capacidad y respuesta del modulo mitocondrial",
    },
)


def load_gene_set(path: Path) -> GeneSet:
    """Un gen por linea; las lineas `# clave<TAB>valor` son la procedencia.

    Falla ruidoso si el archivo no trae cita o si el numero de miembros no cuadra
    con el que declara: un conjunto sin procedencia verificable no entra, y uno
    que declara 49 y trae 48 esta truncado.
    """
    meta: dict[str, str] = {}
    members: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if "\t" in body:
                key, _, value = body.partition("\t")
                meta[key.strip()] = value.strip()
            elif meta:  # continuacion de la clave anterior
                last = next(reversed(meta))
                meta[last] = f"{meta[last]} {body}"
            continue
        members.append(line.upper())
    if "cita" not in meta:
        raise ValueError(f"{path.name} no declara 'cita': un conjunto sin procedencia no entra (CLAUDE.md §1)")
    declared = meta.get("n_miembros")
    if declared is not None and int(declared) != len(members):
        raise ValueError(f"{path.name} declara {declared} miembros y trae {len(members)}: archivo truncado")
    name = meta.get("conjunto") or path.stem
    return GeneSet(name=name, members=tuple(members), meta=meta)


@dataclass(frozen=True)
class ModuleReadout:
    """Lectura de un modulo, con los dos contadores que la hacen interpretable."""

    name: str
    value: float | None  # None, nunca 0.0 inventado, si no hay nada que leer
    n_members: int  # miembros del conjunto
    n_present: int  # de esos, los que existen en el vocabulario
    n_named: int  # de esos, los que el modelo nombro en esta replica


def module_capacity(
    gene_set: GeneSet,
    expression: Mapping[str, float],
) -> ModuleReadout:
    """Capacidad [0, 2] = MEDIANA de los cocientes (expresion del gen / mediana
    del perfil) sobre los miembros presentes.

    Normalizar por la mediana del propio perfil, y no por una constante, hace la
    cifra comparable entre lineas celulares con profundidad de secuenciacion
    distinta, que es el error clasico al leer expresion absoluta.

    POR QUE MEDIANA DE COCIENTES Y NO MEDIA DE EXPRESION, que es lo que hacia
    `homeostasis._panel_capacity`. Una media de expresion absoluta la domina
    aritmeticamente el miembro mas expresado, asi que el conjunto deja de medir
    el conjunto. Con 3 genes elegidos eso no se notaba; sobre un conjunto de 44 a
    75 miembros es decisivo, y hay dos casos concretos: el conjunto GOMF de
    actividad antioxidante incluye HBA1, HBA2, HBB y MB, y K562 es una
    eritroleucemia que expresa globinas a nivel altisimo [hipotesis: no medido en
    este repo], de modo que la media leeria diferenciacion eritroide y la
    llamariamos capacidad antioxidante; y MT-CO1 esta entre los genes mas
    expresados de cualquier celula, asi que la media del modulo mitocondrial la
    fija el mismo gen siempre. La mediana ignora por construccion a una minoria
    de miembros extremos, sean globinas, peroxidasas generadoras o un
    transcrito mitocondrial saturado. El precio, declarado: la mediana es
    insensible a un cambio grande en unos pocos miembros, lo que es correcto para
    una propiedad de masa como una capacidad y no lo seria para detectar un
    efecto puntual.

    Sin miembros presentes devuelve None, NO 1.0: un 1.0 inventado se lee como
    "capacidad normal" y es indistinguible de una medida real (CLAUDE.md §3).
    """
    vocabulary = tuple(expression)
    present = gene_set.resolve(vocabulary)
    n_members = len(present) if gene_set.prefix is not None else len(gene_set.members)
    if not present:
        return ModuleReadout(gene_set.name, None, n_members, 0, 0)
    ref = float(np.median(np.fromiter(expression.values(), dtype=float, count=len(expression))))
    if ref <= 0.0:
        return ModuleReadout(gene_set.name, None, n_members, len(present), len(present))
    ratios = [float(expression[g]) / ref for g in present]
    return ModuleReadout(
        gene_set.name,
        float(np.clip(np.median(ratios), 0.0, 2.0)),
        n_members,
        len(present),
        len(present),
    )


def module_response(
    gene_set: GeneSet,
    lfc: Mapping[str, float],
    named: set[str] | None = None,
) -> ModuleReadout:
    """Desplazamiento del conjunto frente al fondo del transcriptoma.

    value = mediana del LFC de los miembros - mediana del LFC del fondo.

    Competitiva y sin signo por gen a proposito. Un conjunto de via mezcla
    produccion de radicales con defensa, asi que sumar sus LFC con signo positivo
    tratraria igual a NDUFB4 y a CAT. La diferencia de medianas dice si el
    programa se desplazo respecto al resto del transcriptoma, que es direccional
    a nivel de CONJUNTO sin tener que asignar direcciones gen a gen.

    `named` son los genes que el modelo nombro en esta replica. Los que no nombro
    estan en la linea base del dataset por construccion, asi que entran en el
    calculo (su LFC es 0 y eso es una prediccion), pero se cuentan aparte: una
    lectura con 3 de 44 miembros nombrados no es la misma medida que con 40.
    """
    vocabulary = tuple(lfc)
    present = gene_set.resolve(vocabulary)
    n_members = len(present) if gene_set.prefix is not None else len(gene_set.members)
    if not present:
        return ModuleReadout(gene_set.name, None, n_members, 0, 0)
    inside = {g.upper() for g in present}
    member_lfc = [float(lfc[g]) for g in present]
    background = [float(v) for g, v in lfc.items() if g.upper() not in inside]
    if not background:
        return ModuleReadout(gene_set.name, None, n_members, len(present), 0)
    n_named = len(inside & {g.upper() for g in named}) if named else 0
    value = float(np.median(member_lfc) - np.median(background))
    return ModuleReadout(gene_set.name, value, n_members, len(present), n_named)
