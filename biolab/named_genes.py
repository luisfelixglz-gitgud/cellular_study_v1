"""¿Acierta el modelo en los genes que NOMBRA? (RISK 4z)

Separado de `recovery.py` a proposito. Aquel contesta si el VECTOR COMPLETO
correlaciona con la verdad mejor que el prior, y la respuesta medida en el lote
de 25 fue que no (Wilcoxon p = 0.578, RISK 4y). Este modulo contesta otra cosa:
de los ~750 genes que el modelo nombra de los ~7.400 medidos, ¿son los que de
verdad responden? La pregunta tiene sentido porque a todo gen NO nombrado el
contrato le asigna el prior [paper M.1.3], asi que el vector completo es el
prior modificado en unas pocas posiciones y la metrica de `recovery` es
insensible por construccion a lo unico que el modelo aporta.

Las reglas estan fijadas en RISK 4z ANTES de calcular nada. Aqui solo se
implementan; cambiarlas despues de ver numeros es elegir el resultado.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from biolab.recovery import hypergeom_sf

# El informe define Overlap@N con N en {50, 100, 200, 500} [paper M.3.3.1].
# 200 es el primario de RISK 4z; los otros van como descriptivos.
TOP_N_PRIMARIO = 200
TOP_N_SECUNDARIOS = (50, 100, 500)


def top_by_magnitude(delta: Mapping[str, float], n: int) -> set[str]:
    """Los `n` genes de mayor |delta|. Empates: por nombre, para que no dependa
    del orden del diccionario y la cifra sea reproducible."""
    finitos = [(g, abs(float(v))) for g, v in delta.items() if math.isfinite(float(v))]
    finitos.sort(key=lambda kv: (-kv[1], kv[0]))
    return {g for g, _ in finitos[:n]}


def enrichment(seleccion: set[str], verdad_top: set[str], fondo: set[str]) -> dict:
    """Enriquecimiento de `seleccion` en `verdad_top`, dentro de `fondo`.

    Todo se intersecta con el fondo primero: un gen que el modelo nombra pero
    que la verdad no mide no puede contar ni a favor ni en contra.

    `fold` es observado / esperado bajo el hipergeometrico. Es la cantidad que
    compara conjuntos de tamanos distintos; `p` es exacto. Sin esperado > 0 se
    devuelve None, nunca un 1.0 inventado.
    """
    sel = seleccion & fondo
    top = verdad_top & fondo
    poblacion, k_sel, k_top = len(fondo), len(sel), len(top)
    observado = len(sel & top)
    esperado = (k_sel * k_top / poblacion) if poblacion else 0.0
    fold = (observado / esperado) if esperado > 0 else None
    return {
        "n_fondo": poblacion,
        "n_seleccion": k_sel,
        "n_verdad_top": k_top,
        "observado": observado,
        "esperado": float(esperado),
        "fold": None if fold is None else float(fold),
        "log2_fold": None if not fold else float(math.log2(fold)),
        "p_hipergeometrico": hypergeom_sf(observado, poblacion, k_top, k_sel),
        "jaccard": float(len(sel & top) / len(sel | top)) if (sel or top) else None,
    }


def resumen_condiciones(folds_modelo: Sequence[float | None], margenes: Sequence[float | None]) -> dict:
    """Las DOS condiciones de RISK 4z, con su Wilcoxon bilateral cada una.

    1. Los genes nombrados estan enriquecidos: log2(fold) > 0.
    2. El modelo supera al conjunto del prior, que es el mismo para todas las
       dianas: margen pareado > 0.

    La pregunta se contesta que SI solo si pasan las dos. Devolver una sola, o
    presentar la segunda cuando la primera falla, es lo que 4z prohibe.
    """
    from biolab.recovery import wilcoxon_signed_rank

    a = [float(x) for x in folds_modelo if x is not None and math.isfinite(float(x))]
    b = [float(x) for x in margenes if x is not None and math.isfinite(float(x))]
    w_a, w_b = wilcoxon_signed_rank(a), wilcoxon_signed_rank(b)
    mediana_a = float(sorted(a)[len(a) // 2]) if a else None
    mediana_b = float(sorted(b)[len(b) // 2]) if b else None
    cond1 = bool(mediana_a is not None and mediana_a > 0 and w_a["p"] is not None and w_a["p"] < 0.05)
    cond2 = bool(mediana_b is not None and mediana_b > 0 and w_b["p"] is not None and w_b["p"] < 0.05)
    return {
        "condicion_1_enriquecimiento": {"mediana_log2_fold": mediana_a, "wilcoxon": w_a, "pasa": cond1},
        "condicion_2_supera_al_prior": {"mediana_margen_jaccard": mediana_b, "wilcoxon": w_b, "pasa": cond2},
        "contestada_que_si": cond1 and cond2,
    }
