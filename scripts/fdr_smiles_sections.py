"""Correccion FDR (Benjamini-Hochberg) de las pruebas de `RISK §28` y `RISK §29`.

Cierra el hallazgo 7 de la auditoria del PR #126: esas dos secciones reportaban `p` crudos sin `q_BH`
sobre la familia real de pruebas, mientras que `§23`/`§24` si aplican la correccion.

Reglas que fija este script, y que el test blinda:

1. **Una familia por precision, para las pruebas que viven DENTRO de una precision.** Mezclar `bf16` y
   `NF4` en una sola familia rompe el invariante del proyecto (`RISK §5.1`: los resultados de precisiones
   distintas nunca comparten informe ni fichero) y ademas inflaria `m` al doble contando dos veces la misma
   hipotesis biologica. Los contrastes ENTRE precisiones son otra hipotesis -no «como se comporta esta
   precision» sino «difieren las dos»-, asi que forman una quinta familia aparte (`s29_cross`, `m = 2`),
   que no es la de `bf16` ni la de `NF4`.
2. **La familia se define por hipotesis distintas, no por `p` impresos.** Dos lecturas de la misma
   hipotesis (p. ej. signos y Wilcoxon del mismo contraste) cuentan una sola vez.
3. **Los dos valores de jaccard de `§29` NO entran.** `precision_jaccard_paired.py` ya los imprime como
   `q` de su propia familia (`3.75e-8` y `0.0659`): volver a corregirlos seria corregir dos veces.

Los `p` de entrada se transcriben de `RISK_ASSESSMENT_AND_MITIGATION.md`: los de `s28_*` del listado de
resultados pareados de `§28` y los de `s29_*` de los dos primeros bloques de `§29` mas su comparacion
`canonical` vs `original`. No se anota el numero de linea de cada uno a proposito: las lineas se mueven con
cada edicion de `RISK` y una referencia caducada es peor que ninguna. Quien los verifique compara contra la
seccion, y `tests/test_fdr_smiles_sections.py` fija el `q` resultante de cada uno. La funcion `bh_fdr` es la
del repositorio (`biolab/analytics.py`), contrastada contra `scipy.stats.false_discovery_control` en la
auditoria del PR #126.

Uso:
    uv run python scripts/fdr_smiles_sections.py            # tabla legible
    uv run python scripts/fdr_smiles_sections.py --json     # JSON para informes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab.analytics import bh_fdr  # noqa: E402

ALPHA = 0.05

# nombre de familia -> (seccion, precision, [(hipotesis, p_crudo), ...])
FAMILIAS: dict[str, tuple[str, str, list[tuple[str, float]]]] = {
    "s28_bf16": (
        "§28",
        "bf16",
        [
            ("3c canonical vs original", 0.0020),
            ("3c canonical vs mean-shift", 0.0098),
            ("1c canonical vs original", 0.6250),
            ("3c randomized vs original", 0.0273),
            ("1c randomized vs original", 0.0645),
        ],
    ),
    "s28_nf4": (
        "§28",
        "NF4",
        [
            ("3c canonical vs original", 0.0020),
            ("3c canonical vs mean-shift", 0.0137),
            ("1c canonical vs original", 0.4922),
            ("3c randomized vs original", 0.0098),
            ("1c randomized vs original", 0.1934),
        ],
    ),
    "s29_bf16": (
        "§29",
        "bf16",
        [
            ("3c vs 1c", 6.16e-9),
            ("3c vs mean-shift", 1.02e-7),
            ("3c canonical vs original", 4.39e-7),
            ("1c canonical vs original", 1.09e-6),
        ],
    ),
    "s29_nf4": (
        "§29",
        "NF4",
        [
            ("3c vs 1c", 1.27e-11),
            ("3c vs mean-shift", 3.69e-12),
            ("3c canonical vs original", 3.48e-6),
            ("1c canonical vs original", 7.00e-8),
        ],
    ),
    "s29_cross": (
        "§29",
        "NF4-vs-bf16",
        [
            ("1c NF4 vs bf16 (exactitud)", 0.0745),
            ("3c NF4 vs bf16 (exactitud)", 1.42e-6),
        ],
    ),
}

# Valores que YA son `q` de su propia familia y por tanto quedan fuera de esta correccion.
YA_CORREGIDOS: dict[str, float] = {
    "§29 jaccard inter vs intra_bf16": 3.75e-8,
    "§29 jaccard inter vs intra_nf4": 0.0659,
}


def corregir() -> dict[str, dict]:
    """Aplica BH por familia. Devuelve un dict serializable, sin redondear."""
    salida: dict[str, dict] = {}
    for nombre, (seccion, precision, pruebas) in FAMILIAS.items():
        p = np.array([valor for _, valor in pruebas], dtype=float)
        q = bh_fdr(p)
        salida[nombre] = {
            "seccion": seccion,
            "precision": precision,
            "m": int(p.size),
            "alpha": ALPHA,
            "pruebas": [
                {
                    "hipotesis": hipotesis,
                    "p": float(valor),
                    "q_bh": float(q_i),
                    "significativa": bool(q_i < ALPHA),
                }
                for (hipotesis, valor), q_i in zip(pruebas, q, strict=True)
            ],
        }
    salida["_excluidas"] = {
        "motivo": "ya son q de su propia familia (precision_jaccard_paired.py)",
        "valores": dict(YA_CORREGIDOS),
    }
    return salida


def _imprimir(resultado: dict[str, dict]) -> None:
    for nombre, bloque in resultado.items():
        if nombre.startswith("_"):
            continue
        print(f"--- {nombre}  ({bloque['seccion']}, {bloque['precision']}, m = {bloque['m']})")
        for prueba in bloque["pruebas"]:
            marca = "SIG" if prueba["significativa"] else "NS "
            print(f"  {marca}  {prueba['hipotesis']:<32s} p = {prueba['p']:.4g}   q_BH = {prueba['q_bh']:.4g}")
    print("--- excluidas (ya son q):")
    for etiqueta, valor in resultado["_excluidas"]["valores"].items():
        print(f"       {etiqueta:<34s} q = {valor:.4g}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="imprime JSON en vez de tabla")
    args = parser.parse_args(argv)
    resultado = corregir()
    if args.json:
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
    else:
        _imprimir(resultado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
