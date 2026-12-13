"""Cuantas dianas del split OFICIAL de k562 tienen verdad con p ajustado.

Por que hace falta (RISK seccion 5, puntos 4 y 5)
-------------------------------------------------
Dos de las limitaciones declaradas se cierran con el MISMO cambio de fuentes, y
este script mide si ese cambio es viable antes de gastar horas de GPU:

1. Nuestro conjunto retenido sale del test de VCC 2025, que el informe evalua en
   hESC [paper M.2.1]. La casilla "Unseen Gene: K562" se mide sobre el split
   oficial de Nadig & Replogle, que Arc publica en `arcinstitute/PIE_splits`
   (`replogle_wdataset/unseen_pert/k562/test.json`).
2. La verdad genome-wide de Replogle 2022 trae UNA fila por diana y ningun p
   ajustado, asi que el conjunto verdadero de respuesta lo definimos por
   magnitud y no por significacion [paper M.3.3.1]. El parquet de la libreria
   esencial de Arc (`de/K562.parquet` de `PIE_replogle_nadig_essential`) SI trae
   `p_adj`, `target_ncells` y `ref_ncells`.

La pregunta medible es la interseccion: cuantas dianas del split oficial estan
en ese parquet. Si son suficientes, el lote siguiente se genera sobre ellas y la
medicion queda alineada con la casilla publicada. Si no, lo sabemos antes.

Este script NO decide nada ni elige dianas: cuenta y escribe el recuento. La
seleccion sigue siendo la de `select_effect_targets.py`, con su criterio
declarado antes de generar.

Uso (CPU, sin GPU):
    uv run python scripts/official_split_coverage.py \
        --holdout data/holdout/k562_holdout_targets.json \
        --out data/reports/official_split_coverage.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - arranque como script
    sys.path.insert(0, str(REPO_ROOT))

SPLITS_REPO = "arcinstitute/PIE_splits"
SPLIT_PATH = "replogle_wdataset/unseen_pert/k562/test.json"
SPLIT_KEY = "replogle.k562"
TRUTH_REPO = "arcinstitute/PIE_replogle_nadig_essential"
TRUTH_PATH = "de/K562.parquet"
P_ADJ_COL = "p_adj"

EXIT_ENV, EXIT_SPLIT, EXIT_TRUTH = 2, 4, 5


def targets_from_split(payload: object) -> set[str]:
    """Simbolos del split oficial. Acepta lista plana o dict con `SPLIT_KEY`,
    porque el formato publicado no esta garantizado por ningun contrato."""
    if isinstance(payload, dict):
        for key in (SPLIT_KEY, "test", "perturbations", "targets"):
            if key in payload:
                return targets_from_split(payload[key])
        # dict de un solo valor: se desciende
        if len(payload) == 1:
            return targets_from_split(next(iter(payload.values())))
        raise ValueError(f"el split trae claves {sorted(payload)[:8]} y ninguna es la esperada")
    if isinstance(payload, list):
        return {str(x).split("_")[0].upper() for x in payload if str(x).strip()}
    raise ValueError(f"el split no es lista ni dict, es {type(payload).__name__}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--holdout", type=Path, help="JSON de las 96 retenidas de VCC, para comparar")
    ap.add_argument("--split-json", type=Path, help="Copia local del split oficial, si ya se bajo")
    ap.add_argument("--truth-parquet", type=Path, help="Copia local de de/K562.parquet, si ya se bajo")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "reports" / "official_split_coverage.json")
    a = ap.parse_args(argv)

    try:
        import pandas as pd
    except ImportError:
        print("FALLO: hace falta pandas (grupo analytics)")
        return EXIT_ENV

    # --- split oficial
    if a.split_json and a.split_json.exists():
        payload = json.loads(a.split_json.read_text(encoding="utf-8"))
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            print("FALLO: sin huggingface_hub y sin --split-json no hay de donde leer el split")
            return EXIT_ENV
        try:
            path = hf_hub_download(SPLITS_REPO, SPLIT_PATH, repo_type="dataset")
        except Exception as exc:
            print(f"FALLO bajando {SPLITS_REPO}/{SPLIT_PATH}: {type(exc).__name__}: {exc}")
            return EXIT_SPLIT
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        split = targets_from_split(payload)
    except ValueError as exc:
        print(f"FALLO leyendo el split: {exc}")
        return EXIT_SPLIT
    print(f"split oficial {SPLIT_PATH}: {len(split)} dianas")

    # --- verdad con p ajustado
    if a.truth_parquet and a.truth_parquet.exists():
        truth_file = a.truth_parquet
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            print("FALLO: sin huggingface_hub y sin --truth-parquet no hay de donde leer la verdad")
            return EXIT_ENV
        try:
            truth_file = Path(hf_hub_download(TRUTH_REPO, TRUTH_PATH, repo_type="dataset"))
        except Exception as exc:
            print(f"FALLO bajando {TRUTH_REPO}/{TRUTH_PATH}: {type(exc).__name__}: {exc}")
            return EXIT_TRUTH
    df = pd.read_parquet(truth_file, columns=["target", "feature", P_ADJ_COL])
    en_verdad = {str(t).upper() for t in df["target"].unique()}
    print(f"{TRUTH_PATH}: {len(en_verdad)} dianas, {df['feature'].nunique()} genes, columna {P_ADJ_COL} presente")

    comunes = sorted(split & en_verdad)
    print(f"\nINTERSECCION split oficial x verdad con p_adj: {len(comunes)} dianas")
    sig = {}
    if comunes:
        sub = df[df["target"].str.upper().isin(comunes)]
        sig = sub[sub[P_ADJ_COL] < 0.05].groupby(sub["target"].str.upper()).size().to_dict()
        con = sum(1 for t in comunes if sig.get(t, 0) > 0)
        print(f"  de ellas con al menos un DEG significativo (p_adj < 0.05): {con}")
        if con:
            cuentas = sorted(sig.values())
            print(f"  DEG significativos por diana: mediana {cuentas[len(cuentas) // 2]}, max {max(cuentas)}")

    salida = {
        "split": {"repo": SPLITS_REPO, "path": SPLIT_PATH, "n_dianas": len(split)},
        "verdad": {"repo": TRUTH_REPO, "path": TRUTH_PATH, "n_dianas": len(en_verdad)},
        "interseccion": comunes,
        "n_interseccion": len(comunes),
        "degs_significativos_por_diana": {k: int(v) for k, v in sorted(sig.items())},
    }
    if a.holdout and a.holdout.exists():
        hl = json.loads(a.holdout.read_text(encoding="utf-8"))
        retenidas = {str(t).upper() for t in (hl.get("usable") or hl.get("targets") or [])}
        salida["retenidas_vcc"] = {
            "n": len(retenidas),
            "n_en_split_oficial": len(retenidas & split),
            "n_en_verdad_con_p_adj": len(retenidas & en_verdad),
        }
        print(
            f"\nlas {len(retenidas)} retenidas de VCC: {len(retenidas & split)} estan en el split oficial, "
            f"{len(retenidas & en_verdad)} en la verdad con p_adj"
        )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEscrito {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
