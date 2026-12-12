"""Barrido de sensibilidad por decadas para constantes provisionales de homeostasis.

Evalua en CPU pura (determinista, sin escribir en Parquet ni modificar codigo de
produccion) el efecto de:
  1. `ATTENUATION_FLOOR` (actual: 0.02) sobre `transcriptional_attenuation` en
     escenarios nominal, de estres moderado y de colapso severo (con y sin cortisol).
  2. `DOSE_ACTIVITY_THRESHOLD` (actual: 1e-3) sobre `atp_stock` y
     `transcriptional_attenuation` en escenarios hormonales (insulina, cortisol,
     T3 y dosis apiladas de los 3 ejes).

Uso:
    uv run python scripts/sensitivity_homeostasis_cutoffs.py
    uv run python scripts/sensitivity_homeostasis_cutoffs.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import biolab.homeostasis as H  # noqa: E402
from biolab.homeostasis import CellularHomeostasisEngine, HomeostasisState, HormoneDose  # noqa: E402

ATTENUATION_FLOORS = (1e-5, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1)
DOSE_THRESHOLDS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)

ATTENUATION_SCENARIOS: dict[str, dict[str, Any]] = {
    "S1_nominal": {
        "residual_magnitude": 10.0,
        "phototoxicity": 0.05,
        "chemical_burden": 0.1,
        "boss_damage": 0.0,
        "cortisol": False,
    },
    "S2_estres_mod": {
        "residual_magnitude": 40.0,
        "phototoxicity": 0.25,
        "chemical_burden": 0.5,
        "boss_damage": 0.2,
        "cortisol": False,
    },
    "S3_colapso": {
        "residual_magnitude": 120.0,
        "phototoxicity": 0.85,
        "chemical_burden": 2.0,
        "boss_damage": 1.0,
        "cortisol": False,
    },
    "S4_colapso_cortisol": {
        "residual_magnitude": 120.0,
        "phototoxicity": 0.85,
        "chemical_burden": 2.0,
        "boss_damage": 1.0,
        "cortisol": True,
    },
}

DOSE_SCENARIOS = ("H1_insulin", "H2_cortisol", "H3_t3", "H4_apilado_3ejes")


def _med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return float(med), float(q75 - q25)


def sweep_attenuation_floor(
    floors: tuple[float, ...] = ATTENUATION_FLOORS,
    turns: int = 20,
) -> dict[str, list[dict[str, float]]]:
    """Barre `ATTENUATION_FLOOR` y devuelve medianas, IQR, % censurado y max|diff vs 0.02|."""
    orig = H.ATTENUATION_FLOOR
    report: dict[str, list[dict[str, float]]] = {}
    try:
        for name, cfg in ATTENUATION_SCENARIOS.items():

            def _run(floor: float, _cfg: dict[str, Any] = cfg) -> tuple[list[float], int]:
                H.ATTENUATION_FLOOR = floor
                eng = CellularHomeostasisEngine({})
                st = HomeostasisState(turn=0)
                atts: list[float] = []
                censored = 0
                for t in range(1, turns + 1):
                    doses = (HormoneDose("cortisol", 0.8, 1, 1),) if (_cfg["cortisol"] and t == 1) else ()
                    r = eng.step(
                        st,
                        residual_magnitude=_cfg["residual_magnitude"],
                        phototoxicity=_cfg["phototoxicity"],
                        chemical_burden=_cfg["chemical_burden"],
                        boss_damage=_cfg["boss_damage"],
                        new_doses=doses,
                    )
                    a = float(r.transcriptional_attenuation)
                    atts.append(a)
                    if abs(a - floor) <= 1e-12:
                        censored += 1
                    st = r.state_out
                return atts, censored

            base_att, _ = _run(orig)
            rows: list[dict[str, float]] = []
            for fl in floors:
                atts, censored = _run(fl)
                med, iqr = _med_iqr(atts)
                max_diff = max(abs(x - y) for x, y in zip(atts, base_att, strict=True))
                rows.append(
                    {
                        "floor": fl,
                        "median_attenuation": med,
                        "iqr_attenuation": iqr,
                        "min_attenuation": min(atts),
                        "pct_censored": 100.0 * censored / turns,
                        "max_abs_diff_vs_current": max_diff,
                    }
                )
            report[name] = rows
    finally:
        H.ATTENUATION_FLOOR = orig
    return report


def sweep_dose_threshold(
    thresholds: tuple[float, ...] = DOSE_THRESHOLDS,
    turns: int = 40,
) -> dict[str, list[dict[str, float | int]]]:
    """Barre `DOSE_ACTIVITY_THRESHOLD` y devuelve turnos activos, medianas/IQR y max|diff vs 1e-3|."""
    orig = H.DOSE_ACTIVITY_THRESHOLD
    report: dict[str, list[dict[str, float | int]]] = {}
    try:
        for name in DOSE_SCENARIOS:

            def _run(thresh: float, _name: str = name) -> tuple[int, list[float], list[float]]:
                H.DOSE_ACTIVITY_THRESHOLD = thresh
                eng = CellularHomeostasisEngine({})
                st = HomeostasisState(turn=0)
                atps: list[float] = []
                atts: list[float] = []
                active_turns = 0
                for t in range(1, turns + 1):
                    doses: tuple[HormoneDose, ...] = ()
                    if _name == "H1_insulin" and t == 1:
                        doses = (HormoneDose("insulin", 0.8, 1, 1),)
                    elif _name == "H2_cortisol" and t == 1:
                        doses = (HormoneDose("cortisol", 0.8, 1, 1),)
                    elif _name == "H3_t3" and t == 1:
                        doses = (HormoneDose("t3", 0.8, 1, 1),)
                    elif _name == "H4_apilado_3ejes" and t % 3 == 1:
                        doses = (
                            HormoneDose("insulin", 0.6, t, t),
                            HormoneDose("cortisol", 0.6, t, t),
                            HormoneDose("t3", 0.6, t, t),
                        )
                    r = eng.step(
                        st,
                        residual_magnitude=15.0,
                        chemical_burden=0.2,
                        new_doses=doses,
                    )
                    if r.state_out.doses:
                        active_turns += 1
                    atps.append(float(r.state_out.atp_stock))
                    atts.append(float(r.transcriptional_attenuation))
                    st = r.state_out
                return active_turns, atps, atts

            _, base_atp, base_att = _run(orig)
            rows: list[dict[str, float | int]] = []
            for th in thresholds:
                act, atps, atts = _run(th)
                m_atp, i_atp = _med_iqr(atps)
                m_att, i_att = _med_iqr(atts)
                d_atp = max(abs(x - y) for x, y in zip(atps, base_atp, strict=True))
                d_att = max(abs(x - y) for x, y in zip(atts, base_att, strict=True))
                rows.append(
                    {
                        "threshold": th,
                        "active_turns": act,
                        "median_atp": m_atp,
                        "iqr_atp": i_atp,
                        "median_attenuation": m_att,
                        "iqr_attenuation": i_att,
                        "max_abs_diff_atp": d_atp,
                        "max_abs_diff_attenuation": d_att,
                    }
                )
            report[name] = rows
    finally:
        H.DOSE_ACTIVITY_THRESHOLD = orig
    return report


def _print_tables(
    att_report: dict[str, list[dict[str, float]]],
    dose_report: dict[str, list[dict[str, float | int]]],
) -> None:
    print("=== BARRIDO 1: ATTENUATION_FLOOR ===")
    for name, rows in att_report.items():
        print(f"\n--- {name} ---")
        print(
            f"{'floor':>8} | {'med(atten)':>10} | {'IQR(atten)':>10} | {'min(atten)':>10} | {'%censurado':>10} | {'max|diff|':>10}"
        )
        for r in rows:
            print(
                f"{r['floor']:8.0e} | {r['median_attenuation']:10.5f} | {r['iqr_attenuation']:10.5f}"
                f" | {r['min_attenuation']:10.5f} | {r['pct_censored']:9.1f}% | {r['max_abs_diff_vs_current']:10.6f}"
            )

    print("\n\n=== BARRIDO 2: DOSE_ACTIVITY_THRESHOLD ===")
    for name, rows in dose_report.items():
        print(f"\n--- {name} ---")
        print(
            f"{'thresh':>8} | {'turnos_act':>10} | {'med(atp)':>9} | {'IQR(atp)':>9} | {'med(att)':>9} | {'max|d_atp|':>10} | {'max|d_att|':>10}"
        )
        for r in rows:
            print(
                f"{r['threshold']:8.0e} | {r['active_turns']:10d} | {r['median_atp']:9.5f}"
                f" | {r['iqr_atp']:9.5f} | {r['median_attenuation']:9.5f}"
                f" | {r['max_abs_diff_atp']:10.6f} | {r['max_abs_diff_attenuation']:10.6f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Barrido de sensibilidad para constantes de homeostasis.")
    parser.add_argument("--json", action="store_true", help="Imprime el resultado estructurado en JSON.")
    args = parser.parse_args(argv)

    att_report = sweep_attenuation_floor()
    dose_report = sweep_dose_threshold()
    if args.json:
        print(
            json.dumps(
                {
                    "current_attenuation_floor": H.ATTENUATION_FLOOR,
                    "current_dose_activity_threshold": H.DOSE_ACTIVITY_THRESHOLD,
                    "attenuation_floor_sweep": att_report,
                    "dose_activity_threshold_sweep": dose_report,
                },
                indent=2,
            )
        )
    else:
        _print_tables(att_report, dose_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
