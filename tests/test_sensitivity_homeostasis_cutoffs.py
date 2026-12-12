"""Tests de regresion para el barrido de sensibilidad de homeostasis (CPU pura)."""

from __future__ import annotations

import biolab.homeostasis as H
from scripts.sensitivity_homeostasis_cutoffs import sweep_attenuation_floor, sweep_dose_threshold


def test_dose_activity_threshold_es_indiferente_en_1e6_a_1e3():
    orig = H.DOSE_ACTIVITY_THRESHOLD
    report = sweep_dose_threshold()
    assert H.DOSE_ACTIVITY_THRESHOLD == orig
    for scenario, rows in report.items():
        by_th = {r["threshold"]: r for r in rows}
        for th in (1e-6, 1e-5, 1e-4, 1e-3):
            assert by_th[th]["max_abs_diff_atp"] < 1e-4, f"{scenario} th={th}"
            assert by_th[th]["max_abs_diff_attenuation"] < 2e-4, f"{scenario} th={th}"


def test_attenuation_floor_censura_colapso_en_0_02_pero_no_en_1e3():
    orig = H.ATTENUATION_FLOOR
    report = sweep_attenuation_floor()
    assert H.ATTENUATION_FLOOR == orig

    # Nominal y estres moderado son indiferentes en todo el rango
    for name in ("S1_nominal", "S2_estres_mod"):
        for r in report[name]:
            assert r["pct_censored"] == 0.0
            assert r["max_abs_diff_vs_current"] == 0.0

    # En colapso con cortisol, 0.02 censura la cola y borra el IQR; <= 1e-3 no censura
    s4 = {r["floor"]: r for r in report["S4_colapso_cortisol"]}
    assert s4[2e-2]["pct_censored"] >= 90.0
    assert s4[2e-2]["iqr_attenuation"] == 0.0
    assert s4[1e-3]["pct_censored"] == 0.0
    assert s4[1e-3]["iqr_attenuation"] > 0.0
