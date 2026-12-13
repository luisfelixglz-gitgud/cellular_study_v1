"""Tests unitarios para scripts/deg_r2.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.deg_r2 import r2_score_safe, score_target_deg_r2, summarize_deg_r2


def test_r2_score_safe_perfect_and_degenerate() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score_safe(y, y) == pytest.approx(1.0)
    # Constante -> SS_tot == 0 -> None (nunca 0.0)
    assert r2_score_safe(np.array([2.0, 2.0, 2.0]), np.array([2.0, 2.1, 1.9])) is None
    # Menos de 2 puntos -> None
    assert r2_score_safe(np.array([1.0]), np.array([1.0])) is None


def test_score_target_deg_r2_uses_absolute_profiles_and_top_k() -> None:
    genes = ["G1", "G2", "G3", "G4", "G5"]
    x_ctrl = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # Deltas reales: G1=+0.01 (pequeno), G2=-1.5, G3=+2.0, G4=-1.0, G5=+0.05
    true_delta = np.array([0.01, -1.5, 2.0, -1.0, 0.05])
    y_true_abs = x_ctrl + true_delta

    # El modelo acierta exacto en los top-3 (G3, G2, G4) y falla en G1/G5
    pred_delta = {"G1": 10.0, "G2": -1.5, "G3": 2.0, "G4": -1.0, "G5": -10.0}
    ms_delta = {"G1": 0.0, "G2": 0.0, "G3": 0.0, "G4": 0.0, "G5": 0.0}

    res = score_target_deg_r2(genes, x_ctrl, y_true_abs, pred_delta, ms_delta, k=3)
    assert res["k_used"] == 3
    assert res["top_genes"] == ["G3", "G2", "G4"]
    assert res["model_r2"] == pytest.approx(1.0)
    assert res["mean_shift_r2"] is not None
    assert res["model_r2"] > res["mean_shift_r2"]
    assert res["margin"] == pytest.approx(res["model_r2"] - res["mean_shift_r2"])


def test_score_target_deg_r2_insufficient_shared_genes() -> None:
    genes = ["G1", "G2"]
    x_ctrl = np.array([1.0, 2.0])
    y_true_abs = np.array([1.5, 2.5])
    res = score_target_deg_r2(genes, x_ctrl, y_true_abs, {"G1": 0.5}, {"G1": 0.0}, k=20)
    assert res["n_shared"] == 1
    assert res["model_r2"] is None
    assert res["mean_shift_r2"] is None
    assert res["margin"] is None


def test_summarize_deg_r2_counts_and_medians() -> None:
    by_target = {
        "T1": {"model_r2": 0.95, "mean_shift_r2": 0.90, "margin": 0.05},
        "T2": {"model_r2": 0.92, "mean_shift_r2": 0.94, "margin": -0.02},
        "T3": {"model_r2": 0.96, "mean_shift_r2": 0.91, "margin": 0.05},
        "T4": {"model_r2": None, "mean_shift_r2": None, "margin": None},
    }
    s = summarize_deg_r2(by_target)
    assert s["n_targets"] == 4
    assert s["n_scored"] == 3
    assert s["wins"] == 2
    assert s["losses"] == 1
    assert s["ties"] == 0
    assert s["model_r2"]["median"] == pytest.approx(0.95)
    assert s["mean_shift_r2"]["median"] == pytest.approx(0.91)
    assert s["margin"]["median"] == pytest.approx(0.05)
