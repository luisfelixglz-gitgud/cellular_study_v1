"""Tests unitarios para scripts/module_response_eval.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.module_response_eval import competitive_score, evaluate_modules


def test_competitive_score_basic_and_empty() -> None:
    vec = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    mask = np.array([True, True, True, False, False, False])
    assert competitive_score(vec, mask) == pytest.approx(2.0)
    assert competitive_score(vec, np.zeros(6, dtype=bool)) is None
    assert competitive_score(vec, np.ones(6, dtype=bool)) is None


def test_evaluate_modules_detects_residual_signal_and_error_reduction() -> None:
    per_target = {}
    for i, val in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
        per_target[f"T{i}"] = {
            "mito": {
                "true_score": val,
                "model_score": val * 0.95,
                "ms_score": 0.0,
                "pred_resid_score": val * 0.95,
                "true_resid_score": val,
            }
        }
    res = evaluate_modules(per_target, ["mito"], n_permutations=500, seed=0)
    blk = res["mito"]
    assert blk["n"] == 6
    assert blk["residual_spearman_rho"] == pytest.approx(1.0)
    assert blk["residual_spearman_p"] < 0.05
    assert blk["model_lower_error_wins"] == 6
    assert blk["abs_err_model"]["median"] < blk["abs_err_mean_shift"]["median"]
    assert "residual_spearman_q_bh" in blk
    assert "wilcoxon_q_bh" in blk
