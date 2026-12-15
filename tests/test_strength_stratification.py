"""Tests unitarios para scripts/strength_stratification.py."""

from __future__ import annotations

import pytest

from scripts.strength_stratification import stratify_metrics


def test_stratify_metrics_splits_by_median() -> None:
    strengths = {f"T{i}": float(i + 1) for i in range(8)}
    margins = {f"T{i}": 0.02 for i in range(8)}
    mito = {f"T{i}": {"mito": {"pred_resid_score": float(i), "true_resid_score": float(i)}} for i in range(8)}
    named = {f"T{i}": {"top50_named": {"model_sign_acc": 0.72, "ms_sign_acc": 0.65}} for i in range(8)}
    flips = {f"T{i}": {"flip_precision": 0.75} for i in range(8)}

    res = stratify_metrics(strengths, margins, mito, named, flips, n_permutations=200, seed=0)
    assert res["delta_l2_median_cutoff"] == pytest.approx(4.5)
    assert res["strata"]["lower_half"]["n"] == 4
    assert res["strata"]["upper_half"]["n"] == 4
    assert res["strata"]["lower_half"]["mito_residual"]["rho"] == pytest.approx(1.0)
    assert res["strata"]["upper_half"]["top50_flip_precision"]["median"] == pytest.approx(0.75)
