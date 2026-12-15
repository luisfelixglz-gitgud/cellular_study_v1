"""Tests unitarios para scripts/mito_confounder_check.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.mito_confounder_check import (
    is_mito_target,
    is_ribo_target,
    partial_spearman_perm,
    run_confounder_checks,
)


def test_target_classifiers() -> None:
    assert is_mito_target("MRPL38")
    assert is_mito_target("COX5A")
    assert is_mito_target("CYCS")
    assert not is_mito_target("TP53")
    assert is_ribo_target("RPS19")
    assert is_ribo_target("RPL30")
    assert not is_ribo_target("BRCA1")


def test_partial_spearman_removes_pure_confounder() -> None:
    # x y y dependen exclusivamente de z -> correlacion parcial ~ 0
    z = np.arange(1.0, 21.0)
    x = 2.0 * z
    y = 3.0 * z
    res = partial_spearman_perm(x, y, z, n_permutations=200, seed=0)
    assert res["n"] == 20
    assert res["rho_partial"] is None or abs(res["rho_partial"]) < 1e-6


def test_run_confounder_checks_excludes_mito_and_ribo() -> None:
    by_target = {
        "MRPL38": {"mito": {"pred_resid_score": 1.0, "true_resid_score": 1.0}},
        "RPS19": {"mito": {"pred_resid_score": 0.9, "true_resid_score": 0.9}},
        "BRCA1": {"mito": {"pred_resid_score": 0.1, "true_resid_score": 0.1}},
        "CDK9": {"mito": {"pred_resid_score": 0.2, "true_resid_score": 0.2}},
        "INO80": {"mito": {"pred_resid_score": 0.3, "true_resid_score": 0.3}},
        "SETD2": {"mito": {"pred_resid_score": 0.4, "true_resid_score": 0.4}},
    }
    depmap = {"MRPL38": -1.5, "RPS19": -2.0, "BRCA1": -0.2, "CDK9": -0.8, "INO80": -0.5, "SETD2": -0.1}
    res = run_confounder_checks(by_target, depmap, n_permutations=200, seed=0)
    assert res["excluded_mito_targets"] == ["MRPL38"]
    assert res["excluded_ribo_targets"] == ["RPS19"]
    assert res["non_mito"]["n"] == 5
    assert res["non_mito_non_ribo"]["n"] == 4
    assert res["non_mito_non_ribo"]["rho"] == pytest.approx(1.0)
