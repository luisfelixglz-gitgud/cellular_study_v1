"""Tests unitarios para scripts/named_genes_accuracy.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.named_genes_accuracy import sign_accuracy, summarize_named_accuracy


def test_sign_accuracy_ignores_exact_zeros() -> None:
    pred = np.array([1.0, -1.0, 1.0, 0.0, -2.0])
    truth = np.array([0.5, -0.2, -0.1, 0.3, 0.0])
    # validos: indices 0 (acierta), 1 (acierta), 2 (falla) -> 2/3
    assert sign_accuracy(pred, truth) == pytest.approx(2.0 / 3.0)
    assert sign_accuracy(np.zeros(3), np.ones(3)) is None


def test_summarize_named_accuracy_fdr_and_wins() -> None:
    per_target = {}
    for i in range(6):
        per_target[f"T{i}"] = {
            "all_named": {
                "n_genes": 100,
                "model_sign_acc": 0.70,
                "ms_sign_acc": 0.60,
                "resid_sign_acc": 0.62,
            },
            "top50_named": {
                "n_genes": 50,
                "model_sign_acc": 0.75,
                "ms_sign_acc": 0.60,
                "resid_sign_acc": 0.68,
            },
        }
    s = summarize_named_accuracy(per_target)
    assert s["all_named"]["model_wins_vs_ms"] == 6
    assert s["top50_named"]["resid_above_50_wins"] == 6
    assert "wilcoxon_vs_ms_q_bh" in s["all_named"]
    assert "wilcoxon_resid_vs_50_q_bh" in s["top50_named"]
