"""Tests unitarios para scripts/sign_flip_eval.py."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.sign_flip_eval import sign_flip_metrics, summarize_sign_flips


def test_sign_flip_metrics_basic() -> None:
    # idx 0: ms=+1, mod=-1, true=-1 -> flip correcto + discordant recuperado
    # idx 1: ms=+1, mod=-1, true=+1 -> flip incorrecto
    # idx 2: ms=+1, mod=+1, true=-1 -> no flip, discordant no recuperado
    # idx 3: ms=+1, mod=+1, true=+1 -> concordante
    y_ms = np.array([1.0, 1.0, 1.0, 1.0])
    y_mod = np.array([-1.0, -1.0, 1.0, 1.0])
    y_true = np.array([-1.0, 1.0, -1.0, 1.0])
    m = sign_flip_metrics(y_mod, y_ms, y_true)
    assert m["n_valid"] == 4
    assert m["n_model_flips"] == 2
    assert m["flip_precision"] == pytest.approx(0.5)
    assert m["n_true_discordant"] == 2
    assert m["discordant_recovery"] == pytest.approx(0.5)


def test_summarize_sign_flips_fdr() -> None:
    by_sub = {
        "top50_named": {
            f"T{i}": {
                "n_model_flips": 10,
                "flip_precision": 0.70,
                "n_true_discordant": 15,
                "discordant_recovery": 0.45,
            }
            for i in range(6)
        },
        "consensus_3cells": {
            f"T{i}": {
                "n_model_flips": 20,
                "flip_precision": 0.65,
                "n_true_discordant": 30,
                "discordant_recovery": 0.40,
            }
            for i in range(6)
        },
    }
    s = summarize_sign_flips(by_sub)
    assert s["top50_named"]["flip_precision_above_50_wins"] == 6
    assert "wilcoxon_vs_50_q_bh" in s["top50_named"]
    assert "wilcoxon_vs_50_q_bh" in s["consensus_3cells"]
