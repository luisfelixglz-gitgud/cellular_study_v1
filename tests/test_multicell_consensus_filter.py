"""Tests unitarios para scripts/multicell_consensus_filter.py."""

from __future__ import annotations

import pytest

from scripts.multicell_consensus_filter import summarize_consensus


def test_summarize_consensus_basic() -> None:
    per_target = {}
    for i in range(6):
        per_target[f"T{i}"] = {
            "n_consensus_3cells": 80,
            "n_single_cell_only": 300,
            "consensus_3cells_model_acc": 0.78,
            "consensus_3cells_ms_acc": 0.70,
            "single_cell_only_model_acc": 0.60,
        }
    s = summarize_consensus(per_target)
    assert s["n_targets_c3_vs_c1"] == 6
    assert s["c3_beats_c1_wins"] == 6
    assert s["c3_model_beats_ms_wins"] == 6
    assert s["diff_c3_minus_c1"]["median"] == pytest.approx(0.18)
    assert s["wilcoxon_c3_vs_c1_p"] is not None
    assert s["wilcoxon_c3_vs_ms_p"] is not None
