"""Tests unitarios para scripts/source_phrase_effect.py."""

from __future__ import annotations

import pytest

from scripts.source_phrase_effect import summarize_paired_margins


def test_summarize_paired_margins_basic() -> None:
    new_m = {"G1": 0.05, "G2": 0.02, "G3": -0.01, "G4": 0.04}
    old_m = {"G1": 0.01, "G2": 0.02, "G3": -0.03, "G4": 0.01, "ONLY_OLD": 0.10}
    res = summarize_paired_margins(new_m, old_m, label="M=2_vs_M=6")
    assert res["n"] == 4
    assert res["new_beats_mean_shift"] == 3
    assert res["old_beats_mean_shift"] == 3
    assert res["new_higher_than_old"] == 3
    assert res["old_higher_than_new"] == 0
    assert res["ties"] == 1
    assert res["diff_new_minus_old"]["median"] == pytest.approx(0.025)
    assert res["wilcoxon_p"] is not None


def test_summarize_paired_margins_empty_overlap() -> None:
    res = summarize_paired_margins({"A": 0.1}, {"B": 0.2}, label="empty")
    assert res["n"] == 0
    assert res["new_margin"]["median"] is None
    assert res["wilcoxon_p"] is None
