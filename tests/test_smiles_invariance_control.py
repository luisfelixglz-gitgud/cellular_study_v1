"""Tests unitarios para scripts/smiles_invariance_control.py (HF #35)."""

from __future__ import annotations

import pytest

from scripts import smiles_invariance_control as sic


def _sample_raw() -> dict:
    return {
        "source": "test_tahoe",
        "cell_line": "A549",
        "cell_line_id": "CVCL_0023",
        "drugs": [
            {"id": f"DRUG_{i}_5.0uM", "drug": f"DRUG_{i}", "concentration_um": 5.0, "smiles": f"C{'C' * i}O"}
            for i in range(15)
        ],
    }


def test_select_panel_is_deterministic_and_bounded() -> None:
    drugs = _sample_raw()["drugs"]
    p1 = sic.select_panel(drugs, n=10, seed=42)
    p2 = sic.select_panel(drugs, n=10, seed=42)
    assert len(p1) == 10
    assert [d["id"] for d in p1] == [d["id"] for d in p2]
    with pytest.raises(ValueError):
        sic.select_panel(drugs, n=0)


def test_build_variant_targets_preserves_schema_and_tracks_original() -> None:
    raw = _sample_raw()
    variants = sic.build_variant_targets(
        raw,
        n=5,
        seed=123,
        canonical_fn=lambda s: f"CAN({s})",
        random_fn=lambda s, seed: f"RND({s},{seed})",
    )
    assert set(variants) == {"original", "canonical", "randomized"}
    for name, payload in variants.items():
        assert payload["n_drugs"] == 5
        assert payload["smiles_variant"] == name
        assert len(payload["drugs"]) == 5
    assert variants["canonical"]["drugs"][0]["smiles"].startswith("CAN(")
    assert variants["randomized"]["drugs"][0]["smiles"].startswith("RND(")
    assert variants["canonical"]["drugs"][0]["smiles_original"] == variants["original"]["drugs"][0]["smiles"]


def test_summarize_invariance_skips_none_and_computes_paired_stats() -> None:
    base = {
        "A": {"consensus_3cells_model_acc": 0.70},
        "B": {"consensus_3cells_model_acc": 0.80},
        "C": {"consensus_3cells_model_acc": None},
        "D": {"consensus_3cells_model_acc": 0.60},
    }
    var = {
        "A": {"consensus_3cells_model_acc": 0.72},
        "B": {"consensus_3cells_model_acc": 0.78},
        "C": {"consensus_3cells_model_acc": 0.50},
        "D": {"consensus_3cells_model_acc": 0.65},
    }
    res = sic.summarize_invariance(base, var)
    assert res["n_paired"] == 3
    assert res["variant_higher_count"] == 2
    assert res["variant_lower_count"] == 1
    assert res["diff_variant_minus_baseline"]["median"] == pytest.approx(0.02)
