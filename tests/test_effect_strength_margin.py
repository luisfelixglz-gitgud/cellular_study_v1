"""Tests unitarios para scripts/effect_strength_margin.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.effect_strength_margin import (
    load_effect_strengths,
    load_margins,
    main,
    spearman_permutation,
)


def test_spearman_permutation_monotone_and_reproducible() -> None:
    xs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ys = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    r1 = spearman_permutation(xs, ys, n_permutations=500, seed=42)
    r2 = spearman_permutation(xs, ys, n_permutations=500, seed=42)
    assert r1 == r2
    assert r1["rho"] == pytest.approx(1.0)
    assert r1["p_permutation"] is not None
    assert r1["p_permutation"] < 0.05


def test_spearman_permutation_too_few_points_returns_none() -> None:
    res = spearman_permutation(np.array([1.0, 2.0]), np.array([3.0, 4.0]), n_permutations=100)
    assert res["rho"] is None
    assert res["p_permutation"] is None


def test_load_effect_strengths_and_margins_both_formats() -> None:
    eff = {
        "detalle": [
            {"target": "MYC", "delta_l2": 10.5},
            {"target": "TP53", "delta_l2": 4.2},
            {"target": "BAD", "delta_l2": None},
        ]
    }
    strengths = load_effect_strengths(eff)
    assert strengths == {"MYC": 10.5, "TP53": 4.2}

    m1 = load_margins({"margenes_por_diana": {"myc": 0.05, "TP53": -0.01}})
    assert m1 == {"MYC": 0.05, "TP53": -0.01}

    m2 = load_margins(
        {
            "by_target": {
                "MYC": {"pearson_delta": {"model": 0.30, "mean_shift": 0.25}},
                "TP53": {"pearson_delta": {"model": 0.10, "mean_shift": 0.11}},
            }
        }
    )
    assert m2["MYC"] == pytest.approx(0.05)
    assert m2["TP53"] == pytest.approx(-0.01)


def test_analyze_and_cli(tmp_path) -> None:
    eff_path = tmp_path / "effect.json"
    mar_path = tmp_path / "margins.json"
    out_path = tmp_path / "out.json"
    eff_path.write_text(
        json.dumps(
            {
                "detalle": [
                    {"target": "G1", "delta_l2": 1.0},
                    {"target": "G2", "delta_l2": 2.0},
                    {"target": "G3", "delta_l2": 3.0},
                    {"target": "G4", "delta_l2": 4.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    mar_path.write_text(
        json.dumps({"margenes_por_diana": {"G1": -0.1, "G2": 0.0, "G3": 0.1, "G4": 0.2, "G5": 0.3}}),
        encoding="utf-8",
    )
    rc = main(
        [
            "--effect-json",
            str(eff_path),
            "--margins-json",
            str(mar_path),
            "--permutations",
            "200",
            "--seed",
            "0",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["summary"]["n_targets"] == 5
    assert saved["summary"]["n_matched"] == 4
    assert saved["summary"]["missing_in_effect"] == ["G5"]
    assert saved["by_target"]["G5"]["delta_l2"] is None
    assert saved["summary"]["rho"] == pytest.approx(1.0)
