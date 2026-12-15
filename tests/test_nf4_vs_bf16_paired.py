"""Tests unitarios para scripts/nf4_vs_bf16_paired.py."""

from __future__ import annotations

import json

import pytest

from scripts.nf4_vs_bf16_paired import compare_bf16_vs_nf4, main


def _sample_report(precision: str, offset: float) -> dict:
    return {
        "precision": precision,
        "celdas": [0, 1, 2],
        "tope": 400,
        "convencion": "cero_por_lista",
        "por_celula": 2,
        "margenes_por_diana": {
            "G1": {"0": 0.01 + offset, "1": 0.02 + offset, "2": 0.03 + offset},
            "G2": {"0": -0.01 + offset, "1": 0.00 + offset, "2": 0.01 + offset},
            "G3": {"0": 0.04 + offset, "1": 0.05 + offset, "2": 0.06 + offset},
            "G4": {"0": 0.02 + offset, "1": 0.01 + offset, "2": 0.02 + offset},
        },
    }


def test_compare_bf16_vs_nf4_paired_and_fdr() -> None:
    bf = _sample_report("bf16", 0.01)
    nf = _sample_report("nf4", 0.0)
    res = compare_bf16_vs_nf4(bf, nf)
    assert res["n_shared_targets"] == 4
    assert set(res["by_cell"]) == {"0", "1", "2"}
    for ck in ("0", "1", "2"):
        assert res["by_cell"][ck]["diff_bf16_minus_nf4"]["median"] == pytest.approx(0.01)
        assert res["by_cell"][ck]["spearman_bf16_vs_nf4"] == pytest.approx(1.0)
        assert "q_bh" in res["by_cell"][ck]
    assert res["mean_across_cells"]["diff_bf16_minus_nf4"]["median"] == pytest.approx(0.01)


def test_compare_rejects_mismatched_contract_or_precision() -> None:
    bf = _sample_report("bf16", 0.0)
    nf = _sample_report("nf4", 0.0)
    nf["tope"] = 800
    with pytest.raises(ValueError, match="tope"):
        compare_bf16_vs_nf4(bf, nf)

    with pytest.raises(ValueError, match="Precisiones"):
        compare_bf16_vs_nf4(bf, _sample_report("bf16", 0.0))


def test_cli_writes_json(tmp_path) -> None:
    bf_p = tmp_path / "bf16.json"
    nf_p = tmp_path / "nf4.json"
    out_p = tmp_path / "out.json"
    bf_p.write_text(json.dumps(_sample_report("bf16", 0.005)), encoding="utf-8")
    nf_p.write_text(json.dumps(_sample_report("nf4", 0.0)), encoding="utf-8")
    rc = main(["--bf16-json", str(bf_p), "--nf4-json", str(nf_p), "--out", str(out_p)])
    assert rc == 0
    saved = json.loads(out_p.read_text(encoding="utf-8"))
    assert saved["n_shared_targets"] == 4
