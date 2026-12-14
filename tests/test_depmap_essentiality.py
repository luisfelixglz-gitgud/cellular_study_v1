"""Tests unitarios para scripts/depmap_essentiality.py."""

from __future__ import annotations

import json

import pytest

from scripts.depmap_essentiality import (
    DEFAULT_K562_MODEL_ID,
    analyze_essentiality,
    extract_pearson_margins,
    load_depmap_gene_effects,
    main,
)


def _write_depmap(path):
    path.write_text(
        "ModelID,MYC (4609),TP53 (7157),GATA1 (2623),NONESS (9999),EMPTYGENE (1111)\n"
        "ACH-000001,-0.1,0.2,-0.3,0.0,0.1\n"
        f"{DEFAULT_K562_MODEL_ID},-1.85,0.15,-1.20,-0.05,\n",
        encoding="utf-8",
    )


def _recovery_payload():
    return {
        "by_target": {
            "MYC": {"pearson_delta": {"model": 0.30, "mean_shift": 0.45}},
            "GATA1": {"pearson_delta": {"model": 0.35, "mean_shift": 0.42}},
            "TP53": {"pearson_delta": {"model": 0.50, "mean_shift": 0.40}},
            "NONESS": {"pearson_delta": {"model": 0.48, "mean_shift": 0.42}},
            "MISSING_GENE": {"pearson_delta": {"model": 0.40, "mean_shift": 0.39}},
        }
    }


def test_load_depmap_gene_effects_parsea_simbolos_y_omite_vacios(tmp_path):
    csv_path = tmp_path / "CRISPRGeneEffect.csv"
    _write_depmap(csv_path)
    effects = load_depmap_gene_effects(csv_path)
    assert effects == {
        "MYC": pytest.approx(-1.85),
        "TP53": pytest.approx(0.15),
        "GATA1": pytest.approx(-1.20),
        "NONESS": pytest.approx(-0.05),
    }
    assert "EMPTYGENE" not in effects


def test_load_depmap_falla_si_falta_model_id(tmp_path):
    csv_path = tmp_path / "CRISPRGeneEffect.csv"
    _write_depmap(csv_path)
    with pytest.raises(KeyError, match="ACH-999999"):
        load_depmap_gene_effects(csv_path, model_id="ACH-999999")


def test_analyze_essentiality_calcula_spearman_y_reporta_ausentes(tmp_path):
    csv_path = tmp_path / "CRISPRGeneEffect.csv"
    _write_depmap(csv_path)
    effects = load_depmap_gene_effects(csv_path)
    margins = extract_pearson_margins(_recovery_payload())
    res = analyze_essentiality(margins, effects)

    s = res["summary"]
    assert s["n_targets"] == 5
    assert s["n_matched_depmap"] == 4
    assert s["missing_in_depmap"] == ["MISSING_GENE"]
    assert res["by_target"]["MISSING_GENE"]["gene_effect"] is None
    assert res["by_target"]["MYC"]["is_essential_chronos"] is True
    assert res["by_target"]["TP53"]["is_essential_chronos"] is False
    # En este caso sintetico: mas negativo gene_effect -> peor margen (Spearman positivo +1.0)
    assert s["spearman_gene_effect_vs_margin"]["rho"] == pytest.approx(1.0)
    assert s["gene_effect_losses"]["n"] == 2
    assert s["gene_effect_wins"]["n"] == 2
    assert s["mannwhitney_losses_vs_wins_p"] is not None


def test_cli_escribe_json_valido(tmp_path):
    csv_path = tmp_path / "CRISPRGeneEffect.csv"
    rec_path = tmp_path / "recovery.json"
    out_path = tmp_path / "out.json"
    _write_depmap(csv_path)
    rec_path.write_text(json.dumps(_recovery_payload()), encoding="utf-8")

    rc = main(["--depmap-csv", str(csv_path), "--recovery-json", str(rec_path), "--out", str(out_path)])
    assert rc == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["summary"]["n_matched_depmap"] == 4
    assert saved["by_target"]["MYC"]["gene_effect"] == pytest.approx(-1.85)


def test_extract_pearson_margins_confirmacion_format():
    payload = {"margenes_por_diana": {"MYC": -0.05, "TP53": 0.08, "BAD": None}}
    margins = extract_pearson_margins(payload)
    assert set(margins) == {"MYC", "TP53"}
    assert margins["MYC"]["margin"] == pytest.approx(-0.05)
    assert margins["MYC"]["model"] is None
    assert margins["TP53"]["margin"] == pytest.approx(0.08)
