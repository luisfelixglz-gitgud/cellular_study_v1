"""Tests de `scripts/decoder_floor_audit.py` (prerregistro RISK §31).

Lo que se vigila aqui no es que el script corra, es que los CINCO criterios
prerregistrados sigan significando lo que se escribio antes de calcular. Cada
test fija un umbral y su zona indeterminada: si alguien mueve una constante,
este fichero se pone rojo. Esa es toda su razon de ser.

Tambien se comprueba que el recorte se cuenta con el denominador honesto
(`frac_neg_prior_clipped` sobre las entradas que el prior quiere bajar, no
sobre todos los genes) y que la asimetria tiene el signo previsto por el
mecanismo: positiva cuando el lado a la baja se predice peor.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from scripts import decoder_floor_audit as dfa

REPO_ROOT = dfa.REPO_ROOT


# --------------------------------------------------------------------------
# El recorte en si
# --------------------------------------------------------------------------


def test_clip_stats_cuenta_solo_lo_que_cae_por_debajo_de_cero():
    ctrl = np.array([0.0, 0.5, 2.0, 5.0])
    md = np.array([-1.0, -0.2, -3.0, +1.0])
    # ctrl + md = [-1.0, +0.3, -1.0, +6.0] -> recortan el 0 y el 2
    out = dfa.clip_stats(ctrl, md)
    assert out["n_genes"] == 4
    assert out["frac_clip"] == pytest.approx(0.5)
    # de las 3 entradas con prior negativo, 2 acaban en recorte duro
    assert out["n_neg_prior"] == 3
    assert out["frac_neg_prior_clipped"] == pytest.approx(2 / 3)


def test_clip_stats_denominador_honesto_no_es_el_total():
    """El 65-91 % externo es sobre entradas NEGATIVAS, no sobre todos los genes."""
    ctrl = np.zeros(100)
    md = np.concatenate([np.full(10, -1.0), np.full(90, +1.0)])
    out = dfa.clip_stats(ctrl, md)
    assert out["frac_clip"] == pytest.approx(0.10)
    assert out["frac_neg_prior_clipped"] == pytest.approx(1.0)


def test_clip_stats_sin_prior_negativo_devuelve_none_no_cero():
    out = dfa.clip_stats(np.ones(5), np.ones(5))
    assert out["n_neg_prior"] == 0
    assert out["frac_neg_prior_clipped"] is None


def test_clip_stats_respeta_el_subconjunto_de_consenso():
    ctrl = np.array([0.0, 0.0, 9.0, 9.0])
    md = np.array([-1.0, -1.0, -1.0, -1.0])
    subset = np.array([False, False, True, True])
    assert dfa.clip_stats(ctrl, md)["frac_clip"] == pytest.approx(0.5)
    assert dfa.clip_stats(ctrl, md, subset)["frac_clip"] == pytest.approx(0.0)


def test_clip_stats_formas_distintas_es_error():
    with pytest.raises(ValueError):
        dfa.clip_stats(np.zeros(3), np.zeros(4))


# --------------------------------------------------------------------------
# Asimetria del error
# --------------------------------------------------------------------------


def test_split_accuracy_separa_por_signo_de_la_verdad():
    truth = np.array([+1.0, +1.0, -1.0, -1.0])
    pred = np.array([+1.0, +1.0, +1.0, -1.0])  # acierta los 2 al alza, 1 de 2 a la baja
    acc_up, acc_down, n_up, n_down = dfa.split_accuracy(pred, truth)
    assert (n_up, n_down) == (2, 2)
    assert acc_up == pytest.approx(1.0)
    assert acc_down == pytest.approx(0.5)


def test_split_accuracy_descarta_ceros_exactos():
    truth = np.array([0.0, +1.0, -1.0])
    pred = np.array([+1.0, 0.0, -1.0])
    acc_up, acc_down, n_up, n_down = dfa.split_accuracy(pred, truth)
    assert (n_up, n_down) == (0, 1)
    assert acc_up is None
    assert acc_down == pytest.approx(1.0)


def test_asimetria_positiva_cuando_el_lado_a_la_baja_se_predice_peor():
    """Es el signo que predice el mecanismo del suelo."""
    assert dfa.asymmetry(1.0, 0.5) == pytest.approx(0.5)
    assert dfa.asymmetry(0.5, 1.0) == pytest.approx(-0.5)
    assert dfa.asymmetry(None, 1.0) is None


# --------------------------------------------------------------------------
# Los cinco criterios, con sus zonas indeterminadas
# --------------------------------------------------------------------------


def test_criterio_1_umbrales_y_zona_indeterminada():
    otros = {"k562": 0.10, "hepg2": 0.08, "tahoe": 0.05}
    assert dfa.verdict_c1(0.15, otros)["verdict"] == "SI"  # ratio 1.5 exacto
    assert dfa.verdict_c1(0.20, otros)["verdict"] == "SI"
    assert dfa.verdict_c1(0.11, otros)["verdict"] == "NO"  # ratio 1.1 exacto
    assert dfa.verdict_c1(0.09, otros)["verdict"] == "NO"
    # entre 1.1 y 1.5 NO se redondea hacia ningun lado
    assert dfa.verdict_c1(0.13, otros)["verdict"] == "INDETERMINADO"


def test_criterio_1_sin_datos_no_inventa_veredicto():
    assert dfa.verdict_c1(None, {"k562": 0.1})["verdict"] == "SIN_DATOS"
    assert dfa.verdict_c1(0.1, {})["verdict"] == "SIN_DATOS"


def test_criterio_2_escala_del_recorte():
    assert dfa.verdict_c2({"rpe1": 0.70, "k562": 0.20})["verdict"] == "SI"
    assert dfa.verdict_c2({"rpe1": 0.65})["verdict"] == "SI"  # umbral exacto
    assert dfa.verdict_c2({"rpe1": 0.64, "k562": 0.20})["verdict"] == "NO"
    assert dfa.verdict_c2({"rpe1": None})["verdict"] == "SIN_DATOS"


def test_criterio_3_exige_signo_positivo_ademas_de_significacion():
    """Una asimetria significativa pero del signo CONTRARIO no confirma el mecanismo."""
    assert dfa.verdict_c3(0.01, +0.05)["verdict"] == "SI"
    assert dfa.verdict_c3(0.01, -0.05)["verdict"] == "NO"
    assert dfa.verdict_c3(0.20, +0.05)["verdict"] == "NO"
    assert dfa.verdict_c3(None, +0.05)["verdict"] == "SIN_DATOS"


def test_criterio_4_umbrales_y_zona_indeterminada():
    assert dfa.verdict_c4(-0.40, 0.01)["verdict"] == "SI"
    assert dfa.verdict_c4(-0.30, 0.01)["verdict"] == "SI"  # umbral exacto
    assert dfa.verdict_c4(-0.10, 0.01)["verdict"] == "NO"
    assert dfa.verdict_c4(-0.40, 0.50)["verdict"] == "NO"  # sin significacion
    assert dfa.verdict_c4(-0.25, 0.01)["verdict"] == "INDETERMINADO"


def test_criterio_5_replica_en_3_de_4():
    assert dfa.verdict_c5({"a": 0.1, "b": 0.2, "c": 0.3, "d": -0.1})["verdict"] == "SI"
    assert dfa.verdict_c5({"a": 0.1, "b": 0.2, "c": -0.3, "d": -0.1})["verdict"] == "NO"
    assert dfa.verdict_c5({"a": 0.1})["verdict"] == "SIN_DATOS"


def test_veredicto_conjunto_tal_como_quedo_prerregistrado():
    assert dfa.overall_verdict("SI", "SI", "SI") == "SUELO_EXPLICA_RPE1"
    assert dfa.overall_verdict("SI", "NO", "SI") == "SUELO_EXPLICA_RPE1"
    assert dfa.overall_verdict("NO", "NO", "NO") == "SUELO_DESCARTADO"
    assert dfa.overall_verdict("NO", "SI", "SI") == "SUELO_CONTRIBUYE"
    assert dfa.overall_verdict("INDETERMINADO", "NO", "SI") == "INDETERMINADO"


def test_los_umbrales_son_los_del_prerregistro():
    """Si alguien mueve una constante, este test lo dice. Ese es el punto."""
    assert (dfa.C1_SI, dfa.C1_NO) == (1.5, 1.1)
    assert dfa.C2_SI == 0.65
    assert dfa.C3_ALPHA == 0.05
    assert (dfa.C4_SI, dfa.C4_NO) == (-0.30, 0.15)


def test_tope_y_convencion_se_importan_del_arnes_comun():
    """No se redefinen aqui: un cambio alli no puede dejar este script midiendo otra cosa."""
    from scripts.confirm_truncation import CONVENCION, TOPE

    assert dfa.TOPE is TOPE
    assert dfa.CONVENCION is CONVENCION


# --------------------------------------------------------------------------
# Nivel A de extremo a extremo, sin red
# --------------------------------------------------------------------------


def _escribir_entradas(tmp_path, ctrl_por_celula, md):
    genes = [f"G{i}" for i in range(len(md))]
    controls = {
        "demo": {
            "genes": genes,
            "cells": [{"expression": list(map(float, c))} for c in ctrl_por_celula],
        }
    }
    cj = tmp_path / "controls.json"
    mj = tmp_path / "mean_delta.json"
    cj.write_text(json.dumps(controls), encoding="utf-8")
    mj.write_text(json.dumps(dict(zip(genes, map(float, md), strict=True))), encoding="utf-8")
    return cj, mj


def test_level_a_de_extremo_a_extremo(tmp_path):
    cj, mj = _escribir_entradas(tmp_path, [[0.0, 5.0, 0.0, 5.0]], [-1.0, -1.0, +1.0, +1.0])
    out = tmp_path / "a.json"
    rc = dfa.main(
        ["level-a", "--dataset", "demo", "--controls-json", str(cj), "--mean-delta-json", str(mj), "--out", str(out)]
    )
    assert rc == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["preregistration"] == "RISK §31"
    assert rep["frac_clip_mediana_celulas"] == pytest.approx(0.25)
    assert rep["por_celula"][0]["global"]["frac_neg_prior_clipped"] == pytest.approx(0.5)


def test_level_a_declara_que_no_tiene_precision(tmp_path):
    """ctrl_expr y mean_delta_global son ENTRADAS: identicas en bf16 y NF4."""
    cj, mj = _escribir_entradas(tmp_path, [[1.0, 1.0]], [-0.5, +0.5])
    out = tmp_path / "a.json"
    assert (
        dfa.main(
            [
                "level-a",
                "--dataset",
                "demo",
                "--controls-json",
                str(cj),
                "--mean-delta-json",
                str(mj),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["precision"] is None
    assert "entradas" in rep["precision_nota"]


def test_level_a_falla_si_falta_un_gen_en_el_prior(tmp_path):
    cj, _ = _escribir_entradas(tmp_path, [[1.0, 1.0]], [-0.5, +0.5])
    mj = tmp_path / "parcial.json"
    mj.write_text(json.dumps({"G0": -0.5}), encoding="utf-8")
    out = tmp_path / "a.json"
    assert (
        dfa.main(
            [
                "level-a",
                "--dataset",
                "demo",
                "--controls-json",
                str(cj),
                "--mean-delta-json",
                str(mj),
                "--out",
                str(out),
            ]
        )
        == dfa.EXIT_FAIL
    )
    assert not out.exists()


def test_level_a_falla_si_el_dataset_no_esta(tmp_path):
    cj, mj = _escribir_entradas(tmp_path, [[1.0]], [-0.5])
    out = tmp_path / "a.json"
    assert (
        dfa.main(
            [
                "level-a",
                "--dataset",
                "noexiste",
                "--controls-json",
                str(cj),
                "--mean-delta-json",
                str(mj),
                "--out",
                str(out),
            ]
        )
        == dfa.EXIT_FAIL
    )


def test_verdict_no_mezcla_precisiones(tmp_path):
    """RISK §5.1: dos precisiones en el mismo veredicto es un fallo, no un aviso."""
    a = tmp_path / "a_rpe1.json"
    a.write_text(json.dumps({"dataset": "rpe1", "frac_clip_mediana_celulas": 0.3, "por_celula": []}), encoding="utf-8")
    b1 = tmp_path / "b_nf4.json"
    b1.write_text(
        json.dumps(
            {"dataset": "rpe1", "precision": "nf4", "asimetria": {}, "asimetria_wilcoxon": {}, "rho_margen_vs_clip": {}}
        ),
        encoding="utf-8",
    )
    b2 = tmp_path / "b_bf16.json"
    b2.write_text(
        json.dumps(
            {
                "dataset": "k562",
                "precision": "bf16",
                "asimetria": {},
                "asimetria_wilcoxon": {},
                "rho_margen_vs_clip": {},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "v.json"
    rc = dfa.main(["verdict", "--level-a", str(a), "--level-b", str(b1), str(b2), "--out", str(out)])
    assert rc == dfa.EXIT_FAIL
    assert not out.exists()


def test_el_script_arranca_como_programa():
    """Importable Y ejecutable: el bootstrap de sys.path no se rompe en silencio."""
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "decoder_floor_audit.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0
    assert "level-a" in r.stdout and "level-b" in r.stdout
