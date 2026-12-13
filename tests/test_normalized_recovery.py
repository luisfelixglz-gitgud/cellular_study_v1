"""Script del Normalized Recovery: lo que se puede probar sin modelo ni verdad real."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("normalized_recovery", REPO_ROOT / "scripts" / "normalized_recovery.py")
nr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nr
_spec.loader.exec_module(nr)


def test_el_alineado_es_por_simbolo_y_no_por_posicion():
    """El vocabulario del decoder y el de la verdad no tienen ni el mismo tamano
    ni el mismo orden: alinear por posicion compararia genes distintos."""
    a, b, shared = nr.align({"MYC": 1.0, "TP53": -2.0, "SOLO": 9.0}, {"TP53": -1.0, "MYC": 0.5})
    assert shared == ["MYC", "TP53"]
    assert a.tolist() == [1.0, -2.0] and b.tolist() == [0.5, -1.0]


def test_sin_genes_compartidos_no_falla_y_devuelve_vacio():
    a, b, shared = nr.align({"MYC": 1.0}, {"TP53": 1.0})
    assert shared == [] and len(a) == 0 and len(b) == 0


def _truth(lfc_map, padj_map=None):
    return {g: {"lfc": v, "p_adj": (padj_map or {}).get(g)} for g, v in lfc_map.items()}


def test_el_mean_shift_se_mide_sobre_los_mismos_genes_que_el_modelo():
    pred = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    shift = {"A": 0.5, "B": 0.4, "C": 0.3, "D": 0.2}
    row = nr.score_target(pred, _truth({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}), shift)
    assert row["n_genes_shared"] == 4
    assert row["pearson_delta"]["model"] == pytest.approx(1.0)
    assert row["pearson_delta"]["mean_shift"] == pytest.approx(-1.0)
    assert row["pearson_delta"]["nr_model"] > row["pearson_delta"]["nr_mean_shift"]


def test_los_significativos_salen_del_p_ajustado_de_la_verdad():
    lfc = {"A": 1.0, "B": 2.0, "C": 3.0, "D": -4.0}
    padj = {"A": 0.001, "B": 0.01, "C": 0.04, "D": 0.5}
    row = nr.score_target(lfc, _truth(lfc, padj), lfc)
    assert row["n_significant"] == 3


def test_sin_p_ajustado_no_se_inventan_significativos():
    lfc = {"A": 1.0, "B": 2.0, "C": 3.0}
    row = nr.score_target(lfc, _truth(lfc), lfc)
    assert row["n_significant"] == 0
    assert row["de_spearman_lfc"]["model"] is None


def test_una_replica_sin_prefijo_aprovechable_no_entra_en_la_media():
    class FakeControl:
        genes = ("MYC", "TP53")

    calls = []

    class FakeDecoded:
        lfc = np.array([1.0, 2.0])

    import biolab.cellgemma as cg

    original = cg.decode_lfc
    cg.decode_lfc = lambda text, control, decoder: (calls.append(text), FakeDecoded())[1]
    try:
        pred, n = nr.predicted_delta(["+MYC -TP53", " ".join(["+MYC"] * 400)], FakeControl(), None)
    finally:
        cg.decode_lfc = original
    assert n == 1 and len(calls) == 1
    assert pred == {"MYC": 1.0, "TP53": 2.0}


def _parquet(tmp_path, rows):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "truth.parquet"
    pq.write_table(pa.table(rows), path)
    return path


def test_la_verdad_solo_materializa_las_dianas_del_lote(tmp_path):
    """El parquet de K562 lleva una fila por (diana, gen) de toda la libreria
    esencial: leerlo entero no cabe en memoria, y el lote solo pide sus dianas."""
    path = _parquet(
        tmp_path,
        {
            "target": ["MYC", "MYC", "OTRA", "OTRA"],
            "feature": ["A", "B", "A", "B"],
            "log2_fold_change": [1.0, -1.0, 5.0, 5.0],
            "p_adj": [0.001, 0.5, 0.001, 0.001],
        },
    )
    truth = nr.read_truth(path, wanted=["myc"])
    assert set(truth) == {"MYC"}
    assert truth["MYC"]["A"] == {"lfc": 1.0, "p_adj": 0.001}


def test_sin_filtro_la_verdad_trae_todas_las_dianas(tmp_path):
    path = _parquet(
        tmp_path,
        {"target": ["MYC", "OTRA"], "feature": ["A", "A"], "log2_fold_change": [1.0, 2.0]},
    )
    truth = nr.read_truth(path)
    assert set(truth) == {"MYC", "OTRA"}
    assert truth["MYC"]["A"]["p_adj"] is None


def test_una_verdad_sin_las_columnas_del_contrato_falla_nombrandolas(tmp_path):
    path = _parquet(tmp_path, {"target": ["MYC"], "feature": ["A"]})
    with pytest.raises(ValueError, match="log2_fold_change"):
        nr.read_truth(path)


def test_las_dianas_del_lote_salen_del_campo_target_no_del_nombre(tmp_path):
    import json

    (tmp_path / "cualquiera.json").write_text(json.dumps({"target": "myc"}), encoding="utf-8")
    (tmp_path / "roto.json").write_text("{no es json", encoding="utf-8")
    (tmp_path / "SINCAMPO.json").write_text(json.dumps({"replicates": []}), encoding="utf-8")
    assert sorted(nr.run_targets(sorted(tmp_path.glob("*.json")))) == ["MYC", "SINCAMPO"]


def test_la_verdad_se_lleva_a_la_escala_del_informe_cuando_hay_control():
    """Medido el 2026-12-12: correlacionar nuestro delta (diferencia de log1p)
    contra el log2FC crudo dio ~0 incluso para el mean-shift, que el informe
    publica en 0.337. Con el control se convierte y las dos escalas se guardan."""
    ctrl = {"A": np.log1p(100.0), "B": np.log1p(10.0), "C": np.log1p(1.0)}
    truth = _truth({"A": 1.0, "B": 1.0, "C": 1.0})
    convertida = nr.rec.truth_delta(np.array([1.0, 1.0, 1.0]), np.array(list(ctrl.values())))
    pred = dict(zip("ABC", (float(x) for x in convertida), strict=True))
    row = nr.score_target(pred, truth, dict.fromkeys("ABC", 0.0), ctrl=ctrl)
    assert row["truth_scale"] == "delta_log1p_control_propio"
    # La prediccion ES la verdad convertida: correlacion perfecta en la escala
    # del informe, y sin embargo nada que ver con el log2FC crudo, que es
    # constante y no tiene varianza.
    assert row["pearson_delta"]["model"] == pytest.approx(1.0)
    assert row["pearson_delta_log2fc_crudo"]["model"] is None


def test_sin_control_se_correlaciona_contra_el_log2fc_crudo_y_queda_marcado():
    row = nr.score_target({"A": 1.0, "B": 2.0, "C": 3.0}, _truth({"A": 1.0, "B": 2.0, "C": 3.0}), {})
    assert row["truth_scale"] == "log2fc_crudo"


def test_el_minimo_de_dianas_para_una_mediana_esta_declarado():
    """Con tres dianas la mediana y el IQR son ruido: el script tiene que decirlo
    en vez de publicar un numero que parece un resultado."""
    assert nr.MIN_TARGETS_FOR_MEDIAN >= 10


def test_con_las_medias_de_la_verdad_no_se_usa_nuestro_control():
    """`de/K562.parquet` trae target_mean y ref_mean: el delta sale con el control
    de SU experimento, que es mejor que convertir el log2FC con una celula nuestra."""
    truth = {
        "A": {"lfc": 1.0, "p_adj": 0.001, "target_mean": 200.0, "ref_mean": 100.0},
        "B": {"lfc": 0.0, "p_adj": 0.9, "target_mean": 10.0, "ref_mean": 10.0},
        "C": {"lfc": -1.0, "p_adj": 0.001, "target_mean": 5.0, "ref_mean": 10.0},
    }
    ctrl = dict.fromkeys("ABC", 99.0)  # deliberadamente absurdo: no debe usarse
    row = nr.score_target({"A": 1.0, "B": 0.0, "C": -1.0}, truth, dict.fromkeys("ABC", 0.0), ctrl=ctrl)
    assert row["truth_scale"] == "delta_log1p_medias_de_la_verdad"
    assert row["pearson_delta"]["model"] == pytest.approx(0.9, abs=0.1)


def test_con_el_pseudobulk_el_delta_de_la_verdad_ya_viene_calculado():
    """La verdad genome-wide entra como delta por gen, no como log2FC ni medias:
    `score_target` tiene que usarlo tal cual y marcar la escala."""
    truth = {g: {"delta": v} for g, v in (("A", 1.0), ("B", -2.0), ("C", 0.5))}
    row = nr.score_target({"A": 1.0, "B": -2.0, "C": 0.5}, truth, dict.fromkeys("ABC", 0.0))
    assert row["truth_scale"] == "delta_log1p_pseudobulk"
    assert row["pearson_delta"]["model"] == pytest.approx(1.0)
    # Sin p ajustado no hay DEG significativos del informe, asi que esa metrica
    # queda en None en vez de inventarse un conjunto.
    assert row["n_significant"] == 0
    assert row["de_spearman_lfc"]["model"] is None


def test_el_conjunto_por_magnitud_usa_el_mayor_K_del_informe():
    assert nr.TOP_K_MAGNITUD == 100


def test_main_de_punta_a_punta_con_el_pseudobulk(tmp_path, monkeypatch):
    """Prueba el camino completo de `main`, que los tests por funcion no tocan:
    leer el h5ad, decodificar, el margen pareado y el informe en disco."""
    ad = pytest.importorskip("anndata")
    import json as js
    import types

    import pandas as pd

    from biolab import cellgemma as cg

    genes = ["A", "B", "C", "D"]
    # Verdad: MYC sube A y baja C; el control es la fila non-targeting.
    x = np.array([[400.0, 100.0, 25.0, 100.0], [100.0, 100.0, 100.0, 100.0]], dtype=np.float32)
    obs = pd.DataFrame(
        {"energy_test_p_value": [0.001, 0.5]}, index=["1_MYC_P1_E", "2_non-targeting_non-targeting_non-targeting"]
    )
    truth_path = tmp_path / "bulk.h5ad"
    ad.AnnData(X=x, obs=obs, var=pd.DataFrame({"gene_name": genes}, index=genes)).write_h5ad(truth_path)

    run = tmp_path / "run"
    run.mkdir()
    (run / "MYC.json").write_text(
        js.dumps({"target": "MYC", "replicates": [{"text": "+A -C", "stats": {"usable": True}}]}),
        encoding="utf-8",
    )

    control = types.SimpleNamespace(
        dataset="k562",
        genes=tuple(genes),
        ctrl_expr=np.array([5.0, 5.0, 5.0, 5.0]),
        baseline=np.array([5.0, 5.0, 5.0, 5.0]),
    )
    monkeypatch.setattr(cg, "load_hub_json", lambda *a, **k: {"k562": {}})
    # El prior no puede ser constante: sin varianza, Pearson del mean-shift es None.
    prior = dict(zip(genes, [0.5, -0.5, 0.2, -0.2], strict=True))
    monkeypatch.setattr(cg, "load_decoder", lambda *a, **k: (object(), prior))
    monkeypatch.setattr(cg, "load_control_cell", lambda *a, **k: control)
    monkeypatch.setattr(
        cg,
        "decode_lfc",
        lambda text, ctrl, dec: types.SimpleNamespace(lfc=np.array([1.0, 0.0, -1.0, 0.0])),
    )

    out = tmp_path / "informe.json"
    assert nr.main(["--run-dir", str(run), "--truth-bulk", str(truth_path), "--out", str(out)]) == 0
    report = js.loads(out.read_text(encoding="utf-8"))
    assert report["verdad_tipo"] == "pseudobulk_gwps"
    assert report["by_target"]["MYC"]["truth_scale"] == "delta_log1p_pseudobulk"
    # El modelo acierta el signo de los dos genes que cambian: Pearson positiva.
    assert report["by_target"]["MYC"]["pearson_delta"]["model"] > 0.9
    margen = report["margen"]["pearson_delta"]["todas"]
    assert margen["n"] == 1 and margen["wins"] == 1
    assert report["margen"]["pearson_delta"]["con_efecto_detectado"]["dianas"] == ["MYC"]
    # Y el aviso del log2FC de Arc no aparece en el camino del pseudobulk.
    assert not any("log2_fold_change" in c for c in report["caveats"])
