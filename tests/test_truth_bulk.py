"""Lector del pseudobulk genome-wide de Replogle (biolab/truth_bulk.py)."""

from __future__ import annotations

import numpy as np
import pytest

from biolab import truth_bulk as tb
from biolab.recovery import REPORT_DEPTH


def _h5ad(tmp_path, x, obs_names, genes, core=None):
    ad = pytest.importorskip("anndata")
    import pandas as pd

    obs = pd.DataFrame(index=list(obs_names))
    if core is not None:
        obs["core_control"] = list(core)
    var = pd.DataFrame({"gene_name": list(genes)}, index=list(genes))
    path = tmp_path / "bulk.h5ad"
    ad.AnnData(X=np.asarray(x, dtype=np.float32), obs=obs, var=var).write_h5ad(path)
    return path


def test_el_simbolo_sale_del_indice_con_su_formato():
    assert tb.parse_symbol("0_A1BG_P1_ENSG00000121410") == "A1BG"
    assert tb.parse_symbol("10747_non-targeting_non-targeting_non-targeting") == "NON-TARGETING"
    assert tb.parse_symbol("raro") == "RARO"


def test_cada_fila_se_normaliza_a_la_profundidad_del_informe(tmp_path):
    """Las sumas por fila del archivo real van de 11.621 a 13.062, no son fijas:
    sin normalizar, una diferencia de profundidad del 5 % mueve el delta."""
    # Dos filas con el MISMO perfil relativo y profundidades distintas: su delta
    # contra el control tiene que salir identico.
    perfil = np.array([1.0, 2.0, 7.0])
    x = np.vstack([perfil * 1000, perfil * 1300, perfil * 1100])
    path = _h5ad(
        tmp_path,
        x,
        ["1_MYC_P1_ENSG1", "2_MYC_P2_ENSG1", "3_non-targeting_non-targeting_non-targeting"],
        ["A", "B", "C"],
    )
    truth = tb.read_bulk_truth(path)
    assert np.allclose(truth.delta["MYC"], 0.0, atol=1e-5)
    assert truth.n_rows == {"MYC": 2}
    assert truth.n_control_rows == 1
    assert truth.depth == REPORT_DEPTH


def test_el_delta_es_la_diferencia_de_log1p_contra_la_media_de_los_controles(tmp_path):
    x = np.array([[2.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    path = _h5ad(
        tmp_path,
        x,
        ["1_MYC_P1_E", "2_non-targeting_non-targeting_non-targeting", "3_non-targeting_non-targeting_non-targeting"],
        ["A", "B", "C"],
    )
    truth = tb.read_bulk_truth(path)
    esperado = np.log1p(np.array([2.0, 1.0, 1.0]) / 4.0 * REPORT_DEPTH) - np.log1p(
        np.array([1.0, 1.0, 1.0]) / 3.0 * REPORT_DEPTH
    )
    assert np.allclose(truth.delta["MYC"], esperado)
    assert truth.n_control_rows == 2


def test_solo_se_leen_las_dianas_pedidas(tmp_path):
    x = np.ones((3, 2))
    path = _h5ad(tmp_path, x, ["1_MYC_P1_E", "2_TP53_P1_E", "3_non-targeting_non-targeting_non-targeting"], ["A", "B"])
    truth = tb.read_bulk_truth(path, wanted={"MYC"})
    assert set(truth.delta) == {"MYC"}


def test_un_perfil_z_scored_falla_ruidosamente(tmp_path):
    """Regla cero: con valores negativos no son cuentas y la escala del informe no
    se puede reconstruir. Antes de inventar una conversion, se para."""
    x = np.array([[-1.0, 2.0], [1.0, 1.0]])
    path = _h5ad(tmp_path, x, ["1_MYC_P1_E", "2_non-targeting_non-targeting_non-targeting"], ["A", "B"])
    with pytest.raises(tb.TruthBulkError, match="negativos"):
        tb.read_bulk_truth(path)


def test_sin_filas_non_targeting_no_hay_delta(tmp_path):
    path = _h5ad(tmp_path, np.ones((2, 2)), ["1_MYC_P1_E", "2_TP53_P1_E"], ["A", "B"])
    with pytest.raises(tb.TruthBulkError, match="non-targeting"):
        tb.read_bulk_truth(path)


def test_core_control_restringe_el_control_y_exige_la_columna(tmp_path):
    x = np.array([[2.0, 1.0], [1.0, 1.0], [5.0, 1.0]])
    nombres = [
        "1_MYC_P1_E",
        "2_non-targeting_non-targeting_non-targeting",
        "3_non-targeting_non-targeting_non-targeting",
    ]
    con = _h5ad(tmp_path, x, nombres, ["A", "B"], core=[False, True, False])
    assert tb.read_bulk_truth(con, core_control_only=True).n_control_rows == 1
    assert tb.read_bulk_truth(con).n_control_rows == 2


def test_sin_la_columna_core_control_no_se_asume(tmp_path):
    path = _h5ad(tmp_path, np.ones((2, 2)), ["1_MYC_P1_E", "2_non-targeting_non-targeting_non-targeting"], ["A", "B"])
    with pytest.raises(tb.TruthBulkError, match="core_control"):
        tb.read_bulk_truth(path, core_control_only=True)


def test_sin_gene_name_en_var_se_dice_que_falta(tmp_path):
    ad = pytest.importorskip("anndata")
    import pandas as pd

    path = tmp_path / "malo.h5ad"
    ad.AnnData(
        X=np.ones((2, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["1_MYC_P1_E", "2_non-targeting_non-targeting_non-targeting"]),
        var=pd.DataFrame(index=["A", "B"]),
    ).write_h5ad(path)
    with pytest.raises(tb.TruthBulkError, match="gene_name"):
        tb.read_bulk_truth(path)
