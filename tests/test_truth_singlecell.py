"""Lector de verdad single-cell ya normalizada en log1p (HepG2 y RPE1).

`nadig24_hepg2_preprocessed.h5ad` trae `var["gene_name"]`; `replogle22_rpe1_
preprocessed.h5ad` solo `var_names`. Los dos marcan los controles en
`obs["gene"] == "non-targeting"` y traen X ya en log1p, no en cuentas.
"""

from __future__ import annotations

import numpy as np
import pytest

from biolab.recovery import REPORT_DEPTH
from biolab.truth_bulk import (
    LOG1P_MAX_PLAUSIBLE,
    TruthBulkError,
    es_singlecell,
    parece_log1p,
    profundidad_implicita,
    read_singlecell_truth,
    read_truth,
)

ad = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")


def _h5ad_singlecell(tmp_path, *, con_gene_name: bool, nombre: str = "sc.h5ad", gene_col: str = "gene"):
    """AnnData minimo con la forma de HepG2 (gene_name) o RPE1 (var_names)."""
    x = np.array(
        [
            [1.0, 2.0, 0.0],  # non-targeting
            [1.0, 2.0, 0.0],  # non-targeting
            [2.0, 2.0, 0.0],  # AAA
            [4.0, 2.0, 0.0],  # AAA
            [1.0, 5.0, 0.0],  # BBB
        ],
        dtype=float,
    )
    obs = pd.DataFrame({gene_col: ["non-targeting", "non-targeting", "AAA", "AAA", "BBB"]})
    obs.index = [f"c{i}" for i in range(x.shape[0])]
    var = pd.DataFrame(index=["g1", "g2", "g3"])
    if con_gene_name:
        var["gene_name"] = ["GEN1", "GEN2", "GEN3"]
    else:
        var.index = ["GEN1", "GEN2", "GEN3"]
    path = tmp_path / nombre
    ad.AnnData(X=x, obs=obs, var=var).write_h5ad(path)
    return path


class TestParecelog1p:
    def test_cuentas_crudas_no_parecen_log1p(self) -> None:
        assert parece_log1p(np.array([[0.0, 350.0]])) is False

    def test_valores_pequenos_parecen_log1p(self) -> None:
        assert parece_log1p(np.array([[0.0, 3.4]])) is True

    def test_el_umbral_es_inclusivo(self) -> None:
        assert parece_log1p(np.array([[LOG1P_MAX_PLAUSIBLE]])) is True


class TestReadSinglecellTruth:
    def test_hepg2_con_gene_name(self, tmp_path) -> None:
        t = read_singlecell_truth(_h5ad_singlecell(tmp_path, con_gene_name=True))
        assert t.genes == ("GEN1", "GEN2", "GEN3")
        assert t.n_control_rows == 2
        # AAA: media de celulas (3,2,0) menos control (1,2,0)
        assert np.allclose(t.delta["AAA"], [2.0, 0.0, 0.0])
        assert np.allclose(t.delta["BBB"], [0.0, 3.0, 0.0])
        assert t.n_rows == {"AAA": 2, "BBB": 1}

    def test_rpe1_sin_gene_name_usa_var_names(self, tmp_path) -> None:
        t = read_singlecell_truth(_h5ad_singlecell(tmp_path, con_gene_name=False))
        assert t.genes == ("GEN1", "GEN2", "GEN3")
        assert np.allclose(t.delta["AAA"], [2.0, 0.0, 0.0])

    def test_no_afirma_la_profundidad_del_fichero(self, tmp_path) -> None:
        t = read_singlecell_truth(_h5ad_singlecell(tmp_path, con_gene_name=True))
        assert t.depth is None, "afirmar 12.142 sobre un fichero que no la publica es inventarla"

    def test_no_renormaliza_ni_vuelve_a_logaritmar(self, tmp_path) -> None:
        """El delta sale de los valores tal cual, sin pasar por log1p otra vez."""
        t = read_singlecell_truth(_h5ad_singlecell(tmp_path, con_gene_name=True))
        assert np.allclose(t.delta["BBB"], [0.0, 3.0, 0.0])

    def test_wanted_filtra_las_dianas(self, tmp_path) -> None:
        t = read_singlecell_truth(_h5ad_singlecell(tmp_path, con_gene_name=True), wanted={"BBB"})
        assert set(t.delta) == {"BBB"}

    def test_falla_ruidosamente_sin_columna_de_diana(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True, gene_col="perturbacion")
        with pytest.raises(TruthBulkError, match="obs no trae 'gene'"):
            read_singlecell_truth(p)

    def test_columna_de_diana_configurable(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True, gene_col="perturbacion")
        t = read_singlecell_truth(p, gene_col="perturbacion")
        assert set(t.delta) == {"AAA", "BBB"}

    def test_falla_ruidosamente_sin_controles(self, tmp_path) -> None:
        x = np.array([[1.0, 2.0], [2.0, 2.0]], dtype=float)
        obs = pd.DataFrame({"gene": ["AAA", "BBB"]}, index=["c0", "c1"])
        var = pd.DataFrame(index=["GEN1", "GEN2"])
        p = tmp_path / "sin_ctrl.h5ad"
        ad.AnnData(X=x, obs=obs, var=var).write_h5ad(p)
        with pytest.raises(TruthBulkError, match="ninguna celula"):
            read_singlecell_truth(p)

    def test_rechaza_cuentas_crudas_en_vez_de_tratarlas_como_log1p(self, tmp_path) -> None:
        x = np.array([[10.0, 400.0], [10.0, 400.0], [20.0, 400.0]], dtype=float)
        obs = pd.DataFrame({"gene": ["non-targeting", "non-targeting", "AAA"]}, index=["a", "b", "c"])
        var = pd.DataFrame(index=["GEN1", "GEN2"])
        p = tmp_path / "cuentas.h5ad"
        ad.AnnData(X=x, obs=obs, var=var).write_h5ad(p)
        with pytest.raises(TruthBulkError, match="no parece estar ya en log1p"):
            read_singlecell_truth(p)

    def test_rechaza_valores_negativos(self, tmp_path) -> None:
        x = np.array([[1.0, -2.0], [1.0, -2.0], [2.0, -2.0]], dtype=float)
        obs = pd.DataFrame({"gene": ["non-targeting", "non-targeting", "AAA"]}, index=["a", "b", "c"])
        var = pd.DataFrame(index=["GEN1", "GEN2"])
        p = tmp_path / "neg.h5ad"
        ad.AnnData(X=x, obs=obs, var=var).write_h5ad(p)
        with pytest.raises(TruthBulkError, match="negativos"):
            read_singlecell_truth(p)


class TestReadTruthDespacha:
    def test_despacha_al_lector_single_cell(self, tmp_path) -> None:
        t = read_truth(_h5ad_singlecell(tmp_path, con_gene_name=False))
        assert np.allclose(t.delta["AAA"], [2.0, 0.0, 0.0])
        assert t.depth is None

    def test_despacha_al_pseudobulk_cuando_no_hay_columna_de_diana(self, tmp_path) -> None:
        x = np.array([[2.0, 1.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        obs = pd.DataFrame(index=["3_AAA_P1_ENSG1", "1_non-targeting_nt_E0", "2_non-targeting_nt_E0"])
        var = pd.DataFrame({"gene_name": ["GEN1", "GEN2"]}, index=["g1", "g2"])
        p = tmp_path / "pseudobulk.h5ad"
        ad.AnnData(X=x, obs=obs, var=var).write_h5ad(p)
        t = read_truth(p)
        assert t.depth == REPORT_DEPTH, "el pseudobulk si normaliza y si afirma su profundidad"
        assert set(t.delta) == {"AAA"}

    def test_el_despacho_va_por_estructura_y_no_por_magnitudes(self, tmp_path) -> None:
        """Un pseudobulk de cuentas pequenas no se confunde con log1p."""
        x = np.array([[2.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        obs = pd.DataFrame(index=["3_AAA_P1_ENSG1", "1_non-targeting_nt_E0"])
        var = pd.DataFrame({"gene_name": ["GEN1", "GEN2"]}, index=["g1", "g2"])
        p = tmp_path / "cuentas_pequenas.h5ad"
        ad.AnnData(X=x, obs=obs, var=var).write_h5ad(p)
        assert es_singlecell(p) is False
        assert read_truth(p).depth == REPORT_DEPTH

    def test_es_singlecell_detecta_la_columna(self, tmp_path) -> None:
        assert es_singlecell(_h5ad_singlecell(tmp_path, con_gene_name=True)) is True


class TestOperadorDePseudobulk:
    """Los dos operadores son construibles y NO dan lo mismo (Jensen)."""

    def test_expm1_es_el_inverso_exacto_de_log1p(self) -> None:
        x = np.array([0.0, 0.5, 3.4, 9.4, 20.0])
        assert np.allclose(np.log1p(np.expm1(x)), x, rtol=0, atol=1e-12)

    def test_mean_of_log_es_el_defecto(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True)
        assert np.allclose(
            read_singlecell_truth(p).delta["AAA"], read_singlecell_truth(p, pseudobulk="mean_of_log").delta["AAA"]
        )

    def test_log_of_mean_reproduce_la_construccion_de_k562(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True)
        t = read_singlecell_truth(p, pseudobulk="log_of_mean")
        # AAA: celulas (2,4) en g1 contra control (1,1); todo via expm1/log1p
        esperado = np.log1p(np.expm1(np.array([2.0, 4.0])).mean()) - np.log1p(np.expm1(np.array([1.0, 1.0])).mean())
        assert np.isclose(t.delta["AAA"][0], esperado)

    def test_los_dos_operadores_difieren(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True)
        a = read_singlecell_truth(p, pseudobulk="mean_of_log").delta["AAA"]
        b = read_singlecell_truth(p, pseudobulk="log_of_mean").delta["AAA"]
        assert not np.allclose(a, b), "si coincidieran, la eleccion no importaria y no haria falta declararla"

    def test_operador_desconocido_falla_ruidosamente(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True)
        with pytest.raises(TruthBulkError, match="desconocido"):
            read_singlecell_truth(p, pseudobulk="media")

    def test_read_truth_pasa_el_operador(self, tmp_path) -> None:
        p = _h5ad_singlecell(tmp_path, con_gene_name=True)
        a = read_truth(p, pseudobulk="log_of_mean").delta["AAA"]
        b = read_singlecell_truth(p, pseudobulk="log_of_mean").delta["AAA"]
        assert np.allclose(a, b)


class TestProfundidadImplicita:
    """`expm1(X).sum(axis=1)` diagnostica si el fichero es log1p de cuentas normalizadas."""

    def _escribe(self, tmp_path, x, nombre):
        obs = pd.DataFrame({"gene": ["non-targeting"] * x.shape[0]}, index=[f"c{i}" for i in range(x.shape[0])])
        var = pd.DataFrame(index=[f"GEN{i}" for i in range(x.shape[1])])
        p = tmp_path / nombre
        ad.AnnData(X=np.asarray(x, dtype=float), obs=obs, var=var).write_h5ad(p)
        return p

    def test_detecta_la_profundidad_de_un_fichero_bien_normalizado(self, tmp_path) -> None:
        cuentas = np.array([[6071.0, 6071.0], [3000.0, 9142.0]])
        p = self._escribe(tmp_path, np.log1p(cuentas), "norm.h5ad")
        res = profundidad_implicita(p)
        assert np.isclose(res["mediana"], 12142.0, rtol=1e-6)
        assert res["cv"] < 1e-6, "sumas constantes = normalizacion a profundidad fija"

    def test_delata_un_fichero_que_no_es_log1p_de_cuentas_normalizadas(self, tmp_path) -> None:
        p = self._escribe(tmp_path, np.array([[1.0, 2.0], [5.0, 0.0]]), "raro.h5ad")
        assert profundidad_implicita(p)["cv"] > 0.1, "sumas dispersas = no es una normalizacion a profundidad fija"

    def test_lleva_la_profundidad_del_informe_para_comparar(self, tmp_path) -> None:
        p = self._escribe(tmp_path, np.log1p(np.array([[6071.0, 6071.0]])), "d.h5ad")
        assert profundidad_implicita(p)["report_depth"] == REPORT_DEPTH
