"""Aritmetica de RISK 4z: enriquecimiento, Overlap@N y las dos condiciones.

No se prueba el script entero (necesita decoder y h5ad de 0,37 GB): se prueban
las funciones puras, que es donde esta la estadistica que decide.
"""

from __future__ import annotations

import math

import pytest

from biolab import named_genes as ng
from biolab.recovery import hypergeom_sf, wilcoxon_signed_rank

# ------------------------------------------------------- top_by_magnitude


def test_top_toma_la_magnitud_y_no_el_signo():
    delta = {"A": -5.0, "B": 0.1, "C": 3.0, "D": -0.2}
    assert ng.top_by_magnitude(delta, 2) == {"A", "C"}


def test_top_rompe_empates_por_nombre_y_no_por_orden_del_dict():
    uno = {"ZZZ": 1.0, "AAA": 1.0, "MMM": 1.0}
    otro = {"MMM": 1.0, "ZZZ": 1.0, "AAA": 1.0}
    assert ng.top_by_magnitude(uno, 2) == ng.top_by_magnitude(otro, 2) == {"AAA", "MMM"}


def test_top_descarta_no_finitos():
    delta = {"A": float("nan"), "B": 1.0, "C": float("inf"), "D": 0.5}
    assert ng.top_by_magnitude(delta, 3) == {"B", "D"}


def test_top_pide_mas_de_lo_que_hay():
    assert ng.top_by_magnitude({"A": 1.0}, 50) == {"A"}


# ------------------------------------------------------------- enrichment


def test_enrichment_aritmetica_a_mano():
    fondo = {f"G{i}" for i in range(100)}
    seleccion = {f"G{i}" for i in range(10)}
    verdad = {f"G{i}" for i in range(5, 25)}  # 20 genes, 5 compartidos
    e = ng.enrichment(seleccion, verdad, fondo)
    assert (e["n_fondo"], e["n_seleccion"], e["n_verdad_top"]) == (100, 10, 20)
    assert e["observado"] == 5
    assert e["esperado"] == pytest.approx(10 * 20 / 100)  # 2.0
    assert e["fold"] == pytest.approx(2.5)
    assert e["log2_fold"] == pytest.approx(math.log2(2.5))
    # union 25, interseccion 5
    assert e["jaccard"] == pytest.approx(5 / 25)
    assert e["p_hipergeometrico"] == pytest.approx(hypergeom_sf(5, 100, 20, 10))


def test_enrichment_recorta_al_fondo():
    """Un gen que el modelo nombra pero que la verdad no mide no cuenta."""
    fondo = {"A", "B"}
    e = ng.enrichment({"A", "FUERA"}, {"A", "TAMBIEN_FUERA"}, fondo)
    assert (e["n_seleccion"], e["n_verdad_top"], e["observado"]) == (1, 1, 1)
    assert e["n_fondo"] == 2


def test_enrichment_sin_esperado_devuelve_none_y_no_un_uno_inventado():
    e = ng.enrichment(set(), {"A"}, {"A", "B"})
    assert e["esperado"] == 0.0
    assert e["fold"] is None
    assert e["log2_fold"] is None
    assert e["jaccard"] == pytest.approx(0.0)


def test_enrichment_observado_cero_da_log2_fold_none_no_menos_infinito():
    fondo = {f"G{i}" for i in range(50)}
    e = ng.enrichment({"G0", "G1"}, {"G10", "G11"}, fondo)
    assert e["observado"] == 0
    assert e["fold"] == 0.0
    assert e["log2_fold"] is None


def test_enrichment_jaccard_none_cuando_los_dos_conjuntos_estan_vacios():
    assert ng.enrichment(set(), set(), {"A"})["jaccard"] is None


def test_enrichment_perfecto():
    fondo = {f"G{i}" for i in range(10)}
    sel = {"G0", "G1"}
    e = ng.enrichment(sel, sel, fondo)
    assert e["jaccard"] == pytest.approx(1.0)
    assert e["fold"] == pytest.approx(10 / 2)


# ------------------------------------------------------------ hypergeom_sf


def test_hypergeom_sf_casos_cerrados():
    # P(X >= 0) = 1 siempre
    assert hypergeom_sf(0, 100, 20, 10) == pytest.approx(1.0)
    # Pedir mas aciertos que extracciones posibles es imposible
    assert hypergeom_sf(11, 100, 20, 10) == 0.0
    # Todo el fondo es exito -> todas las extracciones aciertan
    assert hypergeom_sf(10, 100, 100, 10) == pytest.approx(1.0)


def test_hypergeom_sf_degenerado_devuelve_uno():
    assert hypergeom_sf(1, 0, 0, 0) == 1.0
    assert hypergeom_sf(1, 100, 0, 10) == 1.0
    assert hypergeom_sf(1, 100, 20, 0) == 1.0


def test_hypergeom_sf_es_monotono_decreciente_en_k():
    ps = [hypergeom_sf(k, 7389, 200, 750) for k in range(0, 40)]
    assert ps == sorted(ps, reverse=True)


# ------------------------------------------------------- wilcoxon_signed_rank


def test_wilcoxon_exacto_contra_valor_cerrado():
    """n=5 sin empates, todos positivos: W=0 y p = 2 * (1/32)."""
    r = wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r["metodo"] == "exacto"
    assert r["statistic"] == 0.0
    assert r["p"] == pytest.approx(2.0 / 32.0)
    assert r["n"] == 5


def test_wilcoxon_simetrico_en_el_signo():
    d = [0.3, -0.1, 0.7, -0.2, 0.9, 1.3, -0.5]
    a = wilcoxon_signed_rank(d)
    b = wilcoxon_signed_rank([-x for x in d])
    assert a["p"] == pytest.approx(b["p"])
    assert a["statistic"] == pytest.approx(b["statistic"])


def test_wilcoxon_declara_el_camino_normal_con_empates():
    r = wilcoxon_signed_rank([1.0, -1.0, 2.0, 3.0, -4.0, 5.0])
    assert r["metodo"] == "normal"
    assert 0.0 <= r["p"] <= 1.0


def test_wilcoxon_descarta_ceros_y_los_cuenta():
    r = wilcoxon_signed_rank([0.0, 0.0, 1.0, 2.0, 3.0])
    assert r["n_ceros"] == 2
    assert r["n"] == 3
    assert r["metodo"] == "normal"  # habia ceros: no se usa el exacto


def test_wilcoxon_sin_datos_devuelve_none_no_cero():
    r = wilcoxon_signed_rank([])
    assert r["n"] == 0
    assert r["p"] is None
    assert r["statistic"] is None
    assert r["metodo"] is None


def test_wilcoxon_ignora_no_finitos():
    r = wilcoxon_signed_rank([1.0, float("nan"), 2.0, 3.0, float("inf")])
    assert r["n"] == 3


def test_wilcoxon_p_acotado_en_uno():
    """Reparto perfectamente simetrico: el doble de la cola no puede pasar de 1."""
    r = wilcoxon_signed_rank([1.0, -2.0, 3.0, -4.0])
    assert r["p"] is not None
    assert r["p"] <= 1.0


@pytest.mark.parametrize("n", [8, 15, 25])
def test_wilcoxon_exacto_coincide_con_scipy(n):
    scipy_stats = pytest.importorskip("scipy.stats")
    import random

    rng = random.Random(1234 + n)
    # magnitudes distintas -> sin empates -> los dos usan el exacto
    d = [(i + 1) * 0.011 * rng.choice((-1.0, 1.0)) for i in range(n)]
    mio = wilcoxon_signed_rank(d)
    suyo = scipy_stats.wilcoxon(d, alternative="two-sided", mode="exact")
    assert mio["metodo"] == "exacto"
    assert mio["statistic"] == pytest.approx(float(suyo.statistic))
    assert mio["p"] == pytest.approx(float(suyo.pvalue), abs=1e-12)


def test_hypergeom_sf_coincide_con_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    for k, pobl, exitos, extr in ((12, 7389, 200, 750), (3, 50, 10, 5), (0, 100, 20, 10)):
        assert hypergeom_sf(k, pobl, exitos, extr) == pytest.approx(
            float(scipy_stats.hypergeom.sf(k - 1, pobl, exitos, extr))
        )


# -------------------------------------------------------- resumen_condiciones


def test_resumen_pide_las_dos_condiciones():
    buenos = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    malos = [-0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]
    assert ng.resumen_condiciones(buenos, buenos)["contestada_que_si"] is True
    assert ng.resumen_condiciones(buenos, malos)["contestada_que_si"] is False
    assert ng.resumen_condiciones(malos, buenos)["contestada_que_si"] is False


def test_resumen_no_pasa_con_mediana_positiva_pero_p_alto():
    """Dos dianas con margen positivo no son un resultado."""
    r = ng.resumen_condiciones([0.5, 0.5], [0.5, 0.5])
    assert r["condicion_1_enriquecimiento"]["mediana_log2_fold"] == pytest.approx(0.5)
    assert r["condicion_1_enriquecimiento"]["pasa"] is False
    assert r["contestada_que_si"] is False


def test_resumen_no_pasa_con_p_bajo_pero_mediana_negativa():
    """Perder de forma consistente es significativo, y es un NO."""
    malos = [-(i + 1) * 0.1 for i in range(8)]
    r = ng.resumen_condiciones(malos, malos)
    c = r["condicion_1_enriquecimiento"]
    assert c["wilcoxon"]["p"] < 0.05
    assert c["mediana_log2_fold"] < 0
    assert c["pasa"] is False


def test_resumen_tolera_none_en_las_listas():
    r = ng.resumen_condiciones([None, 0.3, 0.4], [0.1, None, float("nan")])
    assert r["condicion_1_enriquecimiento"]["wilcoxon"]["n"] == 2
    assert r["condicion_2_supera_al_prior"]["wilcoxon"]["n"] == 1


def test_resumen_sin_datos_no_contesta_que_si():
    r = ng.resumen_condiciones([], [])
    assert r["contestada_que_si"] is False
    assert r["condicion_1_enriquecimiento"]["mediana_log2_fold"] is None


# ------------------------------------------------------------- constantes


def test_las_n_del_informe():
    """El informe define Overlap@N con N en {50, 100, 200, 500} [paper M.3.3.1]."""
    assert ng.TOP_N_PRIMARIO == 200
    assert set(ng.TOP_N_SECUNDARIOS) | {ng.TOP_N_PRIMARIO} == {50, 100, 200, 500}


# ------------------------------------------------- el script, sin GPU ni h5ad


def test_script_importa_y_tiene_su_ayuda(capsys):
    import importlib

    mod = importlib.import_module("scripts.named_gene_enrichment")
    with pytest.raises(SystemExit) as exc:
        mod.main(["--help"])
    assert exc.value.code == 0
    assert "--truth-bulk" in capsys.readouterr().out


def test_script_falla_ruidoso_si_no_existe_el_directorio(tmp_path, capsys):
    import importlib

    mod = importlib.import_module("scripts.named_gene_enrichment")
    code = mod.main(["--run-dir", str(tmp_path / "no_existe"), "--truth-bulk", str(tmp_path / "x.h5ad")])
    assert code == mod.EXIT_ENV
    assert "FALLO" in capsys.readouterr().out


def test_script_falla_si_el_directorio_no_tiene_json(tmp_path, capsys):
    import importlib

    mod = importlib.import_module("scripts.named_gene_enrichment")
    verdad = tmp_path / "v.h5ad"
    verdad.write_bytes(b"x")
    code = mod.main(["--run-dir", str(tmp_path), "--truth-bulk", str(verdad)])
    assert code == mod.EXIT_ENV
    assert "ningun JSON" in capsys.readouterr().out


def test_named_and_predicted_sin_prefijos_no_inventa_nada():
    import importlib
    import types

    mod = importlib.import_module("scripts.named_gene_enrichment")
    control = types.SimpleNamespace(genes=("A", "B"))
    assert mod.named_and_predicted([], control, None) == (set(), {}, 0)
    assert mod.named_and_predicted(["", "   "], control, None) == (set(), {}, 0)
