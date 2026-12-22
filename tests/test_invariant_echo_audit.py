"""Tests de `scripts/invariant_echo_audit.py` (prerregistro RISK §32).

Lo que se vigila aqui no es que el script corra, es que los criterios
prerregistrados sigan significando lo que se escribio ANTES de calcular. Cada
test fija un umbral y su zona indeterminada: si alguien mueve una constante,
este fichero se pone rojo. Esa es toda su razon de ser.

Ademas se vigilan las dos decisiones de diseno que hacen honesto el resultado:

- La estimacion del conjunto invariante es FUERA DE MUESTRA. Las mitades salen
  de un hash del nombre de la diana, asi que son deterministas y disjuntas, y el
  mismo nombre cae siempre en la misma mitad.
- El denominador de `invariant_set` es el numero de dianas de la mitad de
  estimacion, NO el numero de dianas en que el gen aparece. La afirmacion de Dong
  et al. es "sale pase lo que pase con la entrada", no "tiene signo estable
  cuando sale", y son cosas distintas.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import invariant_echo_audit as iea

# --------------------------------------------------------------------------
# Constantes prerregistradas: moverlas es romper el prerregistro
# --------------------------------------------------------------------------


def test_constantes_prerregistradas_no_se_mueven():
    assert iea.F_INV == 0.90
    assert iea.TOP_INV == 1000
    assert iea.C1_SI == 0.15
    assert iea.C1_NO == 0.05
    assert iea.C2_FRAC_SI == pytest.approx(2 / 3)
    assert iea.C2_FRAC_NO == pytest.approx(1 / 3)
    assert iea.C4_SI == 0.65
    assert iea.C4_NO == 0.55
    assert iea.C5_MIN == 30
    assert iea.C5_NO_EVAL == 15
    assert iea.ALFA == 0.05
    assert iea.SALT_MITADES == "biolab-eco-invariante-v1"


# --------------------------------------------------------------------------
# Particion fuera de muestra
# --------------------------------------------------------------------------


def test_half_of_es_determinista_y_no_depende_del_orden():
    assert iea.half_of("TP53") == iea.half_of("TP53")
    nombres = [f"GEN{i}" for i in range(200)]
    a1, b1 = iea.split_halves(nombres)
    a2, b2 = iea.split_halves(list(reversed(nombres)))
    assert (a1, b1) == (a2, b2)


def test_split_halves_es_una_particion():
    nombres = [f"GEN{i}" for i in range(500)]
    a, b = iea.split_halves(nombres)
    assert set(a).isdisjoint(b)
    assert set(a) | set(b) == set(nombres)
    # No se exige 50/50 exacto, pero un hash sano no deja una mitad vacia.
    assert min(len(a), len(b)) > 150


def test_la_sal_cambia_las_mitades():
    nombres = [f"GEN{i}" for i in range(200)]
    assert iea.split_halves(nombres) != iea.split_halves(nombres, salt="otra-sal")


# --------------------------------------------------------------------------
# Conjunto invariante y su denominador
# --------------------------------------------------------------------------


def _signos_sinteticos() -> dict[str, dict[str, int]]:
    # SIEMPRE sale a la baja en las 10 dianas -> invariante.
    # CASI sale en 9 de 10 -> invariante con F_INV = 0.90.
    # RARO sale en 2 de 10, siempre con el mismo signo -> NO invariante.
    # VOLUBLE sale en las 10, pero con signo partido 5/5 -> NO invariante.
    sig: dict[str, dict[str, int]] = {}
    for i in range(10):
        d = {"SIEMPRE": -1, "VOLUBLE": -1 if i < 5 else +1}
        if i < 9:
            d["CASI"] = -1
        if i < 2:
            d["RARO"] = +1
        sig[f"T{i}"] = d
    return sig


def test_invariant_set_usa_el_denominador_de_dianas_no_el_de_apariciones():
    sig = _signos_sinteticos()
    out = iea.invariant_set(sig, sorted(sig))
    assert out["n_targets_estimacion"] == 10
    assert set(out["umbral"]) == {"SIEMPRE", "CASI"}
    # RARO tiene signo perfectamente estable CUANDO sale, y aun asi no entra:
    # su frecuencia entre dianas es 0.2, que es lo que mide el prerregistro.
    assert out["freq"]["RARO"] == pytest.approx(0.2)
    # VOLUBLE sale en todas, pero ningun signo llega a 0.90.
    assert out["freq"]["VOLUBLE"] == pytest.approx(0.5)


def test_invariant_set_variante_top_es_el_homologo_del_grupo_de_1000():
    sig = _signos_sinteticos()
    out = iea.invariant_set(sig, sorted(sig), top_n=2)
    assert out["n_top"] == 2
    assert set(out["top"]) == {"SIEMPRE", "CASI"}


def test_invariant_set_sin_dianas_no_inventa_nada():
    out = iea.invariant_set({}, [])
    assert out["n_targets_estimacion"] == 0
    assert out["umbral"] == [] and out["top"] == []


def test_frac_in_y_chance_level():
    assert iea.frac_in(["A", "B", "C", "D"], {"A", "C"}) == pytest.approx(0.5)
    assert iea.frac_in([], {"A"}) is None
    assert iea.chance_level({"A", "B"}, 1000) == pytest.approx(0.002)
    assert iea.chance_level({"A"}, 0) is None


# --------------------------------------------------------------------------
# Inversiones de signo
# --------------------------------------------------------------------------


def test_sign_flip_precision_solo_mira_donde_el_modelo_contradice_al_prior():
    model = np.array([+1.0, -1.0, +1.0, +1.0])
    prior = np.array([-1.0, +1.0, +1.0, -1.0])
    truth = np.array([+1.0, +1.0, -1.0, -1.0])
    # Inversiones: genes 0, 1 y 3. El modelo acierta en el 0, falla en 1 y 3.
    prec, n = iea.sign_flip_precision(model, prior, truth)
    assert n == 3
    assert prec == pytest.approx(1 / 3)


def test_sign_flip_precision_sin_inversiones_devuelve_none_no_cero():
    model = np.array([+1.0, -1.0])
    prior = np.array([+1.0, -1.0])
    truth = np.array([+1.0, -1.0])
    prec, n = iea.sign_flip_precision(model, prior, truth)
    assert n == 0
    assert prec is None


def test_sign_flip_precision_descarta_verdad_de_signo_cero():
    model = np.array([+1.0, +1.0])
    prior = np.array([-1.0, -1.0])
    truth = np.array([0.0, +1.0])
    prec, n = iea.sign_flip_precision(model, prior, truth)
    assert n == 1
    assert prec == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Criterio 1: enriquecimiento
# --------------------------------------------------------------------------


def test_c1_umbrales_y_zona_indeterminada():
    assert iea.verdict_c1(0.20, 0.01)["verdict"] == "SI"
    assert iea.verdict_c1(iea.C1_SI, 0.01)["verdict"] == "SI"  # el umbral es ">="
    assert iea.verdict_c1(0.04, 0.01)["verdict"] == "NO"
    assert iea.verdict_c1(iea.C1_NO, 0.01)["verdict"] == "NO"
    assert iea.verdict_c1(0.10, 0.01)["verdict"] == "INDETERMINADO"
    # Sin significacion no hay SI, por grande que sea la mediana.
    assert iea.verdict_c1(0.40, 0.20)["verdict"] == "NO"
    assert iea.verdict_c1(None, 0.01)["verdict"] == "SIN_DATOS"


# --------------------------------------------------------------------------
# Criterio 2: supervivencia de la ganancia
# --------------------------------------------------------------------------


def test_c2_sobrevive_si_conserva_dos_tercios():
    out = iea.verdict_c2(0.0400, 0.0522, 0.001, 120)
    assert out["verdict"] == "SI"
    assert out["ratio"] == pytest.approx(0.0400 / 0.0522)


def test_c2_es_eco_si_se_queda_en_un_tercio_o_pierde_la_significacion():
    assert iea.verdict_c2(0.0150, 0.0522, 0.001, 120)["verdict"] == "NO"
    assert iea.verdict_c2(0.0400, 0.0522, 0.30, 120)["verdict"] == "NO"


def test_c2_zona_indeterminada_entre_un_tercio_y_dos_tercios():
    assert iea.verdict_c2(0.0261, 0.0522, 0.001, 120)["verdict"] == "INDETERMINADO"


def test_c2_no_evaluable_si_la_lista_queda_demasiado_corta():
    out = iea.verdict_c2(0.0400, 0.0522, 0.001, 10)
    assert out["verdict"] == "NO_EVALUABLE"
    assert "10.0" in out["motivo"]


def test_c2_no_juzga_una_ganancia_original_no_positiva():
    assert iea.verdict_c2(0.01, 0.0, 0.001, 120)["verdict"] == "SIN_DATOS"


# --------------------------------------------------------------------------
# Criterios 4 y 5
# --------------------------------------------------------------------------


def test_c4_umbrales_de_la_precision_de_inversiones():
    assert iea.verdict_c4(0.73, 0.01)["verdict"] == "SI"
    assert iea.verdict_c4(iea.C4_SI, 0.01)["verdict"] == "SI"
    assert iea.verdict_c4(0.52, 0.01)["verdict"] == "NO"
    assert iea.verdict_c4(0.60, 0.01)["verdict"] == "INDETERMINADO"
    assert iea.verdict_c4(0.73, 0.20)["verdict"] == "NO"


def test_c5_lista_suficiente():
    assert iea.verdict_c5(45)["verdict"] == "SI"
    assert iea.verdict_c5(iea.C5_MIN)["verdict"] == "SI"
    assert iea.verdict_c5(20)["verdict"] == "INDETERMINADO"
    assert iea.verdict_c5(10)["verdict"] == "NO"
    assert iea.verdict_c5(None)["verdict"] == "SIN_DATOS"


# --------------------------------------------------------------------------
# Criterio 3 y veredicto conjunto
# --------------------------------------------------------------------------


def test_c3_exige_tres_de_cuatro_dominios_del_mismo_lado():
    assert iea.verdict_c3({"k562": "SI", "hepg2": "SI", "rpe1": "SI", "tahoe": "NO"})["verdict"] == "SI"
    assert iea.verdict_c3({"k562": "SI", "hepg2": "SI", "rpe1": "NO", "tahoe": "NO"})["verdict"] == "NO"
    # Los INDETERMINADO no cuentan como lado.
    assert iea.verdict_c3({"k562": "SI", "hepg2": "SI", "rpe1": "INDETERMINADO"})["verdict"] == "NO"
    assert iea.verdict_c3({"k562": "SI"})["verdict"] == "SIN_DATOS"


def test_veredicto_conjunto_tal_como_quedo_escrito():
    assert iea.overall_verdict("NO", "SI") == "CONSENSO_INDEPENDIENTE"
    assert iea.overall_verdict("NO", "NO") == "CONSENSO_INDEPENDIENTE"
    assert iea.overall_verdict("SI", "NO") == "CONSENSO_ES_ECO"
    assert iea.overall_verdict("SI", "SI") == "CONSENSO_PARCIALMENTE_ECO"
    assert iea.overall_verdict("INDETERMINADO", "NO_EVALUABLE") == "CONSENSO_PARCIALMENTE_ECO"
    assert iea.overall_verdict("SIN_DATOS", "SIN_DATOS") == "INDETERMINADO"


# --------------------------------------------------------------------------
# Higiene de precisiones (RISK §5.1)
# --------------------------------------------------------------------------


def test_el_veredicto_se_niega_a_mezclar_precisiones(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    crit = {"c2_supervivencia": {"verdict": "SI"}}
    a.write_text(json.dumps({"dataset": "k562", "precision": "bf16", "criterios": crit, "veredicto": "X"}))
    b.write_text(json.dumps({"dataset": "tahoe", "precision": "nf4", "criterios": crit, "veredicto": "X"}))
    args = iea._build_parser().parse_args(
        ["veredicto", "--informe", str(a), str(b), "--out", str(tmp_path / "out.json")]
    )
    assert iea.run_verdict(args) == iea.EXIT_FAIL
    assert not (tmp_path / "out.json").exists()
