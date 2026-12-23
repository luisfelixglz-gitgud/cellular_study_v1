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

import itertools
import json
import math

import numpy as np
import pytest

from scripts import invariant_echo_audit as iea

# --------------------------------------------------------------------------
# Constantes prerregistradas: moverlas es romper el prerregistro
# --------------------------------------------------------------------------


def test_constantes_prerregistradas_no_se_mueven():
    assert iea.F_INV == 0.90
    assert iea.TOP_INV == 1000
    assert iea.P_BRAZO_POR_K == (0.0, 0.0, 0.0, 0.4, 0.8, 1.0, 1.0)
    assert not hasattr(iea, "C1_SI") and not hasattr(iea, "C1_NO")
    assert iea.N_PERM == 200
    assert iea.SEED_PERM == 20261222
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


def test_c1_no_emite_veredicto_y_no_tiene_umbrales():
    """§32.5: suspendido como puerta; publica el numero, no una decision."""
    for med, q in ((0.20, 0.01), (0.02, 0.01), (0.40, 0.20), (None, 0.01), (0.06, None)):
        salida = iea.verdict_c1(med, q)
        assert salida["verdict"] == "DESCRIPTIVO"
        assert "suspendido" in salida["nota"]


def test_el_techo_del_criterio_1_es_combinatorio_no_empirico():
    """Los repartos de 6 replicas en 3 celulas x 2, contados por los dos caminos.

    El nulo permuta ETIQUETAS de celula, que son distinguibles, asi que el numero
    que le corresponde es 6!/(2!2!2!) = 90. Las 15 son las particiones en tres
    parejas sin etiquetar (90/3!). Las probabilidades coinciden porque etiquetar
    no cambia si un gen cubre las tres celulas: aqui se comprueban las dos.

    Es la razon POR LA QUE se suspende el criterio 1, y sustituye al barrido de
    `calibracion` como justificacion: con el generador i.i.d. el valor observado
    es un sorteo del propio nulo, asi que ese barrido no podia probar nada.
    """
    repartos = set()
    for a in itertools.combinations(range(6), 2):
        resto = [r for r in range(6) if r not in a]
        for b in itertools.combinations(resto, 2):
            c = tuple(r for r in resto if r not in b)
            repartos.add(tuple(sorted([a, b, tuple(sorted(c))])))
    assert len(repartos) == 15  # particiones SIN etiquetar
    etiquetados = [rep for part in repartos for rep in itertools.permutations(part)]
    assert len(etiquetados) == 90  # 15 * 3!, que es 6!/(2!*2!*2!)
    assert len(etiquetados) == math.factorial(6) // (2**3)
    for conjunto in (repartos, etiquetados):
        for k, esperada in enumerate(iea.P_BRAZO_POR_K):
            presentes = set(range(k))
            enteras = sum(1 for rep in conjunto if all(any(r in presentes for r in par) for par in rep))
            assert enteras / len(conjunto) == pytest.approx(esperada), (k, len(conjunto))
    # Y sin enumerar: C(6,3)=20, de las que 2*2*2=8 tocan las tres parejas.
    assert 8 / math.comb(6, 3) == pytest.approx(iea.P_BRAZO_POR_K[3])
    assert (math.comb(6, 4) - 3) / math.comb(6, 4) == pytest.approx(iea.P_BRAZO_POR_K[4])
    # k >= 5 => el gen esta en el brazo bajo TODAS las permutaciones => exceso 0.
    assert iea.P_BRAZO_POR_K[5] == 1.0 and iea.P_BRAZO_POR_K[6] == 1.0


# --------------------------------------------------------------------------
# Criterio 2: supervivencia de la ganancia
# --------------------------------------------------------------------------


def test_c2_sobrevive_si_conserva_dos_tercios():
    out = iea.verdict_c2(0.0400, 0.0522, 0.001, 120)
    assert out["verdict"] == "SI"
    assert out["ratio"] == pytest.approx(0.0400 / 0.0522)


def test_c2_es_eco_solo_si_el_cociente_se_queda_en_un_tercio():
    """§32.7: la falta de significacion ya NO es prueba de eco."""
    assert iea.verdict_c2(0.0150, 0.0522, 0.001, 120)["verdict"] == "NO"
    # Sobrevive en tamano pero deja de ser significativa: INDETERMINADO, no eco.
    assert iea.verdict_c2(0.0400, 0.0522, 0.30, 120)["verdict"] == "INDETERMINADO"


def test_c2_no_puede_decir_eco_con_el_conjunto_invariante_VACIO():
    """El defecto que se vio en RPE1: quitar cero genes no cambia nada.

    Con `|INV| = 0` la ganancia es identica (cociente 1.000). Antes salia NO
    porque la mitad no tenia potencia, y un eco que no mueve la ganancia es
    logicamente imposible. Ahora sale SI si hay significacion e INDETERMINADO si
    no la hay, pero NUNCA NO.
    """
    for q in (0.001, 0.049, 0.051, 0.30, 1.0):
        out = iea.verdict_c2(0.0862, 0.0862, q, 200)
        assert out["ratio"] == pytest.approx(1.0)
        assert out["verdict"] != "NO", q


def test_c2_no_puede_decir_eco_si_excluir_inv_SUBE_la_ganancia():
    """El defecto que se vio en HepG2: la ganancia sube y salia `es eco`."""
    assert iea.verdict_c2(0.0939, 0.0897, 0.30, 200)["verdict"] != "NO"
    assert iea.verdict_c2(0.0064, 0.0059, 0.30, 200)["verdict"] != "NO"


def test_c2_sin_datos_si_la_ganancia_original_no_se_distingue_de_cero():
    """Puerta de admision: sin ganancia que defender no se juzga si sobrevive."""
    out = iea.verdict_c2(0.0059, 0.0059, 0.001, 200, p_gain_original=0.42)
    assert out["verdict"] == "SIN_DATOS"
    assert "no se distingue de cero" in out["motivo"]
    # Y con la original significativa, la puerta no estorba.
    assert iea.verdict_c2(0.0400, 0.0522, 0.001, 120, p_gain_original=0.002)["verdict"] == "SI"


def test_el_arreglo_del_criterio_2_no_puede_fabricar_un_SI():
    """Garantia que se prometio al propietario antes de tocar el arnes.

    El listón del SI no se movio: sigue exigiendo cociente >= 2/3 Y `q < ALFA`.
    Asi que el cambio solo puede convertir un NO en INDETERMINADO o SIN_DATOS,
    nunca crear un SI que antes no estuviera.
    """
    for ratio in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2):
        for q in (0.001, 0.04, 0.051, 0.5):
            gain = 0.05
            out = iea.verdict_c2(gain * ratio, gain, q, 200)
            if out["verdict"] == "SI":
                assert out["ratio"] >= iea.C2_FRAC_SI - 1e-9 and q < iea.ALFA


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
    # Con menos de tres dominios es SIN_DATOS, nunca NO: decir "lados mezclados"
    # teniendo dos dominios seria llamar resultado a no tener datos.
    assert iea.verdict_c3({"k562": "SI", "hepg2": "SI", "rpe1": "INDETERMINADO"})["verdict"] == "SIN_DATOS"
    assert iea.verdict_c3({"k562": "SI", "hepg2": "SI"})["verdict"] == "SIN_DATOS"
    assert iea.verdict_c3({"k562": "SI"})["verdict"] == "SIN_DATOS"


def test_veredicto_descansa_en_el_criterio_2_y_no_en_el_1():
    """§32.5: el criterio 1 quedo SUSPENDIDO como puerta, medido en `calibracion`."""
    for c1 in ("SI", "NO", "INDETERMINADO", "SIN_DATOS"):
        assert iea.overall_verdict(c1, "SI") == "CONSENSO_INDEPENDIENTE"
        assert iea.overall_verdict(c1, "NO") == "CONSENSO_ES_ECO"
        assert iea.overall_verdict(c1, "INDETERMINADO") == "CONSENSO_PARCIALMENTE_ECO"
        assert iea.overall_verdict(c1, "SIN_DATOS") == "INDETERMINADO"


def test_lista_corta_no_se_lee_como_exculpacion():
    # La evidencia mas fuerte de eco es la que acorta la lista, asi que
    # NO_EVALUABLE manda sobre todo lo demas y nunca sale PARCIALMENTE.
    for c1 in ("SI", "NO", "INDETERMINADO", "SIN_DATOS"):
        assert iea.overall_verdict(c1, "NO_EVALUABLE") == "INDETERMINADO_LISTA_CORTA"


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


# --------------------------------------------------------------------------
# Brazo de consenso y nulo de permutacion (enmienda §32.5)
# --------------------------------------------------------------------------


def test_arm_consenso_exige_una_replica_de_cada_celula():
    reps = [
        (0, frozenset({"A", "B"})),
        (0, frozenset({"A"})),
        (1, frozenset({"A", "C"})),
        (2, frozenset({"A", "B"})),
    ]
    # A esta en las tres celulas; B falta en la 1; C solo en la 1.
    assert iea.arm_consenso(reps, [0, 1, 2]) == ["A"]


def test_arm_consenso_vacio_si_falta_una_celula_entera():
    reps = [(0, frozenset({"A"})), (1, frozenset({"A"}))]
    assert iea.arm_consenso(reps, [0, 1, 2]) == []


def test_perm_null_es_determinista_para_la_misma_diana():
    reps = [(c, frozenset({f"G{i}", "INV1"})) for i, c in enumerate([0, 0, 1, 1, 2, 2])]
    a = iea.perm_null_frac_inv(reps, [0, 1, 2], {"INV1"}, n_perm=25, target="T1")
    b = iea.perm_null_frac_inv(reps, [0, 1, 2], {"INV1"}, n_perm=25, target="T1")
    assert a == b
    # Y distinta diana, distinta semilla efectiva: no se reutiliza el mismo sorteo.
    c = iea.perm_null_frac_inv(reps, [0, 1, 2], {"INV1"}, n_perm=25, target="T2")
    assert c["n_perm_utiles"] == 25


def test_perm_null_no_puede_mover_un_gen_que_esta_en_todas_las_replicas():
    """El hallazgo que SUSPENDIO el criterio 1, congelado como test.

    Un gen invariante aparece en todas las replicas, asi que ninguna permutacion
    de etiquetas lo saca del brazo de consenso: observado y nulo coinciden y el
    exceso es 0 aunque el eco sea real. Por eso el criterio 1 no es puerta.
    """
    reps = [(c, frozenset({f"G{i}", "INV1"})) for i, c in enumerate([0, 0, 1, 1, 2, 2])]
    inv = {"INV1"}
    obs = iea.frac_in(iea.arm_consenso(reps, [0, 1, 2]), inv)
    nulo = iea.perm_null_frac_inv(reps, [0, 1, 2], inv, n_perm=50, target="T1")
    assert obs == pytest.approx(1.0)
    assert nulo["median"] == pytest.approx(1.0)
    assert obs - nulo["median"] == pytest.approx(0.0)


def test_perm_null_conserva_el_numero_de_replicas_de_cada_celula():
    reps = [(0, frozenset({"A"})), (0, frozenset({"B"})), (1, frozenset({"A"})), (2, frozenset({"A"}))]
    # Con 4 replicas y etiquetas [0,0,1,2], cualquier permutacion deja una celula
    # con dos replicas y dos celulas con una: el nulo no inventa cobertura.
    out = iea.perm_null_frac_inv(reps, [0, 1, 2], {"A"}, n_perm=30, target="T")
    # Las permutaciones que dejan el brazo vacio no tienen fraccion que medir y
    # se descartan; el informe lleva el conteo, porque sesga el nulo hacia arriba.
    assert 0 < out["n_perm_utiles"] <= 30
    assert out["n_perm_utiles"] + out["n_perm_vacias"] == 30


# --------------------------------------------------------------------------
# Precision de inversiones agrupada (limitacion 8, declarada)
# --------------------------------------------------------------------------


def test_pooled_flip_pesa_por_inversiones_y_la_mediana_no():
    filas = [
        {"flip_precision_c3_sin_inv": 1.0, "n_flips_c3_sin_inv": 2},
        {"flip_precision_c3_sin_inv": 0.5, "n_flips_c3_sin_inv": 40},
    ]
    # Mediana por diana = 0.75; agrupada = (2 + 20) / 42.
    assert iea._pooled_flip(filas, "c3_sin_inv") == pytest.approx(22 / 42)
    assert iea._pooled_flip([], "c3_sin_inv") is None


# --------------------------------------------------------------------------
# Calibracion sintetica: el nulo puro no debe dar exceso
# --------------------------------------------------------------------------


def test_escenario_sintetico_nulo_puro_no_genera_exceso():
    signos, replicas, _plantados = iea.escenario_sintetico(
        n_genes=600, n_targets=12, largo=120, eco=0, forma="zipf", semilla=7
    )
    mitad_a, mitad_b = iea.split_halves(sorted(signos))
    inv = set(iea.invariant_set(signos, mitad_a)["umbral"])
    excesos = []
    for target in mitad_b:
        brazo = iea.arm_consenso(replicas[target], [0, 1, 2])
        f = iea.frac_in(brazo, inv)
        nulo = iea.perm_null_frac_inv(replicas[target], [0, 1, 2], inv, n_perm=40, target=target)
        if f is not None and nulo["median"] is not None:
            excesos.append(f - nulo["median"])
    assert excesos, "el escenario sintetico no produjo ninguna diana puntuable"
    assert abs(float(np.median(excesos))) < 0.05


def test_un_dominio_con_demasiadas_dianas_cortas_no_se_juzga():
    """§32.5: regla por dominio, declarada antes de correr (Tahoe es el candidato)."""
    assert iea.C5_FRAC_DOMINIO == pytest.approx(1 / 3)
    # Mediana holgada, pero la mitad de las dianas por debajo del minimo.
    out = iea.verdict_c2(0.04, 0.0522, 0.001, 120, frac_dianas_bajo_minimo=0.5)
    assert out["verdict"] == "NO_EVALUABLE"
    assert "50.0%" in out["motivo"]
    # Justo en el umbral declarado no salta: la regla es "mas de un tercio".
    assert iea.verdict_c2(0.04, 0.0522, 0.001, 120, frac_dianas_bajo_minimo=1 / 3)["verdict"] == "SI"
    assert iea.verdict_c5(120, frac_dianas_bajo_minimo=0.5)["verdict"] == "NO"
