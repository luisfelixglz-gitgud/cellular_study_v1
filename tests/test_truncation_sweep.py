"""Protocolo de RISK seccion 6: particion, truncado y convenciones de rango.

No se prueba el barrido entero (necesita decoder y h5ad): se prueban las piezas
que podrian sesgar el resultado si estuvieran mal.
"""

from __future__ import annotations

import numpy as np
import pytest

from biolab import rank_convention as rc
from scripts import truncation_sweep as ts
from scripts.truncation_sweep import MIN_POR_MITAD, TOPES, mitad, truncar

# ------------------------------------------------------ convenciones de rango


def test_la_convencion_actual_empieza_en_cero_y_reinicia():
    """Lo que hace el codigo hoy, y que se aparta del informe por dos sitios."""
    up, down = rc.ranks(["A", "B"], ["C", "D"], "cero_por_lista")
    assert up == [0.0, 1.0]
    assert down == [0.0, 1.0]


def test_uno_por_lista_arranca_en_uno():
    up, down = rc.ranks(["A", "B"], ["C"], "uno_por_lista")
    assert up == [1.0, 2.0]
    assert down == [1.0]


def test_uno_global_continua_la_numeracion():
    """La lectura literal de "the residual response sequence": UNA secuencia."""
    up, down = rc.ranks(["A", "B"], ["C", "D"], "uno_global")
    assert up == [1.0, 2.0]
    assert down == [3.0, 4.0]


def test_ninguna_convencion_del_informe_empieza_en_cero():
    """`r_g in {1, 2, ...}` [paper M.1.3]."""
    for conv in ("uno_por_lista", "uno_global"):
        up, down = rc.ranks(["A"], ["B"], conv)
        assert min(up + down) >= 1.0


def test_convencion_desconocida_falla_ruidoso():
    with pytest.raises(ValueError, match="desconocida"):
        rc.ranks(["A"], ["B"], "la_que_me_convenga")


def test_listas_vacias():
    assert rc.ranks([], [], "uno_global") == ([], [])


def test_la_actual_esta_declarada_y_es_una_de_las_tres():
    assert rc.CONVENCION_ACTUAL in rc.CONVENCIONES
    assert len(rc.CONVENCIONES) == 3


# ------------------------------------------------------------------ truncado


def test_truncar_cuenta_sobre_la_secuencia_completa():
    """El tope es de la secuencia up + down, no de cada lista por separado."""
    up, down = truncar(["A", "B", "C"], ["D", "E"], 4)
    assert up == ["A", "B", "C"]
    assert down == ["D"]


def test_truncar_cuando_up_ya_supera_el_tope_deja_down_vacio():
    up, down = truncar(["A", "B", "C"], ["D"], 2)
    assert up == ["A", "B"]
    assert down == []


def test_truncar_conserva_el_orden_porque_la_posicion_es_el_rango():
    up, _ = truncar(["Z", "A", "M"], [], 2)
    assert up == ["Z", "A"]


def test_truncar_none_no_trunca():
    assert truncar(["A"], ["B"], None) == (["A"], ["B"])


def test_truncar_no_muta_las_listas_de_entrada():
    up_in, down_in = ["A", "B"], ["C"]
    truncar(up_in, down_in, 1)
    assert up_in == ["A", "B"] and down_in == ["C"]


def test_los_topes_son_los_prerregistrados():
    """Moverlos despues de ver numeros es elegir el resultado (RISK 6.4)."""
    assert TOPES == (50, 100, 200, 400, None)


# ----------------------------------------------------------------- particion


def test_la_particion_es_determinista():
    assert mitad("PGAM1") == mitad("PGAM1")


def test_la_particion_solo_da_las_dos_mitades():
    for t in ("PGAM1", "MED19", "TAF11", "CYCS", "ADNP", "CREM"):
        assert mitad(t) in ("exploracion", "confirmacion")


def test_la_particion_no_es_alfabetica():
    """Si lo fuera, correlacionaria con cualquier cosa ordenada por nombre."""
    nombres = [f"GEN{i:03d}" for i in range(40)]
    mitades = [mitad(n) for n in nombres]
    # con 40 nombres consecutivos, una particion alfabetica daria bloques
    cambios = sum(1 for a, b in zip(mitades[:-1], mitades[1:], strict=True) if a != b)
    assert cambios > 5


def test_las_dos_mitades_salen_pobladas_con_las_25_dianas_reales():
    """Las del lote efecto25. Si una mitad saliera vacia, el protocolo no aplica."""
    reales = [
        "MED19", "MED23", "CTNNB1", "ARID3A", "HMGCS1", "MLLT1", "CDC25B", "ZBTB39", "INO80B",
        "SLC5A6", "EP300", "RNF40", "EPHX1", "ATF4", "NDUFC2", "TAF11", "NDUFB9", "NCKAP1",
        "PGAM1", "SETDB1", "UGDH", "CYCS", "THAP11", "ADNP", "CREM",
    ]  # fmt: skip
    mitades = [mitad(t) for t in reales]
    n_expl = mitades.count("exploracion")
    assert MIN_POR_MITAD <= n_expl <= len(reales) - MIN_POR_MITAD


def test_la_particion_distingue_mayusculas_y_por_eso_el_script_normaliza():
    """`sha256` de "PGAM1" y de "pgam1" no tienen por que caer en la misma mitad.
    El script siempre pasa el nombre ya en mayusculas; este test fija esa
    dependencia para que nadie quite el `.upper()` pensando que da igual."""
    distintas = [t for t in ("PGAM1", "MED19", "CYCS", "ATF4") if mitad(t) != mitad(t.lower())]
    assert distintas, "si ninguna cambiara, el .upper() del script seria irrelevante"


# --- control por replica (lotes con varias celulas) ---------------------------


class _Ctrl:
    def __init__(self, genes, ctrl_expr):
        self.genes = tuple(genes)
        self.ctrl_expr = np.array(ctrl_expr, dtype=float)
        self.baseline = np.array(ctrl_expr, dtype=float)


def _replica(celda, usable=True, texto="+A -B"):
    r = {"stats": {"usable": usable}, "text": texto}
    if celda is not None:
        r["cell_idx"] = celda
    return r


def test_celda_de_usa_el_defecto_en_lotes_viejos_sin_cell_idx():
    assert ts.celda_de(_replica(None), defecto=0) == 0
    assert ts.celda_de(_replica(None), defecto=4) == 4
    assert ts.celda_de(_replica(2), defecto=0) == 2


def test_celdas_del_lote_ignora_las_replicas_no_aprovechables():
    data = {"replicates": [_replica(0), _replica(1), _replica(2, usable=False)]}
    assert ts.celdas_del_lote([data], 0) == (0, 1)


def test_celdas_del_lote_sin_replicas_cae_al_defecto():
    assert ts.celdas_del_lote([{"replicates": []}], 3) == (3,)


def test_cargar_controles_exige_la_misma_lista_de_genes():
    def cargador(dataset, c, controls, mean_deltas):
        return _Ctrl(["A", "B"] if c == 0 else ["A", "C"], [1.0, 2.0])

    with pytest.raises(ValueError, match="misma lista de genes"):
        ts.cargar_controles("k562", (0, 1), None, None, cargador=cargador)


def test_shift_medio_con_una_sola_celula_devuelve_su_vector():
    shifts = {0: np.array([1.0, 2.0]), 1: np.array([5.0, 6.0])}
    listas = [(0, ["A"], []), (0, ["B"], [])]
    assert ts.shift_medio(listas, shifts).tolist() == [1.0, 2.0]


def test_shift_medio_promedia_sobre_las_replicas_no_sobre_las_celulas():
    shifts = {0: np.array([0.0]), 1: np.array([3.0])}
    listas = [(0, ["A"], []), (0, ["A"], []), (1, ["A"], [])]
    assert ts.shift_medio(listas, shifts).tolist() == [1.0]


def test_listas_de_devuelve_la_celula_de_cada_replica():
    data = {"replicates": [_replica(1, texto="+A"), _replica(2, texto="-B"), _replica(0, usable=False)]}
    salida = ts.listas_de(data, {"A": 0, "B": 1}, 0)
    assert [c for c, _, _ in salida] == [1, 2]
