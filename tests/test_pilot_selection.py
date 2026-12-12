"""Seleccion del piloto: criterio declarado, sin mirar predicciones."""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "select_pilot_targets", REPO_ROOT / "scripts" / "select_pilot_targets.py"
)
spt = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = spt  # dataclass resuelve anotaciones contra sys.modules
_spec.loader.exec_module(spt)


def _expr(n: int, start: float = 1.0) -> dict[str, float]:
    return {f"G{i}": start + i for i in range(n)}


def test_quita_las_dianas_no_expresadas_en_el_control():
    """Silenciar un gen que la celula no expresa no puede dar respuesta: medir
    ahi la recuperacion mediria ruido, no capacidad del modelo."""
    expr = {"MYC": 5.0, "TP53": 2.0, "MUDO": 0.0, "OTRO": 3.0}
    pilot = spt.select_pilot(["MYC", "TP53", "MUDO", "OTRO"], expr, 3)
    assert "MUDO" not in pilot.targets
    assert pilot.dropped_not_expressed == ("MUDO",)
    assert pilot.n_available == 3


def test_una_diana_sin_dato_de_expresion_no_se_asume_expresada():
    """Suponerla expresada seria inventar el dato que decide si entra."""
    pilot = spt.select_pilot(["MYC", "SINDATO"], {"MYC": 4.0}, 2)
    assert pilot.missing_expression == ("SINDATO",)
    assert pilot.targets == ("MYC",)


def test_la_seleccion_es_reproducible_y_no_depende_del_orden_del_fichero():
    """Con `hash()` de str, que esta aleatorizado por proceso, el piloto saldria
    distinto en cada maquina."""
    expr = _expr(30)
    a = spt.select_pilot([f"G{i}" for i in range(30)], expr, 9)
    b = spt.select_pilot([f"G{i}" for i in reversed(range(30))], expr, 9)
    assert a.targets == b.targets
    assert len(a.targets) == 9


def test_toma_de_los_tres_estratos_y_no_solo_de_los_mas_expresados():
    """Los genes muy expresados son los mas faciles: un piloto concentrado ahi
    daria un numero optimista."""
    expr = _expr(30)
    pilot = spt.select_pilot(list(expr), expr, 9)
    assert pilot.strata_taken == (3, 3, 3)
    valores = sorted(expr[t] for t in pilot.targets)
    assert valores[0] < 11.0 and valores[-1] > 20.0


def test_pedir_mas_de_las_disponibles_devuelve_todas_sin_fallar():
    expr = _expr(5)
    pilot = spt.select_pilot(list(expr), expr, 50)
    assert len(pilot.targets) == 5
    assert pilot.n_requested == 50 and pilot.n_available == 5


def test_un_estrato_corto_no_roba_cuota_al_resto():
    expr = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    pilot = spt.select_pilot(list(expr), expr, 4)
    assert len(pilot.targets) == 4


def test_sin_dianas_expresadas_el_piloto_queda_vacio_y_lo_dice():
    pilot = spt.select_pilot(["A", "B"], {"A": 0.0, "B": 0.0}, 2)
    assert pilot.targets == ()
    assert pilot.n_available == 0
    assert set(pilot.dropped_not_expressed) == {"A", "B"}


def test_n_invalido_falla_ruidoso():
    with pytest.raises(ValueError, match="n debe ser"):
        spt.select_pilot(["A"], {"A": 1.0}, 0)


def test_lee_el_json_del_conjunto_retenido_y_escribe_la_eleccion(tmp_path):
    holdout = tmp_path / "h.json"
    holdout.write_text(json.dumps({"usable": [f"G{i}" for i in range(12)]}), encoding="utf-8")
    expression = tmp_path / "e.tsv"
    expression.write_text("\n".join(f"G{i}\t{1.0 + i}" for i in range(12)), encoding="utf-8")
    out = tmp_path / "p.json"
    rc = spt.main(["--holdout", str(holdout), "--n", "6", "--expression", str(expression), "--out", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["targets"]) == 6
    assert data["n_requested"] == 6
    assert "ninguna prediccion intervino" in data["note"]


def test_el_umbral_de_expresion_queda_registrado_en_la_eleccion():
    """Cambiarlo cambia el conjunto del piloto, asi que tiene que verse."""
    expr = _expr(12)
    pilot = spt.select_pilot(list(expr), expr, 6, min_expression=6.0)
    assert pilot.min_expression == 6.0
    assert all(expr[t] > 6.0 for t in pilot.targets)


# ------------------------------------------- dropout: el fallo medido el 2026-12-12
def test_la_agregacion_da_media_y_tasa_de_deteccion():
    genes = ["MYC", "CTBP2", "AUSENTE"]
    cells = [
        {"expression": [2.0, 0.0, 0.0]},
        {"expression": [3.0, 4.0, 0.0]},
    ]
    mean, detected, n = spt.aggregate_control_cells(genes, cells)
    assert n == 2
    assert mean["MYC"] == pytest.approx(2.5)
    assert detected["CTBP2"] == pytest.approx(0.5)
    assert detected["AUSENTE"] == 0.0


def test_un_gen_con_cero_en_una_celula_pero_detectado_en_otra_no_se_descarta():
    """El fallo real: con `cells[0]` sueltas se tiraban 22 de 96 dianas, entre
    ellas genes ubicuos (CTBP2, PIAS1, MED23, ADNP). En scRNA-seq de una celula
    un gen de expresion media sale 0 por dropout."""
    expression = {"MYC": 5.0, "CTBP2": 2.0, "AUSENTE": 0.0}
    detection = {"MYC": 1.0, "CTBP2": 0.4, "AUSENTE": 0.0}
    p = spt.select_pilot(["MYC", "CTBP2", "AUSENTE"], expression, 2, detection=detection)
    assert set(p.targets) == {"MYC", "CTBP2"}
    assert p.dropped_not_expressed == ("AUSENTE",)
    assert p.filter_basis == "detection_rate"


def test_sin_tasa_de_deteccion_se_cae_al_valor_de_expresion():
    p = spt.select_pilot(["MYC", "AUSENTE"], {"MYC": 5.0, "AUSENTE": 0.0}, 1)
    assert p.targets == ("MYC",) and p.filter_basis == "expression"


def test_una_diana_sin_tasa_de_deteccion_se_aparta_en_vez_de_asumirse_expresada():
    p = spt.select_pilot(["MYC", "RARO"], {"MYC": 5.0, "RARO": 3.0}, 2, detection={"MYC": 1.0})
    assert p.missing_expression == ("RARO",) and p.targets == ("MYC",)


def test_la_agregacion_falla_si_el_numero_de_genes_no_cuadra():
    with pytest.raises(ValueError):
        spt.aggregate_control_cells(["MYC", "TP53"], [{"expression": [1.0]}])
