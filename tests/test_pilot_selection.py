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
