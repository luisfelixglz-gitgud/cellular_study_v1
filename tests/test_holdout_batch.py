"""Reanudado y fragmentacion del lote retenido (scripts/generate_holdout_batch.py).

Sin GPU ni red: solo las funciones puras que deciden QUE se genera. Lo que
genera de verdad vive en calibrate_precision.generate, que ya tiene sus tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from biolab.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "generate_holdout_batch", REPO_ROOT / "scripts" / "generate_holdout_batch.py"
)
ghb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ghb
_spec.loader.exec_module(ghb)

CONTRACT = {"model_id": "google/cellgemma-e4b", "dataset": "k562", "temperature": 0.7, "max_new_tokens": 8192}


def row(seed: int, usable: bool) -> dict:
    return {"seed": seed, "stats": {"usable": usable, "n_genes_prefix": 300 if usable else 20}}


# ------------------------------------------------------------------ entradas
def test_lee_el_campo_usable_del_conjunto_retenido(tmp_path):
    p = tmp_path / "k562_holdout_targets.json"
    p.write_text(json.dumps({"dataset": "k562", "usable": ["myc", "TP53"], "missing_from_kg": ["X"]}), encoding="utf-8")
    assert ghb.read_targets(p) == ["MYC", "TP53"]


def test_un_txt_con_un_gen_por_linea_tambien_vale(tmp_path):
    p = tmp_path / "lista.txt"
    p.write_text("# cabecera\nmyc\n\n TP53 \n", encoding="utf-8")
    assert ghb.read_targets(p) == ["MYC", "TP53"]


def test_un_json_sin_usable_ni_targets_falla_en_vez_de_devolver_vacio(tmp_path):
    p = tmp_path / "otro.json"
    p.write_text(json.dumps({"n_declared": 100}), encoding="utf-8")
    with pytest.raises(ValueError):
        ghb.read_targets(p)


# -------------------------------------------------------------- fragmentacion
def test_los_fragmentos_son_disjuntos_y_cubren_el_conjunto_entero():
    targets = [f"G{i}" for i in range(96)]
    a, b = ghb.shard(targets, 0, 2), ghb.shard(targets, 1, 2)
    assert set(a) & set(b) == set()
    assert sorted(a + b) == sorted(targets)


def test_el_fragmento_es_round_robin_no_un_bloque():
    """Un bloque dejaria a una maquina con un extremo de la estratificacion por
    expresion; el round-robin hace que los dos fragmentos la recorran entera."""
    assert ghb.shard(["A", "B", "C", "D", "E"], 0, 2) == ["A", "C", "E"]


def test_un_fragmento_fuera_de_rango_falla():
    with pytest.raises(ValueError):
        ghb.shard(["A"], 2, 2)


# ------------------------------------------------------------------ reanudado
def test_sin_fichero_se_generan_todas_las_tentativas():
    r = ghb.plan_target(None, precision="nf4", min_usable=5, max_attempts=12, contract=CONTRACT)
    assert not r.done and r.seeds == tuple(range(12))


def test_una_diana_ya_completa_no_se_vuelve_a_generar():
    existing = {"precision": "nf4", "contract": CONTRACT, "replicates": [row(i, True) for i in range(5)]}
    r = ghb.plan_target(existing, precision="nf4", min_usable=5, max_attempts=12, contract=CONTRACT)
    assert r.done and r.n_usable == 5 and r.seeds == ()


def test_se_continua_en_la_semilla_siguiente_a_la_mayor_vista():
    """Reutilizar una semilla daria la MISMA replica: no aporta informacion y
    falsearia la cuenta de aprovechables."""
    existing = {
        "precision": "nf4",
        "contract": CONTRACT,
        "replicates": [row(0, True), row(1, False), row(2, True)],
    }
    r = ghb.plan_target(existing, precision="nf4", min_usable=5, max_attempts=12, contract=CONTRACT)
    assert r.n_usable == 2
    assert r.seeds[0] == 3
    assert len(r.seeds) == 12 - 3  # las tentativas gastadas no se recuperan


def test_no_se_mezclan_precisiones_dentro_de_una_diana():
    """La equivalencia NF4/bf16 no esta probada (RISK 4m): mezclarlas dentro de
    una diana romperia el emparejamiento sin que se vea en el agregado."""
    existing = {"precision": "bf16", "contract": CONTRACT, "replicates": [row(0, True)]}
    r = ghb.plan_target(existing, precision="nf4", min_usable=5, max_attempts=12, contract=CONTRACT)
    assert not r.done and r.skip_reason is not None and "bf16" in r.skip_reason


def test_un_contrato_distinto_tambien_se_salta_con_aviso():
    existing = {
        "precision": "nf4",
        "contract": {**CONTRACT, "max_new_tokens": 1024},
        "replicates": [row(0, True)],
    }
    r = ghb.plan_target(existing, precision="nf4", min_usable=5, max_attempts=12, contract=CONTRACT)
    assert r.skip_reason is not None and "max_new_tokens" in r.skip_reason


def test_agotadas_las_tentativas_se_avisa_en_vez_de_seguir_generando():
    existing = {"precision": "nf4", "contract": CONTRACT, "replicates": [row(i, i < 2) for i in range(6)]}
    r = ghb.plan_target(existing, precision="nf4", min_usable=5, max_attempts=6, contract=CONTRACT)
    assert not r.done and r.seeds == () and "agotadas" in r.skip_reason


def test_una_replica_sin_stats_no_cuenta_como_aprovechable():
    """Igual que count_usable: sin stats no se sabe si sirve, y suponer que si
    seria admitir una fila a ciegas."""
    assert ghb.n_usable_rows([{"seed": 0}, row(1, True)]) == 1


# -------------------------------------------------------------------- escritura
def test_la_escritura_es_atomica_y_no_deja_temporales(tmp_path):
    p = tmp_path / "sub" / "MYC.json"
    ghb.write_atomic(p, {"target": "MYC"})
    assert json.loads(p.read_text(encoding="utf-8"))["target"] == "MYC"
    assert list(tmp_path.rglob("*.tmp")) == []


def test_un_json_roto_se_trata_como_ausente(tmp_path):
    p = tmp_path / "MYC.json"
    p.write_text("{roto", encoding="utf-8")
    assert ghb.read_existing(p) is None


def test_el_payload_marca_complete_solo_al_llegar_al_minimo():
    assert ghb.payload("MYC", "nf4", CONTRACT, [row(0, True)], 1, 5)["complete"] is False
    assert ghb.payload("MYC", "nf4", CONTRACT, [], 5, 5)["complete"] is True


# ------------------------------------------------- celulas control por replica
def test_parse_cell_idx_una_sola_deja_el_contrato_como_antes():
    assert ghb.parse_cell_idx("0") == (0,)


def test_parse_cell_idx_lista_en_orden():
    assert ghb.parse_cell_idx("0,7, 13") == (0, 7, 13)


@pytest.mark.parametrize("texto", ["", " , ", "0,0", "a", "-1"])
def test_parse_cell_idx_rechaza_lo_que_no_es_una_lista_de_celulas(texto):
    with pytest.raises(ValueError):
        ghb.parse_cell_idx(texto)


def test_celula_de_es_determinista_y_reparte_en_redondo():
    celdas = (0, 1, 2)
    assert [ghb.celula_de(s, celdas) for s in range(6)] == [0, 1, 2, 0, 1, 2]
    # una semilla reanudada cae en la misma celula que si se generara del tiron
    assert ghb.celula_de(4, celdas) == 1


def test_grupos_por_celula_agrupa_primero_por_celula_para_no_perder_el_batch():
    grupos = ghb.grupos_por_celula(range(6), (0, 1, 2), 2)
    assert grupos == [(0, [0, 3]), (1, [1, 4]), (2, [2, 5])]
    for celda, seeds in grupos:
        assert all(ghb.celula_de(s, (0, 1, 2)) == celda for s in seeds)


def test_grupos_por_celula_con_una_sola_celula_no_cambia_el_reparto_de_antes():
    assert ghb.grupos_por_celula(range(6), (0,), 2) == [(0, [0, 1]), (0, [2, 3]), (0, [4, 5])]


def test_grupos_por_celula_respeta_el_tope_de_batch():
    grupos = ghb.grupos_por_celula(range(12), (0, 1), 3)
    assert all(len(seeds) <= 3 for _, seeds in grupos)
    assert sorted(s for _, seeds in grupos for s in seeds) == list(range(12))


# --- defecto de --replicates con varias celulas y BOM en el fichero de dianas ---


def test_replicas_minimas_respeta_lo_que_pide_el_usuario():
    assert ghb.replicas_minimas(6, 3, 5) == 6
    assert ghb.replicas_minimas(7, 3, 5) == 7  # no multiplo, pero lo pidio el: se valida despues


def test_replicas_minimas_sube_el_defecto_al_multiplo_de_celulas():
    assert ghb.replicas_minimas(None, 3, 5) == 6
    assert ghb.replicas_minimas(None, 2, 5) == 6
    assert ghb.replicas_minimas(None, 4, 5) == 8


def test_replicas_minimas_con_una_celula_deja_el_defecto_intacto():
    assert ghb.replicas_minimas(None, 1, 5) == 5


def test_read_targets_tolera_el_bom_de_powershell(tmp_path):
    p = tmp_path / "dianas.json"
    p.write_bytes(b'\xef\xbb\xbf{"usable": ["CD3EAP", "VARS"]}')
    assert ghb.read_targets(p) == ["CD3EAP", "VARS"]


# --- cuota por celula: el fallo del lote del 2026-12-14 (4 + 2 + 0) ------------


def test_cuota_por_celula_reparte_las_replicas():
    assert ghb.cuota_por_celula(6, 3) == 2
    assert ghb.cuota_por_celula(6, 2) == 3
    assert ghb.cuota_por_celula(5, 1) == 5
    assert ghb.cuota_por_celula(7, 3) == 3  # redondea hacia arriba, nunca deja una a cero


def test_usables_por_celula_cuenta_solo_las_aprovechables():
    rows = [
        {"cell_idx": 0, "stats": {"usable": True}},
        {"cell_idx": 0, "stats": {"usable": False}},
        {"cell_idx": 2, "stats": {"usable": True}},
    ]
    assert ghb.usables_por_celula(rows, (0, 1, 2)) == {0: 1, 1: 0, 2: 1}


def test_usables_por_celula_atribuye_las_filas_viejas_a_la_primera():
    """Los lotes anteriores al PR 80 no escriben cell_idx y tenian una sola celula."""
    rows = [{"stats": {"usable": True}}, {"stats": {"usable": True}}]
    assert ghb.usables_por_celula(rows, (0,)) == {0: 2}


def test_plan_target_no_da_por_completa_una_diana_con_una_celula_a_cero():
    """El lote del 2026-12-14: 4 replicas de la celula 0, 2 de la 1, 0 de la 2."""
    rows = [{"seed": s, "cell_idx": 0, "stats": {"usable": True}} for s in (0, 3, 6, 9)]
    rows += [{"seed": s, "cell_idx": 1, "stats": {"usable": True}} for s in (1, 4)]
    existing = {"precision": "nf4", "contract": {"a": 1}, "replicates": rows}
    res = ghb.plan_target(existing, precision="nf4", min_usable=6, max_attempts=12, contract={"a": 1}, celdas=(0, 1, 2))
    assert res.done is False
    assert res.n_usable == 6
    assert 2 in {ghb.celula_de(s, (0, 1, 2)) for s in res.seeds}


def test_plan_target_da_por_completa_cuando_cada_celula_tiene_su_cuota():
    rows = []
    for c in (0, 1, 2):
        rows += [{"seed": s, "cell_idx": c, "stats": {"usable": True}} for s in (c, c + 3)]
    existing = {"precision": "nf4", "contract": {"a": 1}, "replicates": rows}
    res = ghb.plan_target(existing, precision="nf4", min_usable=6, max_attempts=12, contract={"a": 1}, celdas=(0, 1, 2))
    assert res.done is True


def test_plan_target_con_una_celula_se_comporta_igual_que_antes():
    rows = [{"seed": s, "stats": {"usable": True}} for s in range(5)]
    existing = {"precision": "bf16", "contract": {"a": 1}, "replicates": rows}
    res = ghb.plan_target(existing, precision="bf16", min_usable=5, max_attempts=12, contract={"a": 1})
    assert res.done is True
