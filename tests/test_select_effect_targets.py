"""Tests de la seleccion por efecto en la verdad (scripts/select_effect_targets.py).

Lo que se blinda es el ORDEN del criterio: la seleccion no puede mirar ninguna
prediccion, tiene que quedarse dentro del conjunto retenido, y cuando no hay
dianas con efecto tiene que fallar en vez de aflojar el umbral sola.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cargar():
    ruta = REPO_ROOT / "scripts" / "select_effect_targets.py"
    spec = importlib.util.spec_from_file_location("select_effect_targets", ruta)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["select_effect_targets"] = mod
    spec.loader.exec_module(mod)
    return mod


sel = _cargar()


def _verdad(tmp_path, filas: list[tuple[str, float, float]], genes=("A", "B", "C")) -> Path:
    """h5ad minimo. Cada fila es (simbolo, factor de expresion, energy_test_p).

    Los simbolos NO llevan guion bajo: el indice real es
    `<id>_<GEN>_<promotor>_<ENSG>` y `parse_symbol` corta por guiones bajos, asi
    que un nombre con uno dentro se leeria truncado.
    """
    ad = pytest.importorskip("anndata")
    import pandas as pd

    nombres, x, ps = [], [], []
    for i, (símbolo, factor, p) in enumerate(filas):
        promotor = "non-targeting" if símbolo == "non-targeting" else "P1"
        nombres.append(f"{i}_{símbolo}_{promotor}_ENSG{i}")
        x.append([100.0 * factor, 100.0, 100.0][: len(genes)] + [100.0] * (len(genes) - 3))
        ps.append(p)
    obs = pd.DataFrame({"energy_test_p_value": ps}, index=nombres)
    var = pd.DataFrame({"gene_name": list(genes)}, index=list(genes))
    path = tmp_path / "bulk.h5ad"
    ad.AnnData(X=np.asarray(x, dtype=np.float32), obs=obs, var=var).write_h5ad(path)
    return path


def _holdout(tmp_path, genes: list[str]) -> Path:
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps({"usable": genes}), encoding="utf-8")
    return path


def test_read_targets_acepta_json_y_lista_plana(tmp_path):
    assert sel.read_targets(_holdout(tmp_path, ["myc", "TP53"])) == ["MYC", "TP53"]
    plano = tmp_path / "g.txt"
    plano.write_text("# comentario\nmyc\n\ntp53\n", encoding="utf-8")
    assert sel.read_targets(plano) == ["MYC", "TP53"]


def test_already_generated_tolera_que_no_exista(tmp_path):
    assert sel.already_generated(None) == set()
    assert sel.already_generated(tmp_path / "no-existe") == set()
    (tmp_path / "PGAM1.json").write_text("{}", encoding="utf-8")
    assert sel.already_generated(tmp_path) == {"PGAM1"}


def test_solo_entran_dianas_del_conjunto_retenido(tmp_path, capsys):
    """Un gen esencial con efecto enorme pero FUERA del retenido no puede entrar:
    el modelo lo vio en entrenamiento y la casilla deja de ser 'Unseen Gene'."""
    verdad = _verdad(
        tmp_path,
        [
            ("non-targeting", 1.0, 1.0),
            ("RETENIDA", 3.0, 0.001),
            ("ESENCIALVISTA", 50.0, 1e-30),
        ],
    )
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["RETENIDA"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "5",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    datos = json.loads(out.read_text(encoding="utf-8"))
    assert datos["usable"] == ["RETENIDA"]
    assert "ESENCIALVISTA" not in capsys.readouterr().out


def test_ordena_por_magnitud_del_delta_y_corta_en_n(tmp_path):
    verdad = _verdad(
        tmp_path,
        [
            ("non-targeting", 1.0, 1.0),
            ("FLOJA", 1.2, 0.001),
            ("FUERTE", 8.0, 0.001),
            ("MEDIA", 3.0, 0.001),
        ],
    )
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["FLOJA", "FUERTE", "MEDIA"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "2",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["usable"] == ["FUERTE", "MEDIA"]


def test_descarta_las_que_no_pasan_el_umbral_de_efecto(tmp_path):
    verdad = _verdad(
        tmp_path,
        [
            ("non-targeting", 1.0, 1.0),
            ("SINEFECTO", 9.0, 0.9),
            ("CONEFECTO", 2.0, 0.001),
        ],
    )
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["SINEFECTO", "CONEFECTO"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "5",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    datos = json.loads(out.read_text(encoding="utf-8"))
    # SINEFECTO tiene MAS magnitud y aun asi queda fuera: el umbral manda.
    assert datos["usable"] == ["CONEFECTO"]
    detalle = {f["target"]: f for f in datos["detalle"]}
    assert detalle["SINEFECTO"]["pasa"] is False
    assert detalle["SINEFECTO"]["delta_l2"] > detalle["CONEFECTO"]["delta_l2"]


def test_falla_en_vez_de_aflojar_el_umbral_cuando_ninguna_pasa(tmp_path, capsys):
    verdad = _verdad(tmp_path, [("non-targeting", 1.0, 1.0), ("NADA", 2.0, 0.8)])
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["NADA"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "5",
                "--out",
                str(out),
            ]
        )
        == sel.EXIT_VACIO
    )
    assert not out.exists()
    assert "elegir el criterio por el resultado" in capsys.readouterr().out


def test_avisa_cuando_salen_menos_dianas_de_las_pedidas(tmp_path, capsys):
    verdad = _verdad(tmp_path, [("non-targeting", 1.0, 1.0), ("UNA", 2.0, 0.001)])
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["UNA"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "25",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "El poder baja con n" in capsys.readouterr().out


def test_las_ya_generadas_van_delante_solo_al_empatar(tmp_path):
    """Reutilizar no cuesta GPU, pero no puede colarse por delante de una diana
    con mas efecto: el criterio cientifico va primero."""
    verdad = _verdad(
        tmp_path,
        [
            ("non-targeting", 1.0, 1.0),
            ("NUEVAFUERTE", 8.0, 0.001),
            ("VIEJAFLOJA", 1.5, 0.001),
        ],
    )
    (tmp_path / "VIEJAFLOJA.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "sel.json"
    assert (
        sel.main(
            [
                "--holdout",
                str(_holdout(tmp_path, ["NUEVAFUERTE", "VIEJAFLOJA"])),
                "--truth-bulk",
                str(verdad),
                "--n",
                "2",
                "--already-dir",
                str(tmp_path),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    datos = json.loads(out.read_text(encoding="utf-8"))
    assert datos["usable"] == ["NUEVAFUERTE", "VIEJAFLOJA"]
    assert {f["target"]: f["ya_generada"] for f in datos["detalle"]}["VIEJAFLOJA"] is True


def test_el_fichero_de_salida_guarda_el_criterio_declarado(tmp_path):
    verdad = _verdad(tmp_path, [("non-targeting", 1.0, 1.0), ("UNA", 2.0, 0.001)])
    out = tmp_path / "sel.json"
    sel.main(
        ["--holdout", str(_holdout(tmp_path, ["UNA"])), "--truth-bulk", str(verdad), "--n", "1", "--out", str(out)]
    )
    datos = json.loads(out.read_text(encoding="utf-8"))
    assert "Ninguna prediccion del modelo entra en la seleccion" in datos["criterio"]
    assert datos["effect_p_max"] == 0.05
    # `usable` es la clave que lee generate_holdout_batch.py: si cambia, el lote
    # se genera sobre las dianas equivocadas sin avisar.
    assert isinstance(datos["usable"], list)


def test_falta_de_ficheros_da_codigo_de_entorno(tmp_path):
    verdad = _verdad(tmp_path, [("non-targeting", 1.0, 1.0), ("UNA", 2.0, 0.001)])
    assert sel.main(["--holdout", str(tmp_path / "no.json"), "--truth-bulk", str(verdad), "--n", "1"]) == sel.EXIT_ENV
    assert (
        sel.main(["--holdout", str(_holdout(tmp_path, ["UNA"])), "--truth-bulk", str(tmp_path / "no.h5ad"), "--n", "1"])
        == sel.EXIT_ENV
    )


def _json_vigente(extra: dict | None = None) -> str:
    from biolab import cellgemma as cg

    datos = {
        "contract": {"max_genes": cg.OFFICIAL_GENE_SLOTS, "max_new_tokens": cg.OFFICIAL_MAX_NEW_TOKENS},
    }
    datos.update(extra or {})
    return json.dumps(datos)


def test_stage_into_copia_solo_las_elegidas_y_no_sobreescribe(tmp_path):
    """El lote nuevo no puede arrastrar las dianas sin efecto del piloto: el
    Normalized Recovery lee TODOS los JSON de su --run-dir."""
    viejo, nuevo = tmp_path / "piloto", tmp_path / "lote25"
    viejo.mkdir()
    (viejo / "ELEGIDA.json").write_text(_json_vigente({"v": "vieja"}), encoding="utf-8")
    (viejo / "NOELEGIDA.json").write_text(_json_vigente(), encoding="utf-8")
    (viejo / "YAREGENERADA.json").write_text(_json_vigente({"v": "vieja"}), encoding="utf-8")
    nuevo.mkdir()
    (nuevo / "YAREGENERADA.json").write_text('{"v": "nueva"}', encoding="utf-8")

    elegidas = [
        {"target": "ELEGIDA", "ya_generada": True},
        {"target": "YAREGENERADA", "ya_generada": True},
        {"target": "SINGENERAR", "ya_generada": False},
    ]
    copiados, rechazados = sel.stage_reusable(elegidas, viejo, nuevo)

    assert copiados == ["ELEGIDA"] and rechazados == []
    assert not (nuevo / "NOELEGIDA.json").exists()
    assert json.loads((nuevo / "ELEGIDA.json").read_text(encoding="utf-8"))["v"] == "vieja"
    # Lo que ya estaba en el destino es del contrato vigente: no se pisa.
    assert json.loads((nuevo / "YAREGENERADA.json").read_text(encoding="utf-8")) == {"v": "nueva"}


def test_no_se_copia_un_fichero_de_otro_contrato(tmp_path):
    """El piloto se genero ANTES del tope de 1.000 ranuras de gen. Copiarlo al
    lote nuevo no lo repara: generate_holdout_batch lo saltaria por contrato y la
    diana se quedaria con datos viejos, mezclando dos contratos en el analisis."""
    viejo, nuevo = tmp_path / "piloto", tmp_path / "lote25"
    viejo.mkdir()
    (viejo / "VIEJA.json").write_text(json.dumps({"contract": {"max_new_tokens": 8192}}), encoding="utf-8")
    (viejo / "ROTA.json").write_text("{no es json", encoding="utf-8")

    copiados, rechazados = sel.stage_reusable(
        [{"target": "VIEJA", "ya_generada": True}, {"target": "ROTA", "ya_generada": True}], viejo, nuevo
    )

    assert copiados == []
    assert not (nuevo / "VIEJA.json").exists()
    assert any("VIEJA" in r and "max_genes" in r for r in rechazados)
    assert any("ROTA" in r and "ilegible" in r for r in rechazados)


def test_contract_mismatch_solo_mira_los_dos_campos_comprobables(tmp_path):
    from biolab import cellgemma as cg

    vigente = {"max_genes": cg.OFFICIAL_GENE_SLOTS, "max_new_tokens": cg.OFFICIAL_MAX_NEW_TOKENS}
    assert sel.contract_mismatch({"contract": vigente}) == []
    # Un campo que este script no comprueba no bloquea la copia: el que compara
    # el contrato completo es generate_holdout_batch.py.
    assert sel.contract_mismatch({"contract": {**vigente, "cell_idx": 7}}) == []
    assert sel.contract_mismatch({}) == ["max_genes", "max_new_tokens"]


def test_stage_reusable_sin_lote_anterior_no_hace_nada(tmp_path):
    assert sel.stage_reusable([{"target": "X", "ya_generada": True}], None, tmp_path) == ([], [])


# -- muestreo al azar (RISK seccion 8): elegir por magnitud cuando casi todas
# pasan el umbral selecciona genes esenciales, no efecto.


def _filas(n: int) -> list[dict]:
    return [{"target": f"G{i:03d}", "delta_l2": float(n - i), "pasa": True} for i in range(n)]


def test_sin_semilla_se_cogen_las_de_mayor_delta():
    assert [f["target"] for f in sel.elegir(_filas(10), 3, seed=None)] == ["G000", "G001", "G002"]


def test_la_misma_semilla_da_el_mismo_conjunto():
    a = sel.elegir(_filas(50), 10, seed=7)
    b = sel.elegir(_filas(50), 10, seed=7)
    assert [f["target"] for f in a] == [f["target"] for f in b]


def test_semillas_distintas_dan_conjuntos_distintos():
    a = {f["target"] for f in sel.elegir(_filas(50), 10, seed=7)}
    b = {f["target"] for f in sel.elegir(_filas(50), 10, seed=8)}
    assert a != b


def test_el_sorteo_no_depende_del_orden_de_llegada():
    """La misma semilla tiene que dar lo mismo venga la lista como venga.

    Si el sorteo dependiera del orden, dos maquinas que leen la verdad en
    distinto orden elegirian dianas distintas con la misma semilla, y la
    seleccion dejaria de ser reproducible, que es lo unico que la justifica.
    """
    base = _filas(40)
    revuelto = list(reversed(base))
    assert [f["target"] for f in sel.elegir(base, 12, seed=3)] == [
        f["target"] for f in sel.elegir(revuelto, 12, seed=3)
    ]


def test_la_muestra_no_esta_sesgada_a_los_mayores():
    """Con 60 de 200 al azar, la mediana de la muestra se parece a la del total.

    Es la comprobacion de que el muestreo arregla justo lo que rompia el orden
    por magnitud. Con `seed=None` la mediana de la muestra se dispara.
    """
    import statistics as st

    todas = _filas(200)
    med_total = st.median([f["delta_l2"] for f in todas])
    # Una sola semilla se desvia hasta un 20 % por azar de muestreo, que es
    # real y no un fallo: lo que tiene que estar centrado es el promedio.
    medianas = [st.median([f["delta_l2"] for f in sel.elegir(todas, 60, seed=s)]) for s in range(20)]
    med_top = st.median([f["delta_l2"] for f in sel.elegir(todas, 60, seed=None)])
    assert abs(st.mean(medianas) - med_total) < 0.1 * med_total
    assert max(medianas) < med_top
    assert med_top > 1.5 * med_total


def test_pedir_mas_de_las_que_hay_las_devuelve_todas():
    elegidas = sel.elegir(_filas(5), 9, seed=1)
    assert sorted(f["target"] for f in elegidas) == ["G000", "G001", "G002", "G003", "G004"]
