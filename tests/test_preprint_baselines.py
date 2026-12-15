"""Pruebas de los dos analisis que faltaban para el preprint.

- `scripts/depmap_strata_baseline.py`: linea base del mean-shift por estrato de
  esencialidad y diagnostico de confusion con `delta_l2`.
- `scripts/precision_jaccard_paired.py`: `jaccard_topk` entre bf16 y NF4 sobre
  lotes ya generados, emparejado por (semilla, celula).
"""

from __future__ import annotations

import json

from scripts.depmap_strata_baseline import ESSENTIAL_CUTOFF, estratificar, leer_delta_l2
from scripts.precision_jaccard_paired import jaccard, parejas_por_grupo


def _fila(mod: float, ms: float) -> dict[str, float]:
    return {"consensus_3cells_model_acc": mod, "consensus_3cells_ms_acc": ms}


class TestEstratificar:
    def test_parte_por_el_corte_y_no_imputa_ausentes(self) -> None:
        by_target = {"AAA": _fila(0.99, 0.98), "BBB": _fila(0.60, 0.62), "CCC": _fila(0.70, 0.70)}
        ge = {"AAA": -1.2, "BBB": 0.1}  # CCC no esta en DepMap
        res = estratificar(by_target, ge, {})
        assert res["ausentes_en_depmap"] == ["CCC"]
        assert res["estratos"]["essential"]["n_targets"] == 1
        assert res["estratos"]["non_essential"]["n_targets"] == 1

    def test_el_corte_es_inclusivo_en_menos_medio(self) -> None:
        res = estratificar({"AAA": _fila(0.9, 0.8)}, {"AAA": ESSENTIAL_CUTOFF}, {})
        assert res["estratos"]["essential"]["n_targets"] == 1

    def test_reporta_la_linea_base_del_mean_shift_y_no_solo_el_modelo(self) -> None:
        by_target = {f"G{i}": _fila(0.99, 0.98) for i in range(12)}
        res = estratificar(by_target, {f"G{i}": -1.0 for i in range(12)}, {})
        blk = res["estratos"]["essential"]
        assert blk["mean_shift_acc"]["median"] == 0.98
        assert blk["model_acc"]["median"] == 0.99
        assert blk["model_wins"] == 12
        assert blk["poder_suficiente"] is True

    def test_marca_falta_de_poder_por_debajo_de_diez_dianas(self) -> None:
        by_target = {f"G{i}": _fila(0.9, 0.5) for i in range(4)}
        res = estratificar(by_target, {f"G{i}": -1.0 for i in range(4)}, {})
        assert res["estratos"]["essential"]["poder_suficiente"] is False

    def test_detecta_la_confusion_con_la_fuerza_de_la_perturbacion(self) -> None:
        by_target = {f"E{i}": _fila(0.99, 0.98) for i in range(10)}
        by_target.update({f"N{i}": _fila(0.60, 0.62) for i in range(10)})
        ge = {f"E{i}": -1.0 for i in range(10)} | {f"N{i}": 0.2 for i in range(10)}
        dl2 = {f"E{i}": 9.0 + i for i in range(10)} | {f"N{i}": 1.0 + i * 0.1 for i in range(10)}
        res = estratificar(by_target, ge, dl2)
        assert res["delta_l2_entre_estratos"]["confundido_con_fuerza"] is True

    def test_sin_delta_l2_no_inventa_el_diagnostico(self) -> None:
        by_target = {f"G{i}": _fila(0.9, 0.8) for i in range(12)}
        res = estratificar(by_target, {f"G{i}": -1.0 for i in range(12)}, {})
        assert res["delta_l2_entre_estratos"]["confundido_con_fuerza"] is False
        assert res["estratos"]["essential"]["delta_l2"]["median"] is None


class TestLeerDeltaL2:
    def test_sin_fichero_devuelve_vacio(self) -> None:
        assert leer_delta_l2(None) == {}

    def test_lee_lista_de_dianas_con_bom(self, tmp_path) -> None:
        p = tmp_path / "t.json"
        payload = {"targets": [{"gene": "abce1", "delta_l2": 4.2}, {"gene": "MYC"}]}
        p.write_text(json.dumps(payload), encoding="utf-8-sig")
        assert leer_delta_l2(p) == {"ABCE1": 4.2}


class TestJaccard:
    def test_dos_listas_vacias_dan_none_y_no_cero(self) -> None:
        assert jaccard([], []) is None

    def test_listas_disjuntas_dan_cero(self) -> None:
        assert jaccard(["A"], ["B"]) == 0.0

    def test_valor_conocido(self) -> None:
        assert jaccard(["A", "B"], ["B", "C"]) == 1 / 3


class TestParejasPorGrupo:
    def _lote(self, genes_por_semilla: dict[int, list[str]], celda: int = 0) -> dict[str, list[dict]]:
        return {"AAA": [{"seed": s, "celda": celda, "genes": g} for s, g in genes_por_semilla.items()]}

    def test_empareja_inter_por_celula_por_defecto_aunque_cambien_semillas(self) -> None:
        # bf16 con batch=2 y NF4 con batch=1 asignan semillas distintas en la misma celula
        bf16 = self._lote({0: ["A", "B"], 1: ["A"]})
        nf4 = self._lote({4: ["A", "B"], 5: ["C"]})
        g = parejas_por_grupo(bf16, nf4)
        assert len(g["inter"]) == 4
        assert int(g["_sin_pareja"][0]) == 0

    def test_empareja_inter_por_semilla_y_celula_si_se_pide(self) -> None:
        bf16 = self._lote({0: ["A", "B"], 1: ["C"]})
        nf4 = self._lote({0: ["A", "B"], 1: ["D"]})
        g = parejas_por_grupo(bf16, nf4, pair_by="seed_cell")
        assert g["inter"] == [1.0, 0.0]
        assert int(g["_sin_pareja"][0]) == 0

    def test_una_replica_sin_contraparte_se_cuenta_y_no_se_compara(self) -> None:
        bf16 = self._lote({0: ["A"], 7: ["B"]})
        nf4 = self._lote({0: ["A"]})
        g = parejas_por_grupo(bf16, nf4, pair_by="seed_cell")
        assert g["inter"] == [1.0]
        assert int(g["_sin_pareja"][0]) == 1

    def test_no_empareja_replicas_de_celulas_distintas(self) -> None:
        bf16 = {"AAA": [{"seed": 0, "celda": 0, "genes": ["A"]}]}
        nf4 = {"AAA": [{"seed": 0, "celda": 1, "genes": ["A"]}]}
        g = parejas_por_grupo(bf16, nf4)
        assert g["inter"] == []
        assert int(g["_sin_pareja"][0]) == 1

    def test_las_parejas_intra_solo_son_de_la_misma_celula(self) -> None:
        bf16 = {
            "AAA": [
                {"seed": 0, "celda": 0, "genes": ["A", "B"]},
                {"seed": 3, "celda": 0, "genes": ["A"]},
                {"seed": 1, "celda": 1, "genes": ["Z"]},
            ]
        }
        g = parejas_por_grupo(bf16, {"AAA": []})
        assert g["intra_bf16"] == [0.5]

    def test_solo_usa_las_dianas_comunes(self) -> None:
        bf16 = {"AAA": [{"seed": 0, "celda": 0, "genes": ["A"]}]}
        nf4 = {"BBB": [{"seed": 0, "celda": 0, "genes": ["A"]}]}
        g = parejas_por_grupo(bf16, nf4)
        assert g["inter"] == [] and g["intra_bf16"] == []

    def test_main_parsea_genes_y_empareja_con_semillas_desplazadas(self, tmp_path) -> None:
        from scripts.precision_jaccard_paired import main as jaccard_main

        bf16_dir = tmp_path / "bf16"
        nf4_dir = tmp_path / "nf4"
        bf16_dir.mkdir()
        nf4_dir.mkdir()

        controls = {"hepg2": {"genes": ["TP53", "MYC", "ACTB", "GAPDH"]}}
        ctrl_path = tmp_path / "controls.json"
        ctrl_path.write_text(json.dumps(controls), encoding="utf-8")

        (bf16_dir / "TP53.json").write_text(
            json.dumps(
                {
                    "target": "TP53",
                    "precision": "bf16",
                    "replicates": [
                        {"seed": 0, "cell_idx": 0, "text": "+TP53 -MYC", "stats": {"usable": True}},
                        {"seed": 1, "cell_idx": 0, "text": "+TP53 -ACTB", "stats": {"usable": True}},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (nf4_dir / "TP53.json").write_text(
            json.dumps(
                {
                    "target": "TP53",
                    "precision": "nf4",
                    "replicates": [
                        {"seed": 10, "cell_idx": 0, "text": "+TP53 -MYC", "stats": {"usable": True}},
                        {"seed": 11, "cell_idx": 0, "text": "+TP53 -GAPDH", "stats": {"usable": True}},
                    ],
                }
            ),
            encoding="utf-8",
        )
        out_path = tmp_path / "out.json"
        rc = jaccard_main(
            [
                "--bf16-dir",
                str(bf16_dir),
                "--nf4-dir",
                str(nf4_dir),
                "--dataset",
                "hepg2",
                "--controls-json",
                str(ctrl_path),
                "--out",
                str(out_path),
            ]
        )
        assert rc == 0
        rep = json.loads(out_path.read_text(encoding="utf-8"))
        assert rep["pair_by"] == "cell"
        assert rep["resumen"]["intra_bf16"]["n"] == 1
        assert rep["resumen"]["intra_nf4"]["n"] == 1
        assert rep["resumen"]["inter"]["n"] == 4
        assert rep["resumen"]["inter"]["median"] is not None
