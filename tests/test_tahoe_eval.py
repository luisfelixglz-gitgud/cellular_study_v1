"""Tests para la evaluacion de Tahoe (lector DE parquet, fetcher reanudable y consenso RISK §22)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from biolab.truth_bulk import TruthBulkError, read_tahoe_de_truth, read_truth
from scripts.cell_consistency import replicas_por_diana
from scripts.fetch_tahoe_truth import filter_tahoe_table
from scripts.fetch_tahoe_truth import main as fetch_main
from scripts.multicell_consensus_filter import classify_tahoe_prereg


def _make_tahoe_table(rows: list[dict]) -> pa.Table:
    cols = [
        "gene_name",
        "baseMean",
        "log2FoldChange",
        "lfcSE",
        "stat",
        "pvalue",
        "padj",
        "plate",
        "n_cells_trt",
        "n_cells_ctrl",
        "Cell_ID_Cellosaur",
        "Cell_ID_DepMap",
        "drug",
        "concentration",
        "concentration_unit",
        "Cell_Name_Vevo",
    ]
    data = {c: [r.get(c) for r in rows] for c in cols}
    return pa.table(data)


def _row(
    *,
    gene: str = "TP53",
    lfc: float | None = 1.5,
    drug: str = "Acetazolamide",
    cell_id: str = "CVCL_0023",
    conc: float = 5.0,
    unit: str = "uM",
    plate: str = "plate1",
    n_ctrl: int = 120,
) -> dict:
    return {
        "gene_name": gene,
        "baseMean": 10.0,
        "log2FoldChange": lfc,
        "lfcSE": 0.2,
        "stat": 3.0,
        "pvalue": 0.01,
        "padj": 0.05,
        "plate": plate,
        "n_cells_trt": 80,
        "n_cells_ctrl": n_ctrl,
        "Cell_ID_Cellosaur": cell_id,
        "Cell_ID_DepMap": "ACH-000681",
        "drug": drug,
        "concentration": conc,
        "concentration_unit": unit,
        "Cell_Name_Vevo": "A549",
    }


class TestReadTahoeDeTruth:
    def test_filtra_linea_concentracion_y_promedia_placas(self, tmp_path: Path) -> None:
        pq_path = tmp_path / "tahoe_a549.parquet"
        table = _make_tahoe_table(
            [
                _row(gene="TP53", lfc=1.0, drug="Acetazolamide", plate="plate1"),
                _row(gene="TP53", lfc=3.0, drug="Acetazolamide", plate="plate2"),
                _row(gene="MYC", lfc=-2.0, drug="Acetazolamide", plate="plate1"),
                # Otra linea celular -> ignorada
                _row(gene="TP53", lfc=99.0, drug="Acetazolamide", cell_id="CVCL_0001"),
                # Otra concentracion -> ignorada
                _row(gene="TP53", lfc=99.0, drug="Acetazolamide", conc=0.05),
                # Otra unidad -> ignorada
                _row(gene="TP53", lfc=99.0, drug="Acetazolamide", unit="nM"),
                # NaN en log2FoldChange -> omitido (nunca 0.0)
                _row(gene="ACTB", lfc=float("nan"), drug="Acetazolamide"),
                # Segundo farmaco sin MYC
                _row(gene="TP53", lfc=-0.5, drug="(R)-Verapamil (hydrochloride)", plate="plate1"),
            ]
        )
        pq.write_table(table, pq_path)

        truth = read_truth(pq_path)
        assert truth.depth is None
        assert truth.genes == ("MYC", "TP53")
        assert truth.n_rows["ACETAZOLAMIDE"] == 2
        assert truth.n_control_rows == 120

        m_ace = truth.as_mapping("ACETAZOLAMIDE")
        assert m_ace["TP53"]["delta"] == pytest.approx(2.0)
        assert m_ace["MYC"]["delta"] == pytest.approx(-2.0)
        assert "ACTB" not in m_ace

        # El segundo farmaco no tiene MYC: debe quedar NaN en delta y ausente en as_mapping
        ver_key = "(R)-VERAPAMIL (HYDROCHLORIDE)"
        m_ver = truth.as_mapping(ver_key)
        assert set(m_ver) == {"TP53"}
        assert np.isnan(truth.delta[ver_key][truth.genes.index("MYC")])

    def test_lee_directorio_de_shards_y_respeta_wanted(self, tmp_path: Path) -> None:
        pq.write_table(_make_tahoe_table([_row(gene="TP53", lfc=1.2, drug="DrugA")]), tmp_path / "part0.parquet")
        pq.write_table(_make_tahoe_table([_row(gene="MYC", lfc=-0.8, drug="DrugB")]), tmp_path / "part1.parquet")

        truth = read_truth(tmp_path, wanted={"DRUGB"})
        assert set(truth.delta) == {"DRUGB"}
        assert truth.as_mapping("DRUGB")["MYC"]["delta"] == pytest.approx(-0.8)

    def test_falla_ruidosamente_si_faltan_columnas_o_no_hay_filas(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.parquet"
        pq.write_table(pa.table({"gene_name": ["TP53"], "log2FoldChange": [1.0]}), bad)
        with pytest.raises(TruthBulkError, match="faltan columnas"):
            read_tahoe_de_truth(bad)

        empty_match = tmp_path / "other_cell.parquet"
        pq.write_table(_make_tahoe_table([_row(cell_id="CVCL_9999")]), empty_match)
        with pytest.raises(TruthBulkError, match="ninguna fila valida"):
            read_tahoe_de_truth(empty_match)


class TestFetchTahoeTruth:
    def test_filter_tahoe_table_y_reanudacion_local(self, tmp_path: Path) -> None:
        shards = tmp_path / "shards"
        shards.mkdir()
        pq.write_table(
            _make_tahoe_table(
                [
                    _row(gene="TP53", lfc=1.5, drug="Acetazolamide"),
                    _row(gene="MYC", lfc=float("nan"), drug="Acetazolamide"),
                    _row(gene="TP53", lfc=2.5, drug="OtherDrug"),
                ]
            ),
            shards / "train-00000-of-00002.parquet",
        )
        pq.write_table(
            _make_tahoe_table([_row(gene="KRAS", lfc=-1.0, drug="Ataluren")]),
            shards / "train-00001-of-00002.parquet",
        )

        targets_json = tmp_path / "targets.json"
        targets_json.write_text(
            json.dumps({"drugs": [{"drug": "Acetazolamide"}, {"drug": "Ataluren"}]}),
            encoding="utf-8",
        )
        out_pq = tmp_path / "out" / "tahoe_truth.parquet"
        ckpt = tmp_path / "ckpt"

        rc = fetch_main(
            [
                "--local-dir",
                str(shards),
                "--targets",
                str(targets_json),
                "--checkpoint-dir",
                str(ckpt),
                "--out",
                str(out_pq),
            ]
        )
        assert rc == 0
        assert out_pq.exists()

        truth = read_truth(out_pq)
        assert set(truth.delta) == {"ACETAZOLAMIDE", "ATALUREN"}
        assert truth.as_mapping("ACETAZOLAMIDE")["TP53"]["delta"] == pytest.approx(1.5)
        assert "MYC" not in truth.as_mapping("ACETAZOLAMIDE")

        # Segunda ejecucion reanuda sin fallar
        rc2 = fetch_main(
            [
                "--local-dir",
                str(shards),
                "--targets",
                str(targets_json),
                "--checkpoint-dir",
                str(ckpt),
                "--out",
                str(out_pq),
            ]
        )
        assert rc2 == 0

    def test_filter_tahoe_table_tolerancia_concentracion(self) -> None:
        t = _make_tahoe_table(
            [
                _row(conc=5.0002, drug="Acetazolamide"),
                _row(conc=4.9, drug="Acetazolamide"),
            ]
        )
        out = filter_tahoe_table(t, wanted_drugs={"ACETAZOLAMIDE"})
        assert out.num_rows == 1


class TestTahoeRunDirAndPrereg:
    def test_replicas_por_diana_lee_formato_tahoe(self, tmp_path: Path) -> None:
        payload = {
            "dataset": "tahoe",
            "id": "(R)-Verapamil (hydrochloride)_5.0uM",
            "drug": "(R)-Verapamil (hydrochloride)",
            "precision": "nf4",
            "replicates": [
                {"seed": 2, "cell_idx": 1, "text": "+TP53 -MYC +ACTB", "usable": True, "n_genes_usable": 3},
                {"seed": 0, "cell_idx": 0, "text": "+TP53 -MYC", "usable": True, "n_genes_usable": 2},
                {"seed": 1, "cell_idx": 0, "text": "+TP53 +TP53", "usable": False, "n_genes_usable": 0},
            ],
        }
        (tmp_path / "R_-Verapamil_hydrochloride_5.0uM.json").write_text(json.dumps(payload), encoding="utf-8")

        got = replicas_por_diana(tmp_path)
        key = "(R)-VERAPAMIL (HYDROCHLORIDE)"
        assert set(got) == {key}
        assert [r["seed"] for r in got[key]] == [0, 2]
        assert [r["n_genes_usable"] for r in got[key]] == [2, 3]

    @pytest.mark.parametrize(
        ("diff", "expected"),
        [
            (None, None),
            (-0.01, "RESULTADO_DISTINTO"),
            (0.0, "RESULTADO_DISTINTO"),
            (0.026, "CONFIRMA"),
            (0.035, "CONFIRMA"),
            (0.040, "INDETERMINADO"),
            (0.0522, "INDETERMINADO"),
            (0.060, "FALSA"),
        ],
    )
    def test_classify_tahoe_prereg_umbrales_risk22(self, diff: float | None, expected: str | None) -> None:
        assert classify_tahoe_prereg(diff) == expected
