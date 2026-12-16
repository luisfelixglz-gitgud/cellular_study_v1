"""Tests unitarios para scripts/eval_m6_vs_diversity.py (RISK §25)."""

from __future__ import annotations

import pytest

from scripts.eval_m6_vs_diversity import (
    bootstrap_median_ci95,
    classify_m6_verdict,
    partition_single_cell_blocks,
    summarize_m6_vs_diversity,
)


class TestClassifyM6Verdict:
    @pytest.mark.parametrize(
        ("diff", "p_val", "expected"),
        [
            (None, 0.01, None),
            (0.02, None, None),
            (0.025, 0.004, "DIVERSIDAD_CELULAR_CONFIRMADA"),
            (0.010, 0.001, "EQUIVALENTE_A_M6"),
            (0.025, 0.050, "EQUIVALENTE_A_M6"),
            (0.005, 0.001, "EQUIVALENTE_A_M6"),
            (-0.005, 0.001, "EQUIVALENTE_A_M6"),
            (-0.010, 0.001, "EQUIVALENTE_A_M6"),
            (-0.020, 0.010, "UNA_CELULA_SUPERA_A_TRES"),
            (-0.020, 0.100, "EQUIVALENTE_A_M6"),
        ],
    )
    def test_umbrales_congelados_risk25(self, diff: float | None, p_val: float | None, expected: str | None) -> None:
        assert classify_m6_verdict(diff, p_val) == expected


class TestPartitionSingleCellBlocks:
    def test_parte_seis_replicas_por_orden_de_semilla(self) -> None:
        filas = [{"seed": s, "celda": 0} for s in [5, 1, 3, 0, 4, 2, 7]]
        bloques = partition_single_cell_blocks(filas)
        assert bloques is not None
        assert [[f["seed"] for f in b] for b in bloques] == [[0, 1], [2, 3], [4, 5]]

    def test_devuelve_none_si_faltan_replicas(self) -> None:
        filas = [{"seed": s, "celda": 0} for s in range(5)]
        assert partition_single_cell_blocks(filas) is None


class TestSummarizeM6VsDiversity:
    def test_detecta_diversidad_confirmada_y_calcula_ic95(self) -> None:
        per_target = {
            f"D{i}": {
                "n_consensus_3x2": 180,
                "n_consensus_1x6": 260,
                "acc_3x2_model": 0.78 + (i % 3) * 0.01,
                "acc_3x2_ms": 0.70,
                "acc_1x6_model": 0.73 + (i % 3) * 0.01,
                "acc_1x6_ms": 0.70,
            }
            for i in range(12)
        }
        s = summarize_m6_vs_diversity(per_target)
        assert s["n_targets_paired"] == 12
        assert s["wins_3x2_over_1x6"] == 12
        assert s["diff_3x2_minus_1x6"]["median"] == pytest.approx(0.05)
        assert s["diff_3x2_minus_1x6"]["ci95_low"] == pytest.approx(0.05)
        assert s["diff_3x2_minus_1x6"]["ci95_high"] == pytest.approx(0.05)
        assert s["wilcoxon_3x2_vs_1x6_p"] is not None
        assert s["verdict_risk25"] == "DIVERSIDAD_CELULAR_CONFIRMADA"

    def test_omite_ausentes_sin_imputar_cero(self) -> None:
        per_target = {
            "D0": {
                "n_consensus_3x2": 0,
                "n_consensus_1x6": 100,
                "acc_3x2_model": None,
                "acc_3x2_ms": None,
                "acc_1x6_model": 0.75,
                "acc_1x6_ms": 0.70,
            }
        }
        s = summarize_m6_vs_diversity(per_target)
        assert s["n_targets_paired"] == 0
        assert s["diff_3x2_minus_1x6"]["median"] is None
        assert s["verdict_risk25"] is None

    def test_bootstrap_vacio_devuelve_none(self) -> None:
        assert bootstrap_median_ci95([]) == (None, None)
