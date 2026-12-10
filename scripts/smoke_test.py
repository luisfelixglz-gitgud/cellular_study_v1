"""Prueba end-to-end con datos sinteticos: accion -> estado -> boss -> parquet."""

from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biolab.boss import trigger_boss_encounter
from biolab.contracts import (
    CellContext,
    Forecast,
    GeneResidual,
    Perturbation,
    PerturbMode,
    PlayerAction,
    Provenance,
    SimulationState,
)
from biolab.dataset import SOLUTION_SCHEMA, build_row, write_solutions


def make_action() -> PlayerAction:
    return PlayerAction(
        session_id=uuid4(),
        player_id="player-42",
        turn=7,
        context=CellContext(
            cell_type="CL:0000236", tissue="UBERON:0002371", disease="MONDO:0004992", baseline_id="atlas-b-cell-v3"
        ),
        perturbations=[
            Perturbation(gene_symbol="TP53", mode=PerturbMode.SILENCE_FULL),
            Perturbation(gene_symbol="MYC", mode=PerturbMode.AMPLIFY, intensity=0.7),
        ],
        horizon_steps=16,
        n_samples=12,
        rng_seed=1234,
        client_version="game-0.4.1",
    )


def make_residuals(strong: bool) -> list[GeneResidual]:
    rng = np.random.default_rng(0)
    genes = ["CDKN1A", "BAX", "MDM2", "CCND1", "E2F1", "GAPDH", "ACTB", "RPL13A"]
    zs = [9.1, -7.4, 6.2, 5.1, 4.3, 1.1, -0.8, 0.4] if strong else [2.0, -1.4, 1.2, 0.9, 0.6, 0.3, -0.2, 0.1]
    out = []
    for i, (g, z) in enumerate(zip(genes, zs, strict=True)):
        res = z * 0.25
        add = float(rng.normal(0.8, 0.2))
        out.append(
            GeneResidual(
                gene_symbol=g,
                delta_combo=add + res,
                delta_additive=add,
                residual=res,
                robust_z=z,
                snr=abs(z) / 1.5 + 1.0,
                network_degree=min(0.95, 0.15 + 0.1 * i),
                embed_cluster=i % 6,
            )
        )
    return sorted(out, key=lambda g: abs(g.robust_z), reverse=True)


def make_forecast(collapsing: bool) -> Forecast:
    h = 16
    hist = list(np.linspace(1.0, 0.95, 10))
    med = np.linspace(0.95, 0.25 if collapsing else 0.90, h)
    spread = np.linspace(0.03, 0.30 if collapsing else 0.05, h)
    q = [[float(m - s), float(m), float(m + s)] for m, s in zip(med, spread, strict=True)]
    return Forecast(
        series_id="viability",
        history=[float(x) for x in hist],
        quantiles=q,
        critical_threshold=0.40,
        threshold_direction="below",
    )


def state_for(action, residuals, forecast) -> SimulationState:
    r = np.array([g.residual for g in residuals])
    a = np.array([g.delta_additive for g in residuals])
    return SimulationState(
        action_id=action.action_id,
        residual_degs=residuals,
        forecasts=[forecast],
        epistasis_index=float(np.linalg.norm(r) / np.linalg.norm(a)),
        instability_index=0.0,
        provenance=Provenance(
            cell_model="cellgemma@abc1234",
            embed_model="esm2-650M@def5678",
            forecast_model="timesfm-1.0-200m@aa11bb",
            network_release="string-v12.0",
            compute_ms=4210,
            deterministic=True,
        ),
    )


def main() -> int:
    action = make_action()

    # caso 1: hallazgo fuerte -> boss
    res_hit, fc_hit = make_residuals(True), make_forecast(True)
    st_hit = state_for(action, res_hit, fc_hit)
    enc_hit = trigger_boss_encounter(res_hit, fc_hit)

    # caso 2: ruido -> sin boss
    res_null, fc_null = make_residuals(False), make_forecast(False)
    enc_null = trigger_boss_encounter(res_null, fc_null)

    print(f"[hit ] triggered={enc_hit.triggered} severity={enc_hit.severity} reason={enc_hit.reason}")
    print(
        f"       E={enc_hit.epistasis.e_raw:.3f} n_sig={enc_hit.epistasis.n_significant} "
        f"I={enc_hit.instability.i_norm:.3f} t_crit={enc_hit.instability.t_critical}"
    )
    b = enc_hit.boss
    print(
        f"       BOSS {b.name} hp={b.hp} atk={b.attack} def={b.defense} spd={b.speed} "
        f"phases={b.phases} element={b.element} weak={b.weak_point} resist={b.resist_elements}"
    )
    for m in b.minions:
        print(f"         minion {m.gene_symbol:8s} {m.role:9s} hp={m.hp:5d} pow={m.power:3d} link={m.link_strength}")
    print(f"       lore: {b.lore}")
    print(f"[null] triggered={enc_null.triggered} severity={enc_null.severity} reason={enc_null.reason}")

    assert enc_hit.triggered and enc_hit.boss is not None
    assert not enc_null.triggered

    # determinismo
    enc_again = trigger_boss_encounter(res_hit, fc_hit)
    assert enc_again.boss.hp == b.hp and enc_again.severity == enc_hit.severity, "no determinista"

    # parquet
    out = Path(__file__).resolve().parents[1] / "data" / "solutions"
    rows = [
        build_row(
            action,
            st_hit,
            enc_hit,
            outcome_label="solved",
            reward=1.0,
            verified=True,
            turns_used=7,
            verifier="seed-replica-9",
        ),
        build_row(
            action, st_hit, enc_hit, outcome_label="solved", reward=0.9, verified=False, turns_used=9
        ),  # debe rechazarse
    ]
    summary = write_solutions(rows, out)
    print(f"[pq  ] {summary}")
    assert summary["written"] == 1 and summary["rejected"] == {"no_replicado": 1}

    ds = pq.ParquetDataset(str(out))
    tbl = ds.read()
    print(f"[pq  ] rows={tbl.num_rows} cols={tbl.num_columns} split={tbl.column('dataset_split').to_pylist()}")
    print(f"[pq  ] boss={tbl.column('boss').to_pylist()[0]}")
    assert len(SOLUTION_SCHEMA) == 40, len(SOLUTION_SCHEMA)
    assert b.weak_point != b.core_gene, "el punto debil no puede ser el nucleo"
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
