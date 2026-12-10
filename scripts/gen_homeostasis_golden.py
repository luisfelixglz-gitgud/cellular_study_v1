"""Genera tests/golden/homeostasis_step_main.json: salidas EXACTAS de
CellularHomeostasisEngine.step() tal como estaba en main antes de turn_duration_s.

El test de regresion compara bit a bit (float.hex) contra este fichero con
turn_duration_s = 1.0. No se regenera salvo cambio deliberado del motor, y ese
cambio exige subir DATASET_VERSION.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from biolab.homeostasis import (  # noqa: E402
    HORMONES,
    CellularHomeostasisEngine,
    HomeostasisState,
    HormoneDose,
    ensure_physiology_genes,
)

OUT = REPO_ROOT / "tests" / "golden" / "homeostasis_step_main.json"
N_CASES = 400


def h(x: float) -> str:
    return float(x).hex()


def serialize(res) -> dict:
    so = res.state_out
    return {
        "state_out": {
            "turn": so.turn,
            "atp_stock": h(so.atp_stock),
            "toxic_load": h(so.toxic_load),
            "cdr": so.cell_danger_response,
            "collapse": so.homeostatic_collapse,
            "doses": [[d.hormone, h(d.level), d.applied_turn, d.delay_turns] for d in so.doses],
        },
        "cost": [h(res.cost.ionic), h(res.cost.synthesis), h(res.cost.detox)],
        "cost_demanded": [h(res.cost_demanded.ionic), h(res.cost_demanded.synthesis), h(res.cost_demanded.detox)],
        "scalars": {
            k: h(getattr(res, k))
            for k in (
                "atp_synthesized",
                "synthesis_gain",
                "detox_rate",
                "toxic_influx",
                "toxic_drained",
                "transcriptional_attenuation",
                "energetic_strain",
                "synthesis_capacity",
                "cytokine_gain",
                "survival_penalty",
                "atp_deficit",
                "toxic_overflow",
            )
        },
        "occupancy": {k: h(v) for k, v in res.hormone.occupancy.items()},
        "warnings": list(res.warnings),
    }


def cases():
    rng = np.random.default_rng(20261210)
    hormones = sorted(HORMONES)
    for i in range(N_CASES):
        turn0 = int(rng.integers(0, 40))
        doses = []
        for _ in range(int(rng.integers(0, 4))):
            hn = hormones[int(rng.integers(0, 3))]
            applied = int(rng.integers(max(0, turn0 - 10), turn0 + 1))
            doses.append([hn, float(rng.uniform(0.05, 1.0)), applied, int(rng.integers(0, 6))])
        new = []
        if rng.random() < 0.3:
            hn = hormones[int(rng.integers(0, 3))]
            new.append([hn, float(rng.uniform(0.05, 1.0)), turn0 + 1, int(rng.integers(0, 6))])
        # mezcla de regimenes: reposo, normal, extremo
        scale = [0.0, 1.0, 5.0][i % 3]
        yield {
            "profile": ["HEK293T", "K562", "none"][i % 3 if i % 7 else 2],
            "state": {
                "turn": turn0,
                "atp_stock": float(rng.uniform(0, 1)),
                "toxic_load": float(rng.uniform(0, 1)),
                "doses": doses,
            },
            "inputs": {
                "residual_magnitude": float(rng.uniform(0, 40) * scale),
                "charge_transfer_pc": float(rng.uniform(0, 300) * scale),
                "phototoxicity": float(min(1.0, rng.uniform(0, 0.6) * scale)),
                "chemical_burden": float(rng.uniform(0, 1.5) * scale),
                "boss_damage": float(rng.uniform(0, 0.5) * scale),
            },
            "new_doses": new,
        }


def build_engine(name: str, profiles: dict) -> CellularHomeostasisEngine:
    return CellularHomeostasisEngine(profiles[name] if name in profiles else {"TP53": 5.0})


def state_from(c: dict) -> HomeostasisState:
    s = c["state"]
    return HomeostasisState(
        turn=s["turn"],
        atp_stock=s["atp_stock"],
        toxic_load=s["toxic_load"],
        doses=tuple(HormoneDose(*d) for d in s["doses"]),
    )


def main() -> None:
    path = REPO_ROOT / "shared_data" / "basal_profiles.json"
    ensure_physiology_genes(path)
    profiles = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in cases():
        eng = build_engine(c["profile"], profiles)
        res = eng.step(state_from(c), **c["inputs"], new_doses=[HormoneDose(*d) for d in c["new_doses"]])
        out.append({"case": c, "expected": serialize(res)})
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(out)} casos -> {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
