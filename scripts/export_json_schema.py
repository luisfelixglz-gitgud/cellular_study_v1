"""Genera los JSON Schema que consume el cliente del juego (Unity/Godot/TS)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biolab.contracts import PlayerAction, SimulationState

OUT = Path(__file__).resolve().parents[1] / "schema"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for model, name in ((PlayerAction, "player_action"), (SimulationState, "simulation_state")):
        s = model.model_json_schema(mode="serialization")
        s["$id"] = f"https://biolab.local/schema/{name}-1.0.0.json"
        s["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        path = OUT / f"{name}.schema.json"
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{path}  ({len(s.get('$defs', {}))} defs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
