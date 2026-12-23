"""Unit tests for scripts/audit_workflow.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts import audit_workflow as aw


def _write_target_json(run_dir: Path, target: str, precision: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "target": target,
        "precision": precision,
        "replicates": [],
    }
    (run_dir / f"{target}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_build_commands_includes_dual_echo_and_optional_pair(tmp_path: Path) -> None:
    cmds = aw.build_commands(
        python_exe="python",
        dataset="hepg2",
        precision="nf4",
        run_dir=tmp_path / "nf4",
        truth_bulk=tmp_path / "truth.h5ad",
        out_dir=tmp_path / "out",
        controls_json=tmp_path / "ctrl.json",
        pseudobulk="mean_of_log",
        pair_dir=tmp_path / "bf16",
    )
    names = [n for n, _ in cmds]
    assert names == [
        "multicell_consensus",
        "decoder_floor_level_b",
        "invariant_echo_umbral",
        "invariant_echo_top1000",
        "precision_jaccard_paired",
    ]
    pair_cmd = dict(cmds)["precision_jaccard_paired"]
    assert pair_cmd[pair_cmd.index("--bf16-dir") + 1] == str(tmp_path / "bf16")
    assert pair_cmd[pair_cmd.index("--nf4-dir") + 1] == str(tmp_path / "nf4")


def test_dry_run_accepts_homogeneous_batch(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run_nf4"
    _write_target_json(run_dir, "AATF", "nf4")
    truth = tmp_path / "truth.h5ad"
    truth.write_bytes(b"abc")
    rc = aw.main(
        [
            "--dataset",
            "hepg2",
            "--precision",
            "nf4",
            "--run-dir",
            str(run_dir),
            "--truth-bulk",
            str(truth),
            "--out-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "[dry-run] dataset=hepg2 precision=nf4 n_json=1" in out
    assert "invariant_echo_top1000" in out


def test_refuses_precision_mismatch(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run_bf16"
    _write_target_json(run_dir, "AATF", "bf16")
    truth = tmp_path / "truth.h5ad"
    truth.write_bytes(b"abc")
    rc = aw.main(
        [
            "--dataset",
            "hepg2",
            "--precision",
            "nf4",
            "--run-dir",
            str(run_dir),
            "--truth-bulk",
            str(truth),
            "--out-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "no coincide" in capsys.readouterr().err


def test_refuses_same_precision_pair_dir(tmp_path: Path, capsys) -> None:
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    _write_target_json(run_a, "AATF", "nf4")
    _write_target_json(run_b, "AATF", "nf4")
    truth = tmp_path / "truth.h5ad"
    truth.write_bytes(b"abc")
    rc = aw.main(
        [
            "--dataset",
            "hepg2",
            "--precision",
            "nf4",
            "--run-dir",
            str(run_a),
            "--pair-dir",
            str(run_b),
            "--truth-bulk",
            str(truth),
            "--out-dir",
            str(tmp_path / "out"),
            "--dry-run",
        ]
    )
    assert rc == 2
    assert "otra precision" in capsys.readouterr().err
