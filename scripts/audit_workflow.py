"""Single-command, precision-safe audit workflow for virtual-cell holdout batches.

Chains the repository's verified CPU-only audit scripts in order:
  1. Homogeneity & provenance check (assert_homogeneous, git HEAD, truth SHA-256)
  2. multicell_consensus_filter.py (3c vs 1c vs mean-shift)
  3. decoder_floor_audit.py level-b (RISK §31)
  4. invariant_echo_audit.py audit --variante umbral (RISK §32)
  5. invariant_echo_audit.py audit --variante top (RISK §32, TOP_INV=1000)
  6. Optional: precision_jaccard_paired.py --pair-by cell (when --pair-dir is given)

Results for different precisions are never mixed into the same directory or JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biolab import run_dir as rd  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_commands(
    *,
    python_exe: str,
    dataset: str,
    precision: str,
    run_dir: Path,
    truth_bulk: Path,
    out_dir: Path,
    controls_json: Path | None = None,
    pseudobulk: str | None = None,
    pair_dir: Path | None = None,
) -> list[tuple[str, list[str]]]:
    """Construct the ordered list of audit steps without executing them."""
    tag = f"{dataset}_{precision}"
    common_extra: list[str] = []
    if controls_json is not None:
        common_extra.extend(["--controls-json", str(controls_json)])
    if pseudobulk is not None:
        common_extra.extend(["--pseudobulk", pseudobulk])

    scripts_dir = REPO_ROOT / "scripts"
    cmds: list[tuple[str, list[str]]] = [
        (
            "multicell_consensus",
            [
                python_exe,
                str(scripts_dir / "multicell_consensus_filter.py"),
                "--dataset",
                dataset,
                "--run-dir",
                str(run_dir),
                "--truth-bulk",
                str(truth_bulk),
                *common_extra,
                "--out",
                str(out_dir / f"multicell_{tag}.json"),
            ],
        ),
        (
            "decoder_floor_level_b",
            [
                python_exe,
                str(scripts_dir / "decoder_floor_audit.py"),
                "level-b",
                "--dataset",
                dataset,
                "--run-dir",
                str(run_dir),
                "--truth-bulk",
                str(truth_bulk),
                *common_extra,
                "--precision",
                precision,
                "--out",
                str(out_dir / f"level_b_{tag}.json"),
            ],
        ),
        (
            "invariant_echo_umbral",
            [
                python_exe,
                str(scripts_dir / "invariant_echo_audit.py"),
                "audit",
                "--dataset",
                dataset,
                "--variante",
                "umbral",
                "--run-dir",
                str(run_dir),
                "--truth-bulk",
                str(truth_bulk),
                *common_extra,
                "--precision",
                precision,
                "--out",
                str(out_dir / f"echo_umbral_{tag}.json"),
            ],
        ),
        (
            "invariant_echo_top1000",
            [
                python_exe,
                str(scripts_dir / "invariant_echo_audit.py"),
                "audit",
                "--dataset",
                dataset,
                "--variante",
                "top",
                "--run-dir",
                str(run_dir),
                "--truth-bulk",
                str(truth_bulk),
                *common_extra,
                "--precision",
                precision,
                "--out",
                str(out_dir / f"echo_top1000_{tag}.json"),
            ],
        ),
    ]

    if pair_dir is not None:
        if precision == "bf16":
            bf16_dir, nf4_dir = run_dir, pair_dir
        else:
            bf16_dir, nf4_dir = pair_dir, run_dir
        pair_extra = ["--controls-json", str(controls_json)] if controls_json is not None else []
        cmds.append(
            (
                "precision_jaccard_paired",
                [
                    python_exe,
                    str(scripts_dir / "precision_jaccard_paired.py"),
                    "--bf16-dir",
                    str(bf16_dir),
                    "--nf4-dir",
                    str(nf4_dir),
                    "--dataset",
                    dataset,
                    *pair_extra,
                    "--pair-by",
                    "cell",
                    "--out",
                    str(out_dir / f"jaccard_paired_{dataset}.json"),
                ],
            )
        )

    return cmds


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the full precision-safe CellGemma audit workflow.")
    p.add_argument("--dataset", required=True, help="Dataset name (e.g. k562, hepg2, rpe1, tahoe).")
    p.add_argument("--precision", required=True, choices=("bf16", "nf4"), help="Expected batch precision.")
    p.add_argument("--run-dir", type=Path, required=True, help="Directory of per-target JSONs (single precision).")
    p.add_argument("--truth-bulk", type=Path, required=True, help="Ground-truth .h5ad or .parquet file.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for reports and provenance.")
    p.add_argument("--controls-json", type=Path, default=None, help="Optional local controls_sample.json.")
    p.add_argument("--pseudobulk", choices=("mean_of_log", "log_of_mean"), default=None)
    p.add_argument("--pair-dir", type=Path, default=None, help="Optional matching directory in the other precision.")
    p.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 hashing of truth_bulk (faster dry checks).")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands and write no reports.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    paths = sorted(args.run_dir.glob("*.json"))
    if not paths:
        print(f"FALLO: no se encontraron JSON en {args.run_dir}", file=sys.stderr)
        return 2

    info = rd.assert_homogeneous(paths, _load_json)
    found_prec = info["precision"]
    if found_prec != args.precision:
        print(
            f"FALLO: --precision {args.precision!r} no coincide con el lote ({found_prec!r})",
            file=sys.stderr,
        )
        return 2

    if args.pair_dir is not None:
        pair_paths = sorted(args.pair_dir.glob("*.json"))
        if not pair_paths:
            print(f"FALLO: no se encontraron JSON en --pair-dir {args.pair_dir}", file=sys.stderr)
            return 2
        pair_prec = rd.assert_homogeneous(pair_paths, _load_json)["precision"]
        if pair_prec == found_prec:
            print(
                f"FALLO: --pair-dir debe ser de la otra precision (ambos son {found_prec!r})",
                file=sys.stderr,
            )
            return 2

    cmds = build_commands(
        python_exe=sys.executable,
        dataset=args.dataset,
        precision=args.precision,
        run_dir=args.run_dir,
        truth_bulk=args.truth_bulk,
        out_dir=args.out_dir,
        controls_json=args.controls_json,
        pseudobulk=args.pseudobulk,
        pair_dir=args.pair_dir,
    )

    if args.dry_run:
        print(f"[dry-run] dataset={args.dataset} precision={found_prec} n_json={len(paths)}")
        for name, cmd in cmds:
            print(f"  - {name}: {' '.join(cmd)}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_head": git_head(),
        "dataset": args.dataset,
        "precision": found_prec,
        "run_dir": str(args.run_dir),
        "n_target_jsons": len(paths),
        "truth_bulk": str(args.truth_bulk),
        "truth_bulk_sha256": None if args.skip_hash else sha256_file(args.truth_bulk),
        "controls_json": None if args.controls_json is None else str(args.controls_json),
        "pseudobulk": args.pseudobulk,
        "pair_dir": None if args.pair_dir is None else str(args.pair_dir),
        "steps": [name for name, _ in cmds],
    }
    prov_path = args.out_dir / f"provenance_{args.dataset}_{args.precision}.json"
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    for name, cmd in cmds:
        print(f"=== [{name}] ===")
        subprocess.run(cmd, check=True)

    print(f"Workflow completo -> {args.out_dir} (provenance: {prov_path.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
