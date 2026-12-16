"""Generate publication-grade 300-DPI figures for the CellGemma v1.1 preprint.

Reads verified JSON evaluation reports and writes three figures to
``docs/preprint/figures/``:
  1. ``fig1_four_domains_consensus.png`` — 4-domain consensus gains (3c vs 1c & 3c vs mean-shift)
  2. ``fig2_risk25_diversity_vs_m6.png`` — Preregistered RISK §25 paired control (3x2 vs 1x6, n=94)
  3. ``fig3_nf4_vs_bf16_tahoe_n9.png`` — Paired NF4 vs bf16 calibration on Tahoe (n=9 sentinels)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAVY = "#1e3a8a"
TEAL = "#0f766e"
SLATE = "#64748b"
AMBER = "#d97706"
CRIMSON = "#b91c1c"
GRID = "#e2e8f0"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#0f172a",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)


def make_fig1(out_path: Path) -> None:
    """Figure 1: Cross-domain 3-cell consensus gains (n = 229, BH-FDR m = 4)."""
    domains = [
        "Tahoe A549\n(drugs 5 µM, NF4, n=95)",
        "K562\n(leukaemia, bf16, n=60)",
        "hTERT-RPE1\n(healthy retina, NF4, n=39)",
        "HepG2\n(hepatoblastoma, NF4, n=35)",
    ]
    # Exact audited values from RISK §24.3 (bootstrap 5,000 resamples, seed=0)
    c3_1c = [
        (9.41, 5.88, 12.42, "73/95, q=8.05e-7", TEAL),
        (5.22, 2.14, 8.87, "44/60, q=4.84e-5", TEAL),
        (4.34, 0.55, 8.09, "27/39, q=0.0047", TEAL),
        (5.85, -0.51, 8.97, "22/35, q=0.0503", AMBER),
    ]
    c3_ms = [
        (1.69, 0.64, 3.18, "60/95, q=0.0055", NAVY),
        (1.11, 0.00, 2.33, "36/60, q=0.0087", NAVY),
        (0.24, 0.00, 1.27, "25/39, q=0.0140", NAVY),
        (0.00, -0.57, 0.48, "17/35, q=0.329 (NS)", SLATE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
    y = np.arange(len(domains))[::-1]

    for yi, (med, lo, hi, txt, col) in zip(y, c3_1c, strict=True):
        ax1.errorbar(
            med,
            yi,
            xerr=[[med - lo], [hi - med]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.2,
            capsize=4,
            markersize=7.5,
            zorder=3,
        )
        ax1.text(
            hi + 0.35,
            yi,
            f"{med:+.2f} pp\n({txt})",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#0f172a",
        )
    ax1.axvline(0.0, color="#475569", linestyle=":", linewidth=1.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(domains, fontsize=8.8)
    ax1.set_xlim(-2.2, 19.5)
    ax1.set_xlabel("Median paired directional accuracy gain (percentage points)")
    ax1.set_title("A. 3-Cell Consensus vs Single-Cell-Only (3c − 1c)")
    _clean_axes(ax1)

    for yi, (med, lo, hi, txt, col) in zip(y, c3_ms, strict=True):
        ax2.errorbar(
            med,
            yi,
            xerr=[[med - lo], [hi - med]],
            fmt="s",
            color=col,
            ecolor=col,
            elinewidth=2.2,
            capsize=4,
            markersize=7.0,
            zorder=3,
        )
        ax2.text(
            hi + 0.14,
            yi,
            f"{med:+.2f} pp\n({txt})",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#0f172a",
        )
    ax2.axvline(0.0, color="#475569", linestyle=":", linewidth=1.2)
    ax2.set_xlim(-1.2, 5.8)
    ax2.set_xlabel("Median paired margin over mean-shift (percentage points)")
    ax2.set_title("B. 3-Cell Consensus vs Mean-Shift (Exact Same Genes)")
    _clean_axes(ax2)

    fig.suptitle(
        "Figure 1. Named-Gene 3-Cell Consensus Filter Across Four Biological Domains (n = 229, TOPE = 400)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(eval_m6_json: Path, out_path: Path) -> None:
    """Figure 2: Preregistered RISK §25 paired control (3x2 vs 1x6 at M = 6, n = 94)."""
    data = json.loads(eval_m6_json.read_text(encoding="utf-8"))
    by_t = data["by_target"]
    a3, a1, d3_ms, d1_ms = [], [], [], []
    for row in by_t.values():
        v3 = row.get("acc_3x2_model")
        v1 = row.get("acc_1x6_model")
        m3 = row.get("acc_3x2_ms")
        m1 = row.get("acc_1x6_ms")
        if v3 is not None and v1 is not None:
            a3.append(float(v3) * 100.0)
            a1.append(float(v1) * 100.0)
        if v3 is not None and m3 is not None and v1 is not None and m1 is not None:
            d3_ms.append((float(v3) - float(m3)) * 100.0)
            d1_ms.append((float(v1) - float(m1)) * 100.0)

    a3_arr = np.array(a3)
    a1_arr = np.array(a1)
    wins = a3_arr > a1_arr

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    # Panel A: Paired scatter 1x6 vs 3x2
    ax1.plot([20, 100], [20, 100], linestyle="--", color="#64748b", linewidth=1.1, label="Parity (3×2 = 1×6)")
    ax1.scatter(
        a1_arr[wins],
        a3_arr[wins],
        color=TEAL,
        alpha=0.82,
        s=36,
        edgecolor="white",
        linewidth=0.5,
        label=f"3×2 > 1×6 ({int(np.sum(wins))}/94)",
    )
    ax1.scatter(
        a1_arr[~wins],
        a3_arr[~wins],
        color=SLATE,
        alpha=0.65,
        s=32,
        edgecolor="white",
        linewidth=0.5,
        label=f"3×2 ≤ 1×6 ({int(np.sum(~wins))}/94)",
    )
    ax1.set_xlim(22, 102)
    ax1.set_ylim(22, 102)
    ax1.set_xlabel("1 Cell × 6 Replicates directional accuracy (%)")
    ax1.set_ylabel("3 Cells × 2 Replicates directional accuracy (%)")
    ax1.set_title("A. Same Sample Size (M = 6): 3×2 Diversity vs 1×6 Single Cell")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.3)
    ax1.text(
        25,
        94,
        "Median (3×2 − 1×6) = +1.26 pp\n95% CI [+0.39, +2.41]\nWilcoxon p = 0.0223\nRISK §25: CONFIRMED",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f0fdfa", "edgecolor": TEAL, "linewidth": 0.9},
        va="top",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)

    # Panel B: Margin over blind mean-shift prior (3x2 vs 1x6)
    bp = ax2.boxplot(
        [d3_ms, d1_ms],
        positions=[0, 1],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0f172a", "linewidth": 2.0},
    )
    bp["boxes"][0].set(facecolor="#ccfbf1", edgecolor=TEAL, linewidth=1.4)
    bp["boxes"][1].set(facecolor="#f1f5f9", edgecolor=SLATE, linewidth=1.4)
    rng = np.random.default_rng(42)
    ax2.scatter(rng.normal(0, 0.05, len(d3_ms)), d3_ms, color=TEAL, alpha=0.45, s=18, zorder=3)
    ax2.scatter(rng.normal(1, 0.05, len(d1_ms)), d1_ms, color=SLATE, alpha=0.45, s=18, zorder=3)
    ax2.axhline(0.0, color="#475569", linestyle=":", linewidth=1.2)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(
        [
            "3 Cells × 2 Reps (M=6)\n+1.68 pp, 59/94\np = 0.0021",
            "1 Cell × 6 Reps (M=6)\n+0.52 pp, 50/94\np = 0.215 (NS)",
        ],
        fontsize=8.6,
    )
    ax2.set_ylabel("Consensus model − mean-shift accuracy (pp)")
    ax2.set_title("B. Only 3-Cell Diversity Beats the Blind Mean-Shift Prior")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)

    fig.suptitle(
        "Figure 2. Preregistered Control (RISK §25): Disentangling Cell Diversity from Replicate Count in Tahoe A549 (n = 94)",
        fontsize=10.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(sentinels_json: Path, out_path: Path) -> None:
    """Figure 3: Paired NF4 vs bf16 audit on n = 9 Tahoe drugs (Jaccard drift vs consensus accuracy)."""
    data = json.loads(sentinels_json.read_text(encoding="utf-8"))
    rows = data["rows"]

    ib = np.array([r["intra_bf16"] for r in rows])
    in4 = np.array([r["intra_nf4"] for r in rows])
    ix = np.array([r["inter"] for r in rows])
    acc_b = np.array([r["acc_bf16"] for r in rows])
    acc_n = np.array([r["acc_nf4"] for r in rows])
    short_names = [r["drug"].split(" ")[0][:15] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    # Panel A: Drug-level Jaccard (intra_bf16, intra_nf4, inter)
    x_pos = [0, 1, 2]
    for i in range(len(rows)):
        ax1.plot(x_pos, [ib[i], in4[i], ix[i]], color="#cbd5e1", linewidth=1.1, zorder=1)
    ax1.scatter(np.zeros(len(ib)), ib, color=NAVY, s=44, zorder=3, label=f"intra_bf16 (med={np.median(ib):.3f})")
    ax1.scatter(np.ones(len(in4)), in4, color=TEAL, s=44, zorder=3, label=f"intra_nf4 (med={np.median(in4):.3f})")
    ax1.scatter(np.full(len(ix), 2), ix, color=AMBER, s=44, zorder=3, label=f"inter bf16/NF4 (med={np.median(ix):.3f})")
    ax1.plot(
        x_pos,
        [np.median(ib), np.median(in4), np.median(ix)],
        color="#0f172a",
        linewidth=2.4,
        marker="D",
        markersize=6,
        zorder=4,
        label="Drug median",
    )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Intra-bf16", "Intra-NF4", "Inter\n(bf16 vs NF4)"])
    ax1.set_ylabel("Top-400 named-gene Jaccard overlap")
    ax1.set_ylim(0.0, 0.88)
    ax1.set_title("A. Raw List Overlap: Subtle Drug-Level Drift")
    ax1.text(
        0.48,
        0.03,
        "Paired drug-level Wilcoxon (n = 9):\ninter − intra_bf16 = −0.051 (p = 0.0078)\ninter − intra_nf4 = −0.047 (p = 0.203, NS)",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fffbeb", "edgecolor": AMBER, "linewidth": 0.9},
        va="bottom",
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)

    # Panel B: Truth directional accuracy after 3-cell consensus (bf16 vs NF4)
    order = np.argsort(acc_n)
    y_lbl = acc_n[order].copy()
    min_gap = 3.9
    for k in range(1, len(y_lbl)):
        if y_lbl[k] - y_lbl[k - 1] < min_gap:
            y_lbl[k] = y_lbl[k - 1] + min_gap
    if y_lbl[-1] > 96.5:
        y_lbl -= y_lbl[-1] - 96.5
    placed_y = np.empty_like(acc_n)
    placed_y[order] = y_lbl

    for i in range(len(rows)):
        col = TEAL if acc_n[i] >= acc_b[i] else CRIMSON
        ax2.plot([0, 1], [acc_b[i], acc_n[i]], color=col, alpha=0.72, linewidth=1.6, marker="o", markersize=5.5)
        ax2.plot([1.02, 1.09], [acc_n[i], placed_y[i]], color="#94a3b8", linewidth=0.75)
        ax2.text(
            1.11,
            placed_y[i],
            f"{short_names[i]} ({acc_n[i]:.1f}%)",
            va="center",
            fontsize=7.6,
            color="#1e293b",
        )
    ax2.plot(
        [0, 1],
        [np.median(acc_b), np.median(acc_n)],
        color="#0f172a",
        linewidth=2.6,
        linestyle="--",
        marker="D",
        markersize=6.5,
        zorder=5,
    )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"bf16 (3c)\nmed = {np.median(acc_b):.2f}%", f"NF4 4-bit (3c)\nmed = {np.median(acc_n):.2f}%"])
    ax2.set_xlim(-0.18, 1.78)
    ax2.set_ylim(37, 99)
    ax2.set_ylabel("Directional accuracy vs Tahoe-100M truth (%)")
    ax2.set_title("B. Consensus Accuracy vs Wet-Lab Truth: No Degradation")
    ax2.text(
        -0.13,
        39.0,
        "Median (NF4 − bf16) = +1.68 pp\n6/9 drugs, Wilcoxon p = 0.496 (NS)\nShared c3 sign agr = 94.4% · ρ = 0.974",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f0fdfa", "edgecolor": TEAL, "linewidth": 0.9},
        va="bottom",
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.8)

    fig.suptitle(
        "Figure 3. Paired 4-Bit (NF4) vs bf16 Calibration in Tahoe A549 (n = 9 Complete Drugs, 6 Replicates Each)",
        fontsize=10.6,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate v1.1 preprint figures.")
    ap.add_argument("--eval-m6-json", type=Path, required=True)
    ap.add_argument("--sentinels-n9-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("docs/preprint/figures"))
    args = ap.parse_args(argv)

    _setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(args.out_dir / "fig1_four_domains_consensus.png")
    make_fig2(args.eval_m6_json, args.out_dir / "fig2_risk25_diversity_vs_m6.png")
    make_fig3(args.sentinels_n9_json, args.out_dir / "fig3_nf4_vs_bf16_tahoe_n9.png")
    print("Generated 3 figures in", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
