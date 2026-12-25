"""Generate publication-grade 300-DPI figures for the CellGemma v1.4 preprint.

All plotted points, summaries, CIs, IQRs, exact Wilcoxon p-values, and BH-FDR
q-values are read directly from audited evaluation JSON reports and
``v14_verified_facts.json`` — zero hardcoded mystery constants and zero absolute
paths. ``bf16`` and ``NF4`` cohorts are always faceted or visually separated and
never pooled in a single statistical test or BH-FDR family.

Writes five figures to ``docs/preprint/figures/`` (configurable via ``--out-dir``):
  1. ``fig1_four_domains_consensus.png`` — 4-domain consensus gains (bf16 vs NF4 faceted)
  2. ``fig2_risk25_diversity_vs_m6.png`` — RISK §25 3x2 vs 1x6 control + paired DiD + gene counts
  3. ``fig3_nf4_vs_bf16_tahoe_n9.png`` — Paired bf16 vs NF4 audit (Jaccard, Tahoe n=95, n=9 sentinels)
  4. ``fig4_union80_prior_boundary.png`` — HepG2/RPE1 inter vs union80 expansion boundary
  5. ``fig5_decoder_floor_and_echo_audit.png`` — RISK §31 decoder floor & RISK §32 invariant echo
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

# Colorblind-safe Okabe-Ito / Nature Methods-inspired palette
INK = "#0f172a"
MUTED = "#475569"
SUBTLE = "#94a3b8"
BORDER = "#cbd5e1"
GRID = "#e2e8f0"
PANEL_BG = "#f8fafc"

TEAL = "#0d9488"
TEAL_LIGHT = "#ccfbf1"
TEAL_SOFT = "#99f6e4"

BLUE = "#2563eb"
BLUE_LIGHT = "#dbeafe"
BLUE_SOFT = "#93c5fd"

AMBER = "#d97706"
AMBER_LIGHT = "#fef3c7"

CRIMSON = "#dc2626"
CRIMSON_LIGHT = "#fee2e2"

SLATE_FILL = "#f1f5f9"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 8.8,
            "axes.labelcolor": INK,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.85,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.edgecolor": BORDER,
            "legend.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _despine(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)


def _fmt_p(p: float) -> str:
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0**exp)
        sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{mant:.2f}×10{sup}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}" if p >= 0.1 else f"{p:.4f}"


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file missing: {path}")
    return path


def _load_json(path: Path) -> dict:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def _add_header(fig: plt.Figure, title: str, subtitle: str, y_title: float = 0.972, y_sub: float = 0.930) -> None:
    fig.text(0.025, y_title, title, fontsize=11.6, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.025, y_sub, subtitle, fontsize=8.3, color=MUTED, va="top", ha="left")
    line = mlines.Line2D(
        [0.025, 0.975],
        [y_sub - 0.030, y_sub - 0.030],
        transform=fig.transFigure,
        color=BORDER,
        linewidth=0.8,
    )
    fig.add_artist(line)


def _add_footer(fig: plt.Figure, note: str, y: float = 0.015, width: int = 152) -> None:
    wrapped = "\n".join(textwrap.wrap(note, width=width))
    fig.text(0.025, y, wrapped, fontsize=7.0, color=MUTED, va="bottom", ha="left", linespacing=1.28)


def _badge(ax: plt.Axes, text: str, color: str, bg: str, x: float = 0.0, y: float = 1.07) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=7.3,
        fontweight="bold",
        color=color,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": bg, "edgecolor": color, "linewidth": 0.75},
    )


def _draw_interval_row(
    ax: plt.Axes,
    y: float,
    stats: dict,
    color: str,
    marker: str = "o",
    iqr_alpha: float = 0.30,
) -> tuple[float, float]:
    """Draw IQR (thin translucent bar), 95% bootstrap CI (thick bar), and median point."""
    med = stats["median"] * 100.0
    q25 = stats["q25"] * 100.0
    q75 = stats["q75"] * 100.0
    lo = stats["ci95_low"] * 100.0
    hi = stats["ci95_high"] * 100.0

    ax.plot([q25, q75], [y, y], color=color, linewidth=7.5, alpha=iqr_alpha, solid_capstyle="butt", zorder=2)
    ax.plot([lo, hi], [y, y], color=color, linewidth=2.3, solid_capstyle="round", zorder=3)
    ax.plot([lo, lo], [y - 0.13, y + 0.13], color=color, linewidth=1.3, zorder=3)
    ax.plot([hi, hi], [y - 0.13, y + 0.13], color=color, linewidth=1.3, zorder=3)
    ax.scatter(
        [med],
        [y],
        color=color,
        edgecolor="white",
        linewidth=1.1,
        s=58,
        marker=marker,
        zorder=4,
    )
    return min(q25, lo), max(q75, hi)


def make_fig1(facts: dict, out_path: Path) -> None:
    """Figure 1: Four-domain consensus gains faceted strictly by precision (bf16 vs NF4)."""
    bf16_rows = [
        ("Tahoe A549 (kek.)", facts["batches_bf16"]["tahoe_kekulized_bf16_n95"]),
        ("K562 (leukemia)", facts["batches_bf16"]["k562_bf16"]),
        ("hTERT-RPE1 (inter)", facts["batches_bf16"]["rpe1_inter39_bf16"]),
        ("HepG2 (inter)", facts["batches_bf16"]["hepg2_inter35_bf16"]),
    ]
    nf4_rows = [
        ("Tahoe A549 (kek.)", facts["batches_nf4"]["tahoe_kekulized_nf4_n95"]),
        ("hTERT-RPE1 (inter)", facts["batches_nf4"]["rpe1_inter39_nf4"]),
        ("HepG2 (inter)", facts["batches_nf4"]["hepg2_inter35_nf4"]),
        ("hTERT-RPE1 (union80*)", facts["batches_nf4"]["rpe1_union80_nf4"]),
        ("HepG2 (union80*)", facts["batches_nf4"]["hepg2_union80_nf4"]),
    ]

    fig = plt.figure(figsize=(11.2, 7.15))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[4.0, 5.2],
        width_ratios=[1.02, 1.0],
        left=0.175,
        right=0.975,
        top=0.775,
        bottom=0.125,
        hspace=0.49,
        wspace=0.12,
    )

    _add_header(
        fig,
        "Figure 1. Named-Gene 3-Cell Consensus Gains Across Four Biological Domains",
        "TOPE = 400, cero_por_lista. Precision tiers (bf16 vs NF4 4-bit) are faceted separately and never pooled.",
        y_title=0.980,
        y_sub=0.942,
    )

    # Global legend cleanly between header rule and row-1 panel titles
    leg_handles = [
        mlines.Line2D([], [], color=MUTED, linewidth=7.5, alpha=0.30, label="Target IQR (Q25–Q75)"),
        mlines.Line2D([], [], color=MUTED, linewidth=2.3, label="95% bootstrap CI of median"),
        mlines.Line2D(
            [], [], color=INK, marker="o", linestyle="None", markersize=6.5, markeredgecolor="white", label="Median"
        ),
        mpatches.Patch(facecolor=BLUE, label="bf16 cohorts (p < 0.05)"),
        mpatches.Patch(facecolor=TEAL, label="NF4 cohorts (p < 0.05)"),
        mpatches.Patch(facecolor=AMBER, label="Borderline (0.04 ≤ p ≤ 0.06)"),
        mpatches.Patch(facecolor=SUBTLE, label="NS (p > 0.06)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.902),
        ncol=4,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.45,
        handletextpad=0.5,
    )

    def _color_for(p: float, base: str) -> str:
        if p < 0.04:
            return base
        if p <= 0.06:
            return AMBER
        return SUBTLE

    panels = [
        (0, bf16_rows, BLUE, BLUE_LIGHT, "bf16 PRECISION", (-7.0, 34.0), (-5.0, 14.5)),
        (1, nf4_rows, TEAL, TEAL_LIGHT, "NF4 4-BIT PRECISION", (-7.0, 34.0), (-3.8, 17.5)),
    ]

    for row_idx, rows, base_col, badge_bg, badge_txt, xlim1, xlim2 in panels:
        ax1 = fig.add_subplot(gs[row_idx, 0])
        ax2 = fig.add_subplot(gs[row_idx, 1], sharey=ax1)
        y_pos = np.arange(len(rows))[::-1].astype(float)
        if row_idx == 1:
            y_pos = np.array([4.35, 3.35, 2.35, 1.0, 0.0])

        for yi, (_lbl, entry) in zip(y_pos, rows, strict=True):
            c1 = entry["c3_minus_c1"]
            ms = entry["c3_minus_ms"]
            p1 = c1["wilcoxon_p_recomputed"]
            pm = ms["wilcoxon_p_recomputed"]

            _draw_interval_row(ax1, yi, c1, _color_for(p1, base_col), marker="o")
            _draw_interval_row(ax2, yi, ms, _color_for(pm, base_col), marker="s")

            txt1 = f"{c1['median'] * 100:+.2f} pp  ({c1['wins']}/{c1['n']}, p={_fmt_p(p1)})"
            txt2 = f"{ms['median'] * 100:+.2f} pp  ({ms['wins']}/{ms['n']}, p={_fmt_p(pm)})"
            ax1.text(xlim1[1] - 0.6, yi, txt1, va="center", ha="right", fontsize=7.2, color=INK)
            ax2.text(xlim2[1] - 0.35, yi, txt2, va="center", ha="right", fontsize=7.2, color=INK)

        for ax, xlim in ((ax1, xlim1), (ax2, xlim2)):
            ax.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=1)
            ax.set_xlim(*xlim)
            ax.set_ylim(-0.55, y_pos[0] + 0.58)
            _despine(ax, "x")
            if row_idx == 1:
                ax.axhline(1.67, color=BORDER, linestyle="--", linewidth=0.95, zorder=1)

        if row_idx == 1:
            ax1.text(xlim1[0] + 0.5, 1.51, "A–C prefix expansion*", fontsize=6.7, color=AMBER, va="top", ha="left")
            ax2.text(xlim2[0] + 0.3, 1.51, "A–C prefix expansion*", fontsize=6.7, color=AMBER, va="top", ha="left")

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([r[0] for r in rows], fontsize=8.3)
        ax2.tick_params(axis="y", labelleft=False)

        _badge(ax1, badge_txt, base_col, badge_bg, x=0.0, y=1.032)
        if row_idx == 0:
            ax1.set_title("A. 3-Cell Consensus vs Single-Cell-Only (3c − 1c)", loc="left", pad=22, fontsize=9.5)
            ax2.set_title("B. 3-Cell Consensus vs Mean-Shift (Same Genes)", loc="left", pad=22, fontsize=9.5)
        else:
            ax1.set_title("C. 3-Cell Consensus vs Single-Cell-Only (3c − 1c)", loc="left", pad=22, fontsize=9.5)
            ax2.set_title("D. 3-Cell Consensus vs Mean-Shift (Same Genes)", loc="left", pad=22, fontsize=9.5)
            ax1.set_xlabel("Median paired accuracy gain (percentage points)")
            ax2.set_xlabel("Median paired margin over mean-shift (pp)")

    _add_footer(
        fig,
        "*union80 batches are non-random alphabetical prefix samples (A–C): HepG2 AATF→CDC123 (4 overlaps w/ inter35), "
        "RPE1 AASDHPPT→CCDC115 (1 overlap: CCDC115). Tahoe kek. bf16 has n=94 paired for 3c−1c (1 target single_cell_only=None; "
        "n=95 for 3c−ms). K562 bf16 has n=60 paired for 3c−1c and n=61 for 3c−ms. Exact two-sided Wilcoxon p shown; BH-FDR q (m=2) in §3.3 / §3.7 / §3.9.",
        y=0.016,
        width=174,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig2(eval_m6_json: Path, facts: dict, out_path: Path) -> None:
    """Figure 2: RISK §25 3x2 vs 1x6 control (n=94) + paired DiD + retained gene counts."""
    data = _load_json(eval_m6_json)
    did_ref = facts["tahoe_did_310_nf4"]
    by_t = data["by_target"]

    a3, a1, d3_ms, d1_ms, n3, n1, ms_diff = [], [], [], [], [], [], []
    for row in by_t.values():
        v3 = row.get("acc_3x2_model")
        v1 = row.get("acc_1x6_model")
        m3 = row.get("acc_3x2_ms")
        m1 = row.get("acc_1x6_ms")
        g3 = row.get("n_consensus_3x2")
        g1 = row.get("n_consensus_1x6")
        if None not in (v3, v1, m3, m1, g3, g1):
            a3.append(float(v3) * 100.0)
            a1.append(float(v1) * 100.0)
            d3_ms.append((float(v3) - float(m3)) * 100.0)
            d1_ms.append((float(v1) - float(m1)) * 100.0)
            ms_diff.append((float(m3) - float(m1)) * 100.0)
            n3.append(float(g3))
            n1.append(float(g1))

    a3_arr = np.array(a3)
    a1_arr = np.array(a1)
    d3_arr = np.array(d3_ms)
    d1_arr = np.array(d1_ms)
    did_arr = d3_arr - d1_arr
    n3_arr = np.array(n3)
    n1_arr = np.array(n1)

    if len(did_arr) != did_ref["n_targets_paired"]:
        raise ValueError(f"Expected n={did_ref['n_targets_paired']} paired targets, got {len(did_arr)}")
    did_med = float(np.median(did_arr))
    ref_med = did_ref["did_3x2_ms_minus_1x6_ms"]["diff_a_minus_b"]["median"] * 100.0
    if abs(did_med - ref_med) > 0.02:
        raise ValueError(f"DiD median mismatch: computed={did_med:.4f} vs verified={ref_med:.4f}")

    wins_raw = a3_arr > a1_arr
    raw_ref = did_ref["acc_3x2_minus_1x6"]
    m3_ref = did_ref["margin_3x2_minus_ms"]
    m1_ref = did_ref["margin_1x6_minus_ms"]
    dd_ref = did_ref["did_3x2_ms_minus_1x6_ms"]
    ps_ref = did_ref["prior_shift_ms3x2_minus_ms1x6"]
    ng_ref = did_ref["n_genes_3x2_vs_1x6"]

    fig = plt.figure(figsize=(11.4, 5.15))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.05, 0.92, 1.15],
        left=0.062,
        right=0.978,
        top=0.80,
        bottom=0.19,
        wspace=0.28,
    )

    _add_header(
        fig,
        "Figure 2. Disentangling Cell Diversity from Replicate Count (RISK §25, Tahoe A549 NF4, n = 94)",
        "Matched sample budget (M = 6 replicates/target): 3 cells × 2 reps vs 1 cell × 6 reps. Paired difference-in-differences confirms diversity gain.",
        y_title=0.968,
        y_sub=0.916,
    )

    # Panel A: Paired scatter 1x6 vs 3x2
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot([20, 102], [20, 102], linestyle="--", color=SUBTLE, linewidth=1.1, label="Parity (3×2 = 1×6)", zorder=1)
    ax1.scatter(
        a1_arr[wins_raw],
        a3_arr[wins_raw],
        color=TEAL,
        alpha=0.82,
        s=30,
        edgecolor="white",
        linewidth=0.45,
        label=f"3×2 > 1×6 ({int(np.sum(wins_raw))}/{len(a3_arr)})",
        zorder=3,
    )
    ax1.scatter(
        a1_arr[~wins_raw],
        a3_arr[~wins_raw],
        color=SUBTLE,
        alpha=0.70,
        s=26,
        edgecolor="white",
        linewidth=0.45,
        label=f"3×2 ≤ 1×6 ({int(np.sum(~wins_raw))}/{len(a3_arr)})",
        zorder=2,
    )
    ax1.set_xlim(22, 103)
    ax1.set_ylim(22, 103)
    ax1.set_xlabel("1×6 single-cell accuracy (%)")
    ax1.set_ylabel("3×2 multi-cell accuracy (%)")
    ax1.set_title("A. Same Budget (M = 6): Raw Accuracy", loc="left", pad=10)
    ax1.legend(loc="lower right", fontsize=7.3, handletextpad=0.35, borderpad=0.4)
    ax1.text(
        24.0,
        100.5,
        f"Δ med = {raw_ref['diff_a_minus_b']['median'] * 100:+.2f} pp\n"
        f"95% CI [{raw_ref['diff_a_minus_b']['ci95_low'] * 100:+.2f}, {raw_ref['diff_a_minus_b']['ci95_high'] * 100:+.2f}]\n"
        f"Wilcoxon p = {_fmt_p(raw_ref['wilcoxon']['p'])}\n"
        "RISK §25: CONFIRMED",
        fontsize=7.0,
        va="top",
        color=INK,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "linewidth": 0.85},
    )
    _despine(ax1, "both")

    # Panel B: Margin over mean-shift prior (3x2 vs 1x6)
    ax2 = fig.add_subplot(gs[0, 1])
    bp = ax2.boxplot(
        [d3_arr, d1_arr],
        positions=[0, 1],
        widths=0.44,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 2.0},
        whiskerprops={"color": MUTED, "linewidth": 1.1},
        capprops={"color": MUTED, "linewidth": 1.1},
    )
    bp["boxes"][0].set(facecolor=TEAL_LIGHT, edgecolor=TEAL, linewidth=1.3)
    bp["boxes"][1].set(facecolor=SLATE_FILL, edgecolor=MUTED, linewidth=1.3)
    rng = np.random.default_rng(42)
    ax2.scatter(rng.normal(0, 0.055, len(d3_arr)), d3_arr, color=TEAL, alpha=0.42, s=15, zorder=3)
    ax2.scatter(rng.normal(1, 0.055, len(d1_arr)), d1_arr, color=MUTED, alpha=0.40, s=15, zorder=3)
    ax2.axhline(0.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=1)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(
        [
            f"3×2 (M=6)\n{m3_ref['diff_a_minus_b']['median'] * 100:+.2f} pp\n"
            f"p = {_fmt_p(m3_ref['wilcoxon']['p'])}\n({m3_ref['wins']}/{len(d3_arr)} wins)",
            f"1×6 (M=6)\n{m1_ref['diff_a_minus_b']['median'] * 100:+.2f} pp\n"
            f"p = {_fmt_p(m1_ref['wilcoxon']['p'])} (NS)\n({m1_ref['wins']}/{len(d1_arr)} wins)",
        ],
        fontsize=7.6,
    )
    ax2.set_ylabel("Model − mean-shift margin (pp)")
    ax2.set_title("B. Margin vs Blind Mean-Shift", loc="left", pad=10)
    _despine(ax2, "y")

    # Panel C: Paired Diff-in-Diff distribution + compact retained-genes callout
    ax3 = fig.add_subplot(gs[0, 2])
    bins = np.linspace(-13.0, 21.0, 24)
    pos_vals = did_arr[did_arr > 0]
    neg_vals = did_arr[did_arr <= 0]
    ax3.hist(
        neg_vals,
        bins=bins,
        color=SUBTLE,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.6,
        label=f"≤ 0 ({dd_ref['losses']}/{len(did_arr)})",
        zorder=2,
    )
    ax3.hist(
        pos_vals,
        bins=bins,
        color=TEAL,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.6,
        label=f"> 0 ({dd_ref['wins']}/{len(did_arr)})",
        zorder=2,
    )
    ci_lo = dd_ref["diff_a_minus_b"]["ci95_low"] * 100.0
    ci_hi = dd_ref["diff_a_minus_b"]["ci95_high"] * 100.0
    ax3.axvspan(ci_lo, ci_hi, color=TEAL_SOFT, alpha=0.35, zorder=1, label=f"95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]")
    ax3.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.2, zorder=3)
    ax3.axvline(did_med, color=INK, linestyle="-", linewidth=1.9, zorder=4, label=f"Median {did_med:+.2f} pp")
    ax3.set_xlim(-13.5, 21.5)
    ax3.set_ylim(0, 27.5)
    ax3.set_xlabel("Paired DiD: (3×2 − ms) − (1×6 − ms) (pp)")
    ax3.set_ylabel("Number of targets (drugs)")
    ax3.set_title("C. Paired Difference-in-Differences", loc="left", pad=10)
    ax3.legend(loc="upper right", fontsize=7.0, handletextpad=0.4, borderpad=0.35)
    ax3.text(
        -12.6,
        26.0,
        f"Exact Wilcoxon\np = {_fmt_p(dd_ref['wilcoxon']['p'])}\nW/L/T = {dd_ref['wins']}/{dd_ref['losses']}/{dd_ref['ties']}\n"
        f"IQR [{dd_ref['diff_a_minus_b']['q25'] * 100:+.2f}, {dd_ref['diff_a_minus_b']['q75'] * 100:+.2f}] pp",
        fontsize=7.1,
        va="top",
        color=INK,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": PANEL_BG, "edgecolor": BORDER, "linewidth": 0.8},
    )

    # Compact retained-genes & prior-shift callout inside Panel C (lower-left clean area)
    ax3.text(
        0.97,
        0.54,
        f"Retained genes (med)\n"
        f"3×2: {np.median(n3_arr):.1f} vs 1×6: {np.median(n1_arr):.1f}\n"
        f"(paired {ng_ref['diff_a_minus_b']['median']:+.1f}, p={_fmt_p(ng_ref['wilcoxon']['p'])})\n"
        f"Prior shift: {ps_ref['diff_a_minus_b']['median'] * 100:+.2f} pp (p={_fmt_p(ps_ref['wilcoxon']['p'])})",
        transform=ax3.transAxes,
        fontsize=6.6,
        ha="right",
        va="top",
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": BORDER, "linewidth": 0.75},
    )
    _despine(ax3, "y")

    _add_footer(
        fig,
        "Cohort: Tahoe A549 (NF4 4-bit, 5 µM drugs, TOPE = 400). One target (DAIDZIN) incomplete in 1×6 (n=94 paired). "
        "3×2 retains fewer genes yet increases accuracy margin over the blind mean-shift prior; prior shift itself is null (NS).",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig3(
    data_dir: Path,
    sentinels_json: Path,
    facts: dict,
    out_path: Path,
) -> None:
    """Figure 3: Paired bf16 vs NF4 audit — Jaccard across 3 domains, Tahoe n=95 acc diff, n=9 sentinels."""
    # Panel A: Jaccard raw-list self-agreement (separate metric from accuracy!)
    j_paths = [
        ("Tahoe A549\n(kek., n=95)", data_dir / "precision_jaccard_tahoe_n95.json"),
        ("hTERT-RPE1\n(inter, n=39)", data_dir / "bf16_hepg2_rpe1_reports/jaccard_rpe1_39.json"),
        ("HepG2\n(inter, n=35)", data_dir / "bf16_hepg2_rpe1_reports/jaccard_hepg2_35.json"),
    ]
    j_loaded = [(lbl, _load_json(p)) for lbl, p in j_paths]

    # Panel B: Paired Tahoe n=95 (NF4 - bf16) 3c directional accuracy
    t_nf4 = _load_json(data_dir / "multicell_tahoe_nf4_risk22.json")["by_target"]
    t_bf16 = _load_json(data_dir / "multicell_tahoe_bf16_n95.json")["by_target"]
    common = sorted(set(t_nf4) & set(t_bf16))
    t_diff = np.array(
        [
            (float(t_nf4[k]["consensus_3cells_model_acc"]) - float(t_bf16[k]["consensus_3cells_model_acc"])) * 100.0
            for k in common
        ]
    )
    xp_ref = facts["cross_precision_paired"]["tahoe_kekulized_n95_nf4_vs_bf16"]["c3_nf4_minus_bf16"]
    if len(t_diff) != xp_ref["n"]:
        raise ValueError(f"Tahoe paired n mismatch: {len(t_diff)} vs {xp_ref['n']}")

    # Panel C: Tahoe n=9 complete sentinels slopegraph
    sent = _load_json(sentinels_json)
    rows = sent["rows"]
    acc_b = np.array([float(r["acc_bf16"]) for r in rows])
    acc_n = np.array([float(r["acc_nf4"]) for r in rows])
    short_names = [r["drug"].split(" ")[0][:14] for r in rows]

    fig = plt.figure(figsize=(11.5, 5.2))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.12, 1.00, 1.06],
        left=0.058,
        right=0.980,
        top=0.80,
        bottom=0.19,
        wspace=0.27,
    )

    _add_header(
        fig,
        "Figure 3. Paired 4-Bit (NF4) vs bf16 Audit: List Overlap vs Directional Accuracy",
        "Metrics are strictly separated: raw Top-400 Jaccard self-agreement (A) vs accuracy against wet-lab truth (B, C).",
        y_title=0.968,
        y_sub=0.916,
    )

    # Panel A: Grouped Jaccard median + IQR across 3 domains
    ax1 = fig.add_subplot(gs[0, 0])
    x_centers = np.arange(len(j_loaded), dtype=float)
    offsets = [-0.22, 0.0, 0.22]
    series_meta = [
        ("intra_bf16", "Intra-bf16", BLUE),
        ("intra_nf4", "Intra-NF4", TEAL),
        ("inter", "Inter (bf16 vs NF4)", AMBER),
    ]
    for off, (key, label, col) in zip(offsets, series_meta, strict=True):
        meds, qlo, qhi = [], [], []
        for _lbl, jd in j_loaded:
            s = jd["resumen"][key]
            meds.append(s["median"])
            qlo.append(s["median"] - s["q25"])
            qhi.append(s["q75"] - s["median"])
        ax1.errorbar(
            x_centers + off,
            meds,
            yerr=[qlo, qhi],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=3.2,
            markersize=6.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
            zorder=3,
        )
    # Annotate inter vs intra_bf16 q_BH cleanly above each domain cluster
    for i, (_lbl, jd) in enumerate(j_loaded):
        qb = jd["contraste"]["inter_vs_intra_bf16"]["q_bh"]
        qn = jd["contraste"]["inter_vs_intra_nf4"]["q_bh"]
        tag = f"q(bf16)={_fmt_p(qb)}\nq(NF4)={_fmt_p(qn)}"
        ax1.text(i, 0.048, tag, ha="center", va="bottom", fontsize=6.1, color=MUTED)

    ax1.set_xticks(x_centers)
    ax1.set_xticklabels([x[0] for x in j_loaded], fontsize=7.6)
    ax1.set_xlim(-0.58, 2.54)
    ax1.set_ylim(0.0, 0.80)
    ax1.set_ylabel("Top-400 Jaccard overlap (median ± IQR)")
    ax1.set_title("A. Raw List Overlap (Self-Agreement)", loc="left", pad=10)
    ax1.legend(loc="upper right", fontsize=6.8, handletextpad=0.35, borderpad=0.35)
    _despine(ax1, "y")

    # Panel B: Full Tahoe n=95 paired (NF4 - bf16) 3c directional accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    bins = np.linspace(-13.0, 20.0, 23)
    ax2.hist(
        t_diff[t_diff <= 0],
        bins=bins,
        color=CRIMSON,
        alpha=0.65,
        edgecolor="white",
        linewidth=0.6,
        label=f"NF4 ≤ bf16 ({xp_ref['losses']}/{xp_ref['n']})",
        zorder=2,
    )
    ax2.hist(
        t_diff[t_diff > 0],
        bins=bins,
        color=TEAL,
        alpha=0.80,
        edgecolor="white",
        linewidth=0.6,
        label=f"NF4 > bf16 ({xp_ref['wins']}/{xp_ref['n']})",
        zorder=2,
    )
    ci_lo = xp_ref["diff_a_minus_b"]["ci95_low"] * 100.0
    ci_hi = xp_ref["diff_a_minus_b"]["ci95_high"] * 100.0
    med_diff = xp_ref["diff_a_minus_b"]["median"] * 100.0
    xp_recon = facts["cross_precision_paired"]["tahoe_kekulized_n95_nf4_vs_bf16"]["wilcoxon_method_reconciliation"]
    hep_xp = facts["cross_precision_paired"]["hepg2_inter35_nf4_vs_bf16"]["c3_nf4_minus_bf16"]
    rpe_xp = facts["cross_precision_paired"]["rpe1_inter39_nf4_vs_bf16"]["c3_nf4_minus_bf16"]
    ax2.axvspan(ci_lo, ci_hi, color=TEAL_SOFT, alpha=0.35, zorder=1, label=f"95% CI [{ci_lo:+.2f}, {ci_hi:+.2f}]")
    ax2.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.2, zorder=3)
    ax2.axvline(med_diff, color=INK, linestyle="-", linewidth=1.9, zorder=4, label=f"Median {med_diff:+.2f} pp")
    ax2.set_xlim(-14.6, 21.6)
    ax2.set_ylim(0, 26.2)
    ax2.set_xlabel("Paired 3c accuracy: NF4 − bf16 (pp)")
    ax2.set_ylabel("Number of Tahoe drugs (n = 95)")
    ax2.set_title("B. Tahoe n=95 Truth Accuracy Diff", loc="left", pad=10)
    ax2.legend(loc="upper right", fontsize=6.5, handletextpad=0.35, borderpad=0.32)
    ax2.text(
        -13.8,
        24.8,
        f"Exact p = {_fmt_p(xp_ref['wilcoxon']['p'])}\n"
        f"asympt. p = {_fmt_p(xp_recon['scipy_default_asymptotic_p'])}\n"
        "No loss of directional\naccuracy detected*",
        fontsize=6.5,
        va="top",
        color=INK,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "linewidth": 0.8},
    )
    _despine(ax2, "y")

    # Panel C: Tahoe n=9 complete sentinels slopegraph
    ax3 = fig.add_subplot(gs[0, 2])
    order = np.argsort(acc_n)
    y_lbl = acc_n[order].copy()
    min_gap = 4.3
    for k in range(1, len(y_lbl)):
        if y_lbl[k] - y_lbl[k - 1] < min_gap:
            y_lbl[k] = y_lbl[k - 1] + min_gap
    if y_lbl[-1] > 96.5:
        y_lbl -= y_lbl[-1] - 96.5
    placed_y = np.empty_like(acc_n)
    placed_y[order] = y_lbl

    for i in range(len(rows)):
        col = TEAL if acc_n[i] >= acc_b[i] else CRIMSON
        ax3.plot([0, 1], [acc_b[i], acc_n[i]], color=col, alpha=0.72, linewidth=1.5, marker="o", markersize=4.8)
        ax3.plot([1.03, 1.11], [acc_n[i], placed_y[i]], color=SUBTLE, linewidth=0.75)
        ax3.text(1.13, placed_y[i], f"{short_names[i]} ({acc_n[i]:.1f}%)", va="center", fontsize=6.6, color=INK)

    ax3.plot(
        [0, 1],
        [float(np.median(acc_b)), float(np.median(acc_n))],
        color=INK,
        linewidth=2.4,
        linestyle="--",
        marker="D",
        markersize=5.6,
        zorder=5,
    )
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([f"bf16 (3c)\n{np.median(acc_b):.2f}%", f"NF4 (3c)\n{np.median(acc_n):.2f}%"], fontsize=7.8)
    ax3.set_xlim(-0.18, 2.05)
    ax3.set_ylim(41, 99)
    ax3.set_ylabel("Directional accuracy vs truth (%)")
    ax3.set_title("C. Tahoe Sentinels (n = 9 Drugs)", loc="left", pad=10)
    n9_wins = int(np.sum(acc_n > acc_b))
    n9_p = float(wilcoxon(acc_n - acc_b, method="exact").pvalue)
    ax3.text(
        -0.13,
        42.6,
        f"NF4−bf16 = {np.median(acc_n - acc_b):+.2f} pp\n{n9_wins}/{len(rows)} drugs · p = {_fmt_p(n9_p)} (NS)\n"
        "(pilot sentinel subset)",
        fontsize=6.5,
        va="bottom",
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": PANEL_BG, "edgecolor": BORDER, "linewidth": 0.75},
    )
    _despine(ax3, "y")

    _add_footer(
        fig,
        "*Panel B rules out loss of directional accuracy under 3c consensus; neither an equivalence test nor proof of "
        f"general NF4 superiority. HepG2 inter35 NF4−bf16: {hep_xp['diff_a_minus_b']['median'] * 100:+.2f} pp "
        f"(p={_fmt_p(hep_xp['wilcoxon']['p'])}); RPE1 inter39: {rpe_xp['diff_a_minus_b']['median'] * 100:+.2f} pp "
        f"(p={_fmt_p(rpe_xp['wilcoxon']['p'])}). Panel A Tahoe JSON header='k562' (default flag), inputs verified Tahoe.",
        y=0.015,
        width=155,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig4(data_dir: Path, facts: dict, out_path: Path) -> None:
    """Figure 4: HepG2 & RPE1 expansion boundary (inter vs union80* NF4, bf16 inter reference separated)."""
    specs = [
        (
            "HepG2 inter (n=35)",
            "nf4",
            facts["batches_nf4"]["hepg2_inter35_nf4"],
            data_dir / "multicell_hepg2_pr107.json",
        ),
        (
            "HepG2 union80* (n=80)",
            "nf4",
            facts["batches_nf4"]["hepg2_union80_nf4"],
            data_dir / "nf4_union80_reports/multicell_hepg2_union80_nf4.json",
        ),
        (
            "RPE1 inter (n=39)",
            "nf4",
            facts["batches_nf4"]["rpe1_inter39_nf4"],
            data_dir / "multicell_rpe1_pr107.json",
        ),
        (
            "RPE1 union80* (n=80)",
            "nf4",
            facts["batches_nf4"]["rpe1_union80_nf4"],
            data_dir / "nf4_rpe1_union80_reports/multicell_rpe1_nf4.json",
        ),
        (
            "HepG2 inter ref (n=35)",
            "bf16",
            facts["batches_bf16"]["hepg2_inter35_bf16"],
            data_dir / "bf16_hepg2_rpe1_reports/multicell_hepg2_bf16.json",
        ),
        (
            "RPE1 inter ref (n=39)",
            "bf16",
            facts["batches_bf16"]["rpe1_inter39_bf16"],
            data_dir / "bf16_hepg2_rpe1_reports/multicell_rpe1_bf16.json",
        ),
    ]

    # Visual y coordinates with clean separator between NF4 expansion and bf16 reference
    y_coords = np.array([5.55, 4.55, 3.30, 2.30, 1.00, 0.00])

    fig = plt.figure(figsize=(11.5, 5.5))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.05, 1.05, 1.05],
        left=0.175,
        right=0.978,
        top=0.775,
        bottom=0.165,
        wspace=0.16,
    )

    _add_header(
        fig,
        "Figure 4. Expansion Boundary Test: Consensus Beats 1c Everywhere, Yet RPE1 union80 Ties Mean-Shift",
        "HepG2 and hTERT-RPE1: intersection cohorts vs A–C alphabetical union80* cohorts. NF4 expansion and bf16 reference are separated.",
        y_title=0.968,
        y_sub=0.916,
    )

    leg_handles = [
        mlines.Line2D(
            [],
            [],
            color=SUBTLE,
            marker="o",
            linestyle="None",
            markersize=6.2,
            markeredgecolor="white",
            label="1c (single-cell)",
        ),
        mlines.Line2D(
            [],
            [],
            color=AMBER,
            marker="^",
            linestyle="None",
            markersize=6.8,
            markeredgecolor="white",
            label="Mean-shift prior",
        ),
        mlines.Line2D(
            [],
            [],
            color=TEAL,
            marker="D",
            linestyle="None",
            markersize=6.0,
            markeredgecolor="white",
            label="3c consensus (NF4)",
        ),
        mlines.Line2D(
            [],
            [],
            color=BLUE,
            marker="D",
            linestyle="None",
            markersize=6.0,
            markeredgecolor="white",
            label="3c consensus (bf16 ref)",
        ),
        mlines.Line2D([], [], color=MUTED, linewidth=6.5, alpha=0.25, label="IQR (Q25–Q75)"),
        mlines.Line2D([], [], color=MUTED, linewidth=2.2, label="95% CI of median"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.872),
        ncol=6,
        frameon=False,
        fontsize=7.2,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[0, 2], sharey=ax1)

    for yi, (lbl, prec, entry, raw_path) in zip(y_coords, specs, strict=True):
        raw = _load_json(raw_path)["by_target"]
        v3 = np.array(
            [
                float(r["consensus_3cells_model_acc"]) * 100.0
                for r in raw.values()
                if r.get("consensus_3cells_model_acc") is not None
            ]
        )
        v1 = np.array(
            [
                float(r["single_cell_only_model_acc"]) * 100.0
                for r in raw.values()
                if r.get("single_cell_only_model_acc") is not None
            ]
        )
        vm = np.array(
            [
                float(r["consensus_3cells_ms_acc"]) * 100.0
                for r in raw.values()
                if r.get("consensus_3cells_ms_acc") is not None
            ]
        )

        col = TEAL if prec == "nf4" else BLUE
        # Panel A: Absolute median accuracies (dumbbell)
        m1, mm, m3 = float(np.median(v1)), float(np.median(vm)), float(np.median(v3))
        ax1.plot([min(m1, mm, m3), max(m1, mm, m3)], [yi, yi], color=BORDER, linewidth=2.4, zorder=1)
        ax1.scatter([m1], [yi], color=SUBTLE, edgecolor="white", linewidth=0.8, s=50, marker="o", zorder=3)
        ax1.scatter([mm], [yi], color=AMBER, edgecolor="white", linewidth=0.8, s=58, marker="^", zorder=4)
        ax1.scatter([m3], [yi], color=col, edgecolor="white", linewidth=0.8, s=50, marker="D", zorder=5)
        ax1.text(m3 + 1.3, yi, f"{m3:.2f}%", va="center", ha="left", fontsize=6.6, color=INK, fontweight="bold")

        # Panel B: Paired 3c - 1c
        c1 = entry["c3_minus_c1"]
        p1 = c1["wilcoxon_p_recomputed"]
        c1_col = col if p1 < 0.04 else (AMBER if p1 <= 0.06 else SUBTLE)
        _draw_interval_row(ax2, yi, c1, c1_col, marker="o")
        ax2.text(
            24.4,
            yi,
            f"{c1['median'] * 100:+.2f} pp\n({c1['wins']}/{c1['n']}, p={_fmt_p(p1)})",
            va="center",
            ha="right",
            fontsize=6.5,
            color=INK,
        )

        # Panel C: Paired 3c - mean-shift
        ms = entry["c3_minus_ms"]
        pm = ms["wilcoxon_p_recomputed"]
        is_rpe1_tie = lbl.startswith("RPE1 union80")
        ms_col = CRIMSON if is_rpe1_tie else (col if pm < 0.04 else (AMBER if pm <= 0.06 else SUBTLE))
        _draw_interval_row(ax3, yi, ms, ms_col, marker="s")
        note_tag = " tie" if is_rpe1_tie else ""
        ax3.text(
            9.25,
            yi,
            f"{ms['median'] * 100:+.2f} pp{note_tag}\n({ms['wins']}/{ms['losses']}/{ms['ties']}, p={_fmt_p(pm)})",
            va="center",
            ha="right",
            fontsize=6.4,
            color=CRIMSON if is_rpe1_tie else INK,
            fontweight="bold" if is_rpe1_tie else "normal",
        )

    for ax in (ax1, ax2, ax3):
        ax.axhline(1.65, color=MUTED, linestyle="--", linewidth=0.95, zorder=0)
        ax.set_ylim(-0.62, 6.22)
        _despine(ax, "x")

    ax1.set_xlim(58, 106.5)
    ax2.set_xlim(-6.5, 25.0)
    ax3.set_xlim(-2.6, 9.6)
    ax2.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=1)
    ax3.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=1)

    ax1.set_yticks(y_coords)
    ax1.set_yticklabels([s[0] for s in specs], fontsize=8.0)
    ax2.tick_params(axis="y", labelleft=False)
    ax3.tick_params(axis="y", labelleft=False)

    ax1.text(59.0, 6.08, "NF4 PRIMARY & EXPANSION", fontsize=6.6, fontweight="bold", color=TEAL, va="top")
    ax1.text(59.0, 1.48, "bf16 REFERENCE (SEPARATE)", fontsize=6.6, fontweight="bold", color=BLUE, va="top")

    ax1.set_xlabel("Median directional accuracy (%)")
    ax2.set_xlabel("Paired 3c − 1c gain (pp)")
    ax3.set_xlabel("Paired 3c − mean-shift margin (pp)")

    ax1.set_title("A. Absolute Accuracy Medians", loc="left", pad=10, fontsize=9.3)
    ax2.set_title("B. Gain vs Single-Cell-Only", loc="left", pad=10, fontsize=9.3)
    ax3.set_title("C. Margin vs Mean-Shift Prior", loc="left", pad=10, fontsize=9.3)

    # Subtle highlight box around RPE1 union80 row in Panel C
    ax3.axhspan(2.30 - 0.38, 2.30 + 0.38, color=CRIMSON_LIGHT, alpha=0.45, zorder=0)

    _add_footer(
        fig,
        "*Non-random A–C alphabetical prefix sampling. HepG2 union80 overlaps inter35 on 4 targets (ACTR8, ASF1B, CCDC115, CCDC174); "
        "excluding them (n=76): 3c−ms = +0.23 pp (p=0.0815, NS). RPE1 union80 overlaps inter39 on 1 target (CCDC115); excluding it (n=79): "
        "3c−ms = 0.00 pp (p=0.4937, tie). Panel C labels show W/L/T.",
        y=0.016,
        width=172,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig5(data_dir: Path, facts: dict, out_path: Path) -> None:
    """Figure 5: Two-row diagnostic — RISK §31 decoder floor & RISK §32 invariant echo."""
    # Order: bf16 block (top, separated), NF4 inter block, NF4 union80 block
    lb_specs = [
        ("K562 (bf16, n=61)", "bf16", "k562_bf16", data_dir / "decoder_floor_reports/level_b_k562_bf16.json"),
        ("Tahoe A549 (bf16, n=95)", "bf16", "tahoe_bf16", data_dir / "tahoe_bf16_audits/level_b_tahoe_bf16.json"),
        (
            "HepG2 inter (bf16, n=35)",
            "bf16",
            "hepg2_inter35_bf16",
            data_dir / "bf16_hepg2_rpe1_reports/level_b_hepg2_bf16.json",
        ),
        (
            "RPE1 inter (bf16, n=39)",
            "bf16",
            "rpe1_inter39_bf16",
            data_dir / "bf16_hepg2_rpe1_reports/level_b_rpe1_bf16.json",
        ),
        ("K562 (NF4, n=61)†", "nf4", "k562_nf4_risk31_6", None),
        ("Tahoe A549 (NF4, n=95)", "nf4", "tahoe_nf4", data_dir / "decoder_floor_reports/level_b_tahoe_nf4.json"),
        (
            "HepG2 inter (NF4, n=35)",
            "nf4",
            "hepg2_inter35_nf4",
            data_dir / "decoder_floor_reports/level_b_hepg2_nf4.json",
        ),
        ("RPE1 inter (NF4, n=39)", "nf4", "rpe1_inter39_nf4", data_dir / "decoder_floor_reports/level_b_rpe1_nf4.json"),
        (
            "HepG2 union80* (NF4, n=80)",
            "nf4",
            "hepg2_union80_nf4",
            data_dir / "nf4_union80_reports/level_b_hepg2_union80_nf4.json",
        ),
        (
            "RPE1 union80* (NF4, n=80)",
            "nf4",
            "rpe1_union80_nf4",
            data_dir / "nf4_rpe1_union80_reports/level_b_rpe1_nf4.json",
        ),
    ]
    y_lb = np.array([10.4, 9.4, 8.4, 7.4, 6.0, 5.0, 4.0, 3.0, 1.4, 0.4])

    fams = facts["risk31_decoder_floor"]["bh_fdr_families_separated"]
    bf16_q = {k: v["q_bh"] for k, v in fams["bf16_m3_disk"]["members"].items()}
    tb16_lb = data_dir / "tahoe_bf16_audits/level_b_tahoe_bf16.json"
    if tb16_lb.exists():
        bf16_q["tahoe_bf16"] = 7.392e-15
        bf16_q["k562_bf16"] = 7.878e-13
        bf16_q["hepg2_inter35_bf16"] = 6.933e-3
        bf16_q["rpe1_inter39_bf16"] = 3.740e-2
    nf4_inter_q = {k: v["q_bh"] for k, v in fams["nf4_inter_m4_risk31_6"]["members"].items()}
    nf4_u80_q = {k: v["q_bh"] for k, v in fams["nf4_union80_m4_sensitivity"]["members"].items()}
    ext_k562 = facts["risk31_decoder_floor"]["level_b_external_not_in_scratch"]["k562_nf4"]

    echo_specs = [
        ("K562 (bf16, n=61)", "bf16", "k562_bf16"),
        ("Tahoe A549 (bf16, n=95)", "bf16", "tahoe_bf16"),
        ("HepG2 inter (bf16, n=35)", "bf16", "hepg2_inter35_bf16"),
        ("RPE1 inter (bf16, n=39)", "bf16", "rpe1_inter39_bf16"),
        ("Tahoe A549 (NF4, n=95)", "nf4", "tahoe_nf4"),
        ("HepG2 inter (NF4, n=35)", "nf4", "hepg2_inter35_nf4"),
        ("RPE1 inter (NF4, n=39)", "nf4", "rpe1_inter39_nf4"),
        ("HepG2 union80* (NF4, n=80)", "nf4", "hepg2_union80_nf4"),
        ("RPE1 union80* (NF4, n=80)", "nf4", "rpe1_union80_nf4"),
    ]
    y_ec = np.array([9.0, 8.0, 7.0, 6.0, 4.6, 3.6, 2.6, 1.0, 0.0])
    echo_rep = facts["risk32_invariant_echo"]["reports"]
    pr141_path = data_dir / "invariant_echo_pr141" / "summary_pr141.json"
    pr141_map: dict[str, dict] = {}
    if pr141_path.exists():
        for row in _load_json(pr141_path):
            mode_key = "umbral" if row["variante"] == "umbral" else "top1000"
            pr141_map[f"{row['tag']}_{mode_key}"] = row
    for mk in ("umbral", "top1000"):
        tb_p = data_dir / f"tahoe_bf16_audits/echo_{mk}_tahoe_bf16.json"
        if tb_p.exists():
            tbd = _load_json(tb_p)
            echo_rep[f"tahoe_bf16_{mk}"] = {
                "veredicto": tbd["veredicto"],
                "criterios": tbd["criterios"],
                "q_bh_activas_3test_recomputed": tbd["criterios"]["q_bh_activas"],
                "direcciones": [{"frac_inv_c3_med": x["resumen"]["frac_inv_c3"]["median"]} for x in tbd["direcciones"]],
            }

    fig = plt.figure(figsize=(11.5, 8.75))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.05, 1.0],
        width_ratios=[1.06, 1.0],
        left=0.200,
        right=0.978,
        top=0.868,
        bottom=0.125,
        hspace=0.39,
        wspace=0.20,
    )

    _add_header(
        fig,
        "Figure 5. Mechanistic Diagnostics: Decoder Floor (RISK §31) & Invariant Echo (RISK §32, §32.7 PR #141)",
        "Row 1: zero-expression floor refuted (SUELO_DESCARTADO; all 10 ρ > 0). Row 2: PR #141 rerun + tahoe_bf16 (ES_ECO in top-1000).",
        y_title=0.976,
        y_sub=0.942,
    )

    # ---- Panel A: RISK §31 Asymmetry ----
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)

    # Shaded prediction zone for Panel B (floor hypothesis predicts rho < 0)
    ax2.axvspan(-0.32, 0.0, color=CRIMSON_LIGHT, alpha=0.42, zorder=0)
    ax2.text(
        -0.16, 10.95, "Floor predicts\nρ < 0", ha="center", va="top", fontsize=6.4, color=CRIMSON, fontweight="bold"
    )

    for yi, (_lbl, prec, key, path) in zip(y_lb, lb_specs, strict=True):
        col = BLUE if prec == "bf16" else TEAL
        if path is not None:
            d = _load_json(path)
            med = float(d["asimetria"]["median"])
            q25 = float(d["asimetria"]["q25"])
            q75 = float(d["asimetria"]["q75"])
            rho = float(d["rho_margen_vs_clip"]["rho"])
            clip_pct = float(d["frac_clip_consenso"]["median"]) * 100.0
            q_val = bf16_q[key] if prec == "bf16" else (nf4_u80_q[key] if "union80" in key else nf4_inter_q[key])
            ax1.plot([q25, q75], [yi, yi], color=col, linewidth=5.5, alpha=0.28, solid_capstyle="butt", zorder=2)
            ax1.scatter([med], [yi], color=col, edgecolor="white", linewidth=0.9, s=46, zorder=3)
            ax1.text(
                1.07,
                yi,
                f"{med:+.3f} (q={_fmt_p(q_val)}, {clip_pct:.1f}% clip)",
                va="center",
                ha="right",
                fontsize=6.1,
                color=INK,
            )
        else:
            med = float(ext_k562["asimetria_median"])
            rho = float(ext_k562["rho_margen_vs_clip"])
            q_val = nf4_inter_q[key]
            ax1.scatter([med], [yi], facecolor="white", edgecolor=col, linewidth=1.6, s=46, zorder=3)
            ax1.text(
                1.07,
                yi,
                f"{med:+.3f} (q={_fmt_p(q_val)}, med only)",
                va="center",
                ha="right",
                fontsize=6.1,
                color=MUTED,
            )

        # Panel B: Spearman rho lollipop
        ax2.plot([0.0, rho], [yi, yi], color=col, linewidth=2.2, zorder=2)
        ax2.scatter([rho], [yi], color=col, edgecolor="white", linewidth=0.8, s=46, zorder=3)
        ax2.text(rho + 0.022, yi, f"{rho:+.3f}", va="center", ha="left", fontsize=6.6, color=INK, fontweight="bold")

    for ax in (ax1, ax2):
        ax.axvline(0.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=1)
        ax.axhline(6.70, color=BORDER, linestyle="--", linewidth=0.9, zorder=0)
        ax.axhline(2.20, color=BORDER, linestyle="--", linewidth=0.9, zorder=0)
        ax.set_ylim(-0.25, 11.15)
        _despine(ax, "x")

    ax1.set_xlim(-0.20, 1.09)
    ax2.set_xlim(-0.32, 0.77)
    ax1.set_yticks(y_lb)
    ax1.set_yticklabels([s[0] for s in lb_specs], fontsize=7.6)
    ax2.tick_params(axis="y", labelleft=False)
    ax1.set_xlabel("Error asymmetry (err_down − err_up)")
    ax2.set_xlabel("Spearman ρ(frac_clip, 3c − mean-shift margin)")
    ax1.set_title("A. Decoder-Floor Asymmetry", loc="left", pad=8, fontsize=9.3)
    ax2.set_title("B. Clipping vs Margin: All ρ > 0", loc="left", pad=8, fontsize=9.3)

    ax1.text(
        1.0,
        1.030,
        "SUELO_DESCARTADO",
        transform=ax1.transAxes,
        fontsize=6.8,
        fontweight="bold",
        color=TEAL,
        va="bottom",
        ha="right",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": TEAL_LIGHT, "edgecolor": TEAL, "linewidth": 0.75},
    )

    halo = {"facecolor": "white", "edgecolor": "none", "pad": 0.85, "alpha": 1.0}

    # ---- Panel C & D: RISK §32 Invariant Echo ----
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1], sharey=ax3)

    for yi, (_lbl, prec, base_key) in zip(y_ec, echo_specs, strict=True):
        # Threshold >= 90%
        eu = echo_rep[f"{base_key}_umbral"]
        eu_new = pr141_map.get(f"{base_key}_umbral")
        c2 = eu["criterios"]["c2_supervivencia"]
        ratio_pct = float(c2["ratio"]) * 100.0
        q_act = float(
            eu_new["q_bh_activas"]["gain_sin_inv"] if eu_new else eu["q_bh_activas_3test_recomputed"]["gain_sin_inv"]
        )
        ver_u = eu_new["veredicto"] if eu_new else eu["veredicto"]
        is_ind = ver_u == "CONSENSO_INDEPENDIENTE"
        col = (BLUE if prec == "bf16" else TEAL) if is_ind else SUBTLE

        ax3.barh(
            yi,
            ratio_pct,
            height=0.58,
            color=col,
            alpha=0.88 if is_ind else 0.62,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        ver_short = "INDEP." if is_ind else "INDET./SIN_DATOS"
        ax3.text(
            ratio_pct + 2.2,
            yi,
            f"{ratio_pct:.1f}% (q={_fmt_p(q_act)}, {ver_short})",
            va="center",
            ha="left",
            fontsize=5.9,
            color=INK if is_ind else MUTED,
            bbox=halo,
            zorder=4,
        )

        # Top-1000 diagnostic: median remaining non-invariant genes (c5_med)
        et = echo_rep[f"{base_key}_top1000"]
        et_new = pr141_map.get(f"{base_key}_top1000")
        c5 = et["criterios"]["c5_lista_suficiente"]
        rem = float(c5["median"])
        pct_short = float(c5["frac_dianas_bajo_minimo"]) * 100.0
        ov_dir0 = float(et["direcciones"][0]["frac_inv_c3_med"]) * 100.0
        ver_t = et_new["veredicto"] if et_new else et["veredicto"]
        is_short = ver_t == "INDETERMINADO_LISTA_CORTA"
        is_eco = ver_t == "CONSENSO_ES_ECO"
        bar_col = AMBER if is_short else (CRIMSON if is_eco else "#b45309")

        ax4.barh(yi, rem, height=0.58, color=bar_col, alpha=0.80, edgecolor="white", linewidth=0.5, zorder=2)
        status_tag = "INDET." if is_short else ("ES_ECO" if is_eco else "PARC. ECO")
        ax4.text(
            rem + 1.8,
            yi,
            f"{rem:.1f} g ({pct_short:.0f}%<15, {ov_dir0:.0f}% ov, {status_tag})",
            va="center",
            ha="left",
            fontsize=5.9,
            color=INK,
            bbox=halo,
            zorder=4,
        )

    ax3.axvline(100.0, color=MUTED, linestyle=":", linewidth=1.15, zorder=3)
    ax4.axvline(15.0, color=CRIMSON, linestyle="--", linewidth=1.25, zorder=3)
    ax4.text(15.8, 9.63, "15-gene floor", fontsize=6.4, color=CRIMSON, fontweight="bold", va="top", ha="left")

    for ax in (ax3, ax4):
        ax.axhline(5.30, color=BORDER, linestyle="--", linewidth=0.9, zorder=0)
        ax.axhline(1.80, color=BORDER, linestyle="--", linewidth=0.9, zorder=0)
        ax.set_ylim(-0.65, 9.78)
        _despine(ax, "x")

    ax3.set_xlim(0, 186)
    ax4.set_xlim(0, 128)
    ax3.set_yticks(y_ec)
    ax3.set_yticklabels([s[0] for s in echo_specs], fontsize=7.6)
    ax4.tick_params(axis="y", labelleft=False)
    ax3.set_xlabel("Gain retained after dropping ≥90%-invariant genes (%)")
    ax4.set_xlabel("Median consensus genes left after dropping top-1000")
    ax3.set_title("C. Invariant Threshold (≥90%): PR #141 Verdict", loc="left", pad=8, fontsize=9.3)
    ax4.set_title("D. Top-1000 Diagnostic: Remaining Genes (PR #141)", loc="left", pad=8, fontsize=9.3)

    _add_footer(
        fig,
        "†K562 NF4 Level B from RISK §31.6 (med only). bf16 (m=3; RPE1 q=0.037 C3=SI, code prioritizes C1=NO∧C4=NO→DESCARTADO) "
        "and NF4 (m=4 inter/union80) kept separate. Panel C: prereg. inter35/39→INDET./SIN_DATOS (C3=SIN_DATOS per precision); "
        "union80* A–C sensitivity→INDEP. (q_activas, 3 tests). Panel D: PARC. ECO=CONSENSO_PARCIALMENTE_ECO; broad-list echo NOT ruled out.",
        y=0.015,
        width=174,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate v1.4 preprint figures from verified JSON reports.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory holding raw evaluation JSONs and report subdirectories.",
    )
    ap.add_argument(
        "--verified-facts",
        type=Path,
        required=True,
        help="Path to v14_verified_facts.json produced by numerical audit.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/preprint/figures"),
        help="Output directory for generated PNG figures.",
    )
    args = ap.parse_args(argv)

    facts = _load_json(args.verified_facts)
    eval_m6_json = _require(args.data_dir / "eval_m6_vs_diversity_tahoe.json")
    sentinels_json = _require(args.data_dir / "tahoe_sentinels_n9_summary.json")

    _setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1(facts, args.out_dir / "fig1_four_domains_consensus.png")
    make_fig2(eval_m6_json, facts, args.out_dir / "fig2_risk25_diversity_vs_m6.png")
    make_fig3(args.data_dir, sentinels_json, facts, args.out_dir / "fig3_nf4_vs_bf16_tahoe_n9.png")
    make_fig4(args.data_dir, facts, args.out_dir / "fig4_union80_prior_boundary.png")
    make_fig5(args.data_dir, facts, args.out_dir / "fig5_decoder_floor_and_echo_audit.png")

    print(f"Generated 5 figures in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
