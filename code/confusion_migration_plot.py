"""Confusion-matrix sample migration plot: Baseline vs RaCo-KNN (TTA)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

# Top → bottom: TP, FN, TN, FP (matplotlib stacks bottom-up).
SEGMENT_COLORS = {
    "fp": "#E84A5F",
    "tp": "#479761",
    "fn": "#FFD460",
    "tn": "#4A707A",
}
STACK_BOTTOM_UP = ("fp", "tn", "fn", "tp")
STACK_TOP_DOWN = ("tp", "fn", "tn", "fp")
SEGMENT_LABELS = {
    "fp": "False positive",
    "tp": "True positive",
    "fn": "False negative",
    "tn": "True negative",
}

BAR_WIDTH = 0.52
LINK_ALPHA_CORRECTION = 0.20
LINK_ALPHA_STABLE = 0.12


def _assign_cells(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Map each sample to confusion cell: tn, fp, fn, tp."""
    pred = pred.astype(int)
    y = y.astype(int)
    out = np.empty(len(y), dtype="<U2")
    out[(pred == 0) & (y == 0)] = "tn"
    out[(pred == 1) & (y == 0)] = "fp"
    out[(pred == 0) & (y == 1)] = "fn"
    out[(pred == 1) & (y == 1)] = "tp"
    return out


def confusion_migration_counts(
    y: np.ndarray,
    p_base: np.ndarray,
    p_corr: np.ndarray,
    th_b: float,
    th_c: float,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=int).ravel()
    pred_b = (np.asarray(p_base, dtype=float).ravel() >= float(th_b)).astype(int)
    pred_c = (np.asarray(p_corr, dtype=float).ravel() >= float(th_c)).astype(int)
    cell_b = _assign_cells(pred_b, y)
    cell_c = _assign_cells(pred_c, y)
    n = int(len(y))

    baseline = {k: int((cell_b == k).sum()) for k in STACK_BOTTOM_UP}
    corrected = {k: int((cell_c == k).sum()) for k in STACK_BOTTOM_UP}

    transitions: dict[tuple[str, str], int] = {}
    for src in STACK_BOTTOM_UP:
        for dst in STACK_BOTTOM_UP:
            transitions[(src, dst)] = int(((cell_b == src) & (cell_c == dst)).sum())

    return {
        "n": n,
        "baseline": baseline,
        "corrected": corrected,
        "transitions": transitions,
        "recaptured_af": transitions[("fn", "tp")],
        "resolved_false_alarm": transitions[("fp", "tn")],
        "collateral_damage": transitions[("tp", "fn")],
        "new_false_alarm": transitions[("tn", "fp")],
    }


def _pct(count: int, total: int) -> float:
    return 100.0 * count / total if total else 0.0


def _segment_ranges(counts: dict[str, int], n: int) -> dict[str, tuple[float, float]]:
    ranges: dict[str, tuple[float, float]] = {}
    cum = 0.0
    for seg in STACK_BOTTOM_UP:
        h = _pct(counts[seg], n)
        ranges[seg] = (cum, cum + h)
        cum += h
    return ranges


def _flow_link(
    ax,
    x0: float,
    x1: float,
    y0_lo: float,
    y0_hi: float,
    y1_lo: float,
    y1_hi: float,
    *,
    color: str,
    alpha: float,
    bar_width: float = BAR_WIDTH,
) -> None:
    if y0_hi <= y0_lo or y1_hi <= y1_lo:
        return
    hw = bar_width / 2.0
    ax.add_patch(
        Polygon(
            [
                (x0 + hw, y0_lo),
                (x1 - hw, y1_lo),
                (x1 - hw, y1_hi),
                (x0 + hw, y0_hi),
            ],
            closed=True,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=2,
        )
    )


def _stack_bar(
    ax,
    x: float,
    counts: dict[str, int],
    n: int,
    *,
    bar_width: float = BAR_WIDTH,
    min_label_pct: float = 2.8,
    label_fontsize: float = 8,
    compact_label_pct: float = 6.0,
) -> dict[str, tuple[float, float]]:
    ranges = _segment_ranges(counts, n)
    for seg in STACK_BOTTOM_UP:
        lo, hi = ranges[seg]
        height = hi - lo
        if height <= 0:
            continue
        ax.bar(
            x,
            height,
            bottom=lo,
            width=bar_width,
            color=SEGMENT_COLORS[seg],
            edgecolor="white",
            linewidth=1.0,
            zorder=4,
        )
        pct = _pct(counts[seg], n)
        if height >= min_label_pct:
            # Thin segments: single-line count to keep TP/FN readable.
            if height < compact_label_pct:
                text = f"n={counts[seg]:,}"
                fs = max(5.0, label_fontsize - 1.0)
            else:
                text = f"n = {counts[seg]:,}\n({pct:.1f}%)"
                fs = label_fontsize
            ax.text(
                x,
                lo + height / 2.0,
                text,
                ha="center",
                va="center",
                fontsize=fs,
                color="white" if seg in ("fp", "tn") else "#1a1a1a",
                fontweight="medium",
                zorder=5,
                clip_on=False,
            )
    return ranges


def _draw_migration_flows(
    ax,
    transitions: dict[tuple[str, str], int],
    n: int,
    ranges_b: dict[str, tuple[float, float]],
    ranges_c: dict[str, tuple[float, float]],
    *,
    x0: float = 0.0,
    x1: float = 1.0,
) -> None:
    src_offset = {s: 0.0 for s in STACK_BOTTOM_UP}
    dst_offset = {d: 0.0 for d in STACK_BOTTOM_UP}

    # Stable flows first, then cross-migrations on top.
    flow_specs: list[tuple[str, str, float, str]] = []
    for src in STACK_BOTTOM_UP:
        for dst in STACK_BOTTOM_UP:
            cnt = transitions[(src, dst)]
            if cnt <= 0:
                continue
            if src == dst:
                flow_specs.append((src, dst, LINK_ALPHA_STABLE, "#888888"))
            else:
                flow_specs.append((src, dst, LINK_ALPHA_CORRECTION, SEGMENT_COLORS[dst]))

    for src, dst, alpha, color in flow_specs:
        cnt = transitions[(src, dst)]
        h = _pct(cnt, n)
        y0_lo = ranges_b[src][0] + src_offset[src]
        y0_hi = y0_lo + h
        y1_lo = ranges_c[dst][0] + dst_offset[dst]
        y1_hi = y1_lo + h
        src_offset[src] += h
        dst_offset[dst] += h

        _flow_link(ax, x0, x1, y0_lo, y0_hi, y1_lo, y1_hi, color=color, alpha=alpha)


def migration_legend_handles_labels() -> tuple[list, list[str]]:
    """TP / FN / TN / FP legend entries (top → bottom visual order)."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=SEGMENT_COLORS[s]) for s in STACK_TOP_DOWN]
    labels = [SEGMENT_LABELS[s] for s in STACK_TOP_DOWN]
    return handles, labels


def draw_confusion_migration_on_ax(
    ax,
    y: np.ndarray,
    p_base: np.ndarray,
    p_corr: np.ndarray,
    th_b: float,
    th_c: float,
    *,
    title: str | None = None,
    show_ylabel: bool = True,
    show_xticklabels: bool = True,
    label_fontsize: float = 8,
    tick_fontsize: float = 9,
    title_fontsize: float = 10,
    min_label_pct: float = 2.8,
    bar_width: float = BAR_WIDTH,
) -> dict[str, Any]:
    """Draw Baseline → RaCo-KNN migration onto an existing axes (no legend)."""
    stats = confusion_migration_counts(y, p_base, p_corr, th_b, th_c)
    n = stats["n"]
    ranges_b = _stack_bar(
        ax,
        0.0,
        stats["baseline"],
        n,
        bar_width=bar_width,
        min_label_pct=min_label_pct,
        label_fontsize=label_fontsize,
    )
    ranges_c = _stack_bar(
        ax,
        1.0,
        stats["corrected"],
        n,
        bar_width=bar_width,
        min_label_pct=min_label_pct,
        label_fontsize=label_fontsize,
    )
    _draw_migration_flows(ax, stats["transitions"], n, ranges_b, ranges_c)

    ax.set_xlim(-0.55, 1.55)
    # Slight headroom so thin top-of-bar (TP) count labels are not clipped.
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks([0.0, 1.0])
    if show_xticklabels:
        ax.set_xticklabels(["Baseline", "RaCo-KNN"], fontsize=tick_fontsize)
    else:
        ax.set_xticklabels([])
    if show_ylabel:
        ax.set_ylabel("Proportion of test cohort (%)", fontsize=tick_fontsize)
    else:
        ax.set_ylabel("")
    if title:
        ax.set_title(title, fontsize=title_fontsize, pad=8)
    ax.tick_params(axis="y", labelsize=tick_fontsize)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    return stats


def plot_confusion_migration(
    y: np.ndarray,
    p_base: np.ndarray,
    p_corr: np.ndarray,
    th_b: float,
    th_c: float,
    out_path: str,
    *,
    suptitle: str | None = None,
    apply_style: bool = True,
) -> dict[str, Any]:
    if apply_style:
        try:
            from draw_paper_final import apply_paper_style

            apply_paper_style()
        except ImportError:
            plt.rcParams.update(
                {
                    "font.family": "serif",
                    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                }
            )

    fig, ax = plt.subplots(figsize=(7.2, 7.5))
    title = suptitle or "Confusion-matrix sample migration (Baseline → RaCo-KNN)"
    stats = draw_confusion_migration_on_ax(
        ax,
        y,
        p_base,
        p_corr,
        th_b,
        th_c,
        title=title,
        show_ylabel=True,
        show_xticklabels=True,
        label_fontsize=8,
        tick_fontsize=10,
        title_fontsize=11,
    )
    ax.set_xticklabels(["Baseline Model", "RaCo-KNN Framework"], fontsize=10)
    handles, labels = migration_legend_handles_labels()
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=True)

    fig.tight_layout()
    root, _ = __import__("os").path.splitext(out_path)
    fig.savefig(root + ".pdf", dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)
    return stats
