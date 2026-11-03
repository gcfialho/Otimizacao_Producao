"""Static figures for the README (Matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from production_planning.compare import Comparison
from production_planning.plan import Plan

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3
CATEGORY_COLOR = {"meal": SERIES[0], "snack": SERIES[1], "dessert": SERIES[2]}
SHORT = {"Pão de queijo (12 unid)": "Pão de queijo", "Sanduíche natural": "Sanduíche"}


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def _figure(width: float, height: float) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    return fig, ax


def schedule(plan: Plan, title: str, path: Path) -> Path:
    """Horizontal stacked bars: one bar per day, one segment per batch."""
    inst = plan.instance
    fig, ax = _figure(10, 5.2)
    for day in range(inst.days):
        left = 0.0
        for name in plan.day_items(day):
            p = inst.names.index(name)
            width = float(inst.minutes[p])
            ax.barh(
                day,
                width,
                left=left,
                height=0.72,
                color=CATEGORY_COLOR.get(inst.products[p].category, TEXT_2),
                edgecolor=SURFACE,
                linewidth=2,
            )
            ax.text(
                left + width / 2,
                day,
                f"{SHORT.get(name, name)}\n{inst.units[p]} u · {width:.0f} min",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white",
            )
            left += width
    ax.axvline(inst.capacity, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(inst.capacity, -0.75, f" {inst.capacity:.0f} min/day", color=TEXT_2, fontsize=8)
    ax.set_yticks(range(inst.days), [f"Day {d + 1}" for d in range(inst.days)])
    ax.invert_yaxis()
    ax.set_xlim(0, inst.capacity * 1.1)
    ax.set_xlabel("Production time (minutes)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    m = plan.metrics()
    ax.set_title(
        f"{title}: R$ {m.margin:,.2f} margin, {m.units_sold} units sold",
        loc="left",
        color=TEXT,
        fontsize=11,
    )
    handles = [Patch(color=c, label=k) for k, c in CATEGORY_COLOR.items()]
    ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        frameon=False,
        fontsize=8,
        ncols=3,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def demand_vs_sold(comparison: Comparison, keys: list[str], path: Path) -> Path:
    """Units sold per product by each strategy, with the two-week demand as a tick."""
    inst = comparison.instance
    fig, ax = _figure(10, 6.2)
    y = np.arange(inst.n)
    height = 0.8 / len(keys)
    for k, key in enumerate(keys):
        outcome = comparison.outcomes[key]
        sold = outcome.plan.metrics().sold
        ax.barh(
            y - 0.4 + height * (k + 0.5),
            sold,
            height=height,
            color=SERIES[k],
            edgecolor=SURFACE,
            linewidth=1,
            label=f"{outcome.label}: {sold.sum()} units",
        )
    ax.scatter(inst.demand, y, marker="|", s=260, color=TEXT, linewidths=2, zorder=3)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            marker="|",
            linestyle="",
            markersize=12,
            markeredgewidth=2,
            color=TEXT,
            label="Two-week demand",
        )
    )
    ax.set_yticks(y, [SHORT.get(n, n) for n in inst.names])
    ax.invert_yaxis()
    ax.set_xlabel("Units sold over the 10 production days")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        f"Units sold vs. demand ({inst.demand.sum()} units demanded)",
        loc="left",
        color=TEXT,
        fontsize=11,
    )
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def margins(comparison: Comparison, path: Path) -> Path:
    """Total margin per strategy, with the 2024 self-reported figure and two upper bounds."""
    out = comparison.outcomes
    rows = [
        ("Original greedy\nas it reported itself", out["greedy-original"].claimed_margin, True),
        ("Original greedy\nscored correctly", out["greedy-original"].margin, False),
        ("Greedy with\nfixed scoring", out["greedy-fixed"].margin, False),
        ("MILP\n(proven optimum)", out["milp"].margin, False),
    ]
    fig, ax = _figure(9, 4.6)
    x = np.arange(len(rows))
    for i, (_, value, claimed) in enumerate(rows):
        ax.bar(
            i,
            value,
            width=0.6,
            color=SURFACE if claimed else SERIES[0],
            edgecolor=TEXT_2 if claimed else SURFACE,
            hatch="///" if claimed else None,
            linewidth=1 if claimed else 2,
        )
        ax.text(
            i,
            value - 80,
            f"R$ {value:,.2f}",
            ha="center",
            va="top",
            color=TEXT,
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": SURFACE, "edgecolor": "none"},
        )
    for value, label in (
        (comparison.lp_bound, "LP relaxation bound"),
        (comparison.demand_bound, "All demand sold"),
    ):
        ax.axhline(value, color=TEXT_2, linestyle=":", linewidth=1)
        ax.text(
            len(rows) - 0.5,
            value + 30,
            f"{label}: R$ {value:,.2f}",
            ha="right",
            color=TEXT_2,
            fontsize=8,
        )
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, comparison.demand_bound * 1.12)
    ax.set_ylabel("Contribution margin over two weeks (R$)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Two-week contribution margin by method", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def write_all(comparison: Comparison, img_dir: str | Path) -> list[Path]:
    out = Path(img_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        schedule(comparison.outcomes["milp"].plan, "MILP plan", out / "milp-schedule.png"),
        schedule(
            comparison.outcomes["greedy-original"].plan,
            "Original 2024 greedy plan",
            out / "original-greedy-schedule.png",
        ),
        demand_vs_sold(
            comparison, ["greedy-original", "greedy-fixed", "milp"], out / "demand-vs-sold.png"
        ),
        margins(comparison, out / "margins.png"),
    ]
