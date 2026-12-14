"""Run every strategy on one instance and collect comparable numbers."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from production_planning import milp
from production_planning.data import Instance
from production_planning.greedy import day_options, greedy
from production_planning.plan import Plan


@dataclass(frozen=True)
class Outcome:
    key: str
    label: str
    plan: Plan
    margin: float  # correctly computed
    claimed_margin: float  # what the method itself reports
    seconds: float

    def row(self, timing: bool = False) -> dict[str, object]:
        m = self.plan.metrics()
        row: dict[str, object] = {
            "strategy": self.key,
            "label": self.label,
            "margin_brl": round(self.margin, 2),
            "claimed_margin_brl": round(self.claimed_margin, 2),
            "units_sold": m.units_sold,
            "units_produced": m.units_produced,
            "units_unsold": m.unsold,
            "minutes_used": round(m.minutes_used, 1),
            "batches": int(self.plan.batches.sum()),
        }
        if timing:  # kept out of committed result files so they stay reproducible
            row["seconds"] = round(self.seconds, 4)
        return row


@dataclass(frozen=True)
class Comparison:
    instance: Instance
    outcomes: dict[str, Outcome]
    lp_bound: float
    demand_bound: float
    options_per_day: int
    enumerated_by_original: int

    def table(self, timing: bool = False) -> list[dict[str, object]]:
        return [o.row(timing) for o in self.outcomes.values()]


def run(instance: Instance) -> Comparison:
    opts = day_options(instance)
    outcomes: dict[str, Outcome] = {}
    labels = {
        ("margin", "original"): ("greedy-original", "Original greedy, max margin (2024)"),
        ("units", "original"): ("mixed-original", "Original greedy, mixed focus (2024)"),
        ("margin", "fixed"): ("greedy-fixed", "Greedy, max margin, fixed scoring"),
        ("units", "fixed"): ("mixed-fixed", "Greedy, mixed focus, fixed scoring"),
    }
    for (focus, scoring), (key, label) in labels.items():
        start = time.perf_counter()
        res = greedy(instance, focus=focus, scoring=scoring, options=opts)
        seconds = time.perf_counter() - start
        outcomes[key] = Outcome(
            key, label, res.plan, res.plan.metrics().margin, res.claimed_margin, seconds
        )
    for focus, key, label in (
        ("margin", "milp", "MILP, max margin"),
        ("units", "milp-units", "MILP, units first, then margin"),
    ):
        res = milp.solve(instance, focus=focus)
        margin = res.plan.metrics().margin
        outcomes[key] = Outcome(key, label, res.plan, margin, margin, res.seconds)
    return Comparison(
        instance=instance,
        outcomes=outcomes,
        lp_bound=milp.lp_bound(instance),
        demand_bound=instance.demand_upper_bound(),
        options_per_day=len(opts.items),
        enumerated_by_original=opts.enumerated_by_original,
    )


def write(comparison: Comparison, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inst = comparison.instance
    table = comparison.table()
    csv_path = out / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plans = {
        key: {
            "label": o.label,
            "days": [o.plan.day_items(d) for d in range(inst.days)],
            "sold": dict(zip(inst.names, o.plan.metrics().sold.tolist(), strict=True)),
            "produced": dict(zip(inst.names, o.plan.metrics().produced.tolist(), strict=True)),
        }
        for key, o in comparison.outcomes.items()
    }
    summary = {
        "instance": {
            "products": inst.n,
            "days": inst.days,
            "capacity_min_per_day": inst.capacity,
            "demand_units": int(inst.demand.sum()),
        },
        "bounds": {
            "lp_relaxation_brl": round(comparison.lp_bound, 2),
            "all_demand_sold_brl": round(comparison.demand_bound, 2),
        },
        "feasible_day_options": comparison.options_per_day,
        "multisets_enumerated_per_day_by_original": comparison.enumerated_by_original,
        "strategies": table,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }
    json_path = out / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8")
    plans_path = out / "plans.json"
    plans_path.write_text(json.dumps(plans, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return [csv_path, json_path, plans_path]
