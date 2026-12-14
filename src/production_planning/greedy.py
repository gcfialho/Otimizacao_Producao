"""Day-by-day greedy planning: the original 2024 heuristic, reproduced, and a fixed version.

The original scripts enumerated every multiset of up to 11 batches with
``itertools.combinations_with_replacement`` (705,431 multisets per day), filtered those
that fit in the day, scored them, picked the best one and moved on to the next day.
Only multisets of at most ``floor(capacity / shortest batch)`` batches can fit, so
enumerating those sizes visits the feasible multisets in exactly the same order, in
milliseconds instead of minutes.

Two scorings are implemented:

* ``original``: the 2024 scoring. Each batch in a multiset is credited
  ``min(batch size, remaining demand)`` *independently*, so two batches of the same
  product can both be credited the full remaining demand. Remaining demand is then
  reduced by the full batch size and may go negative.
* ``fixed``: units sold per product are ``min(units produced that day, remaining
  demand)``; remaining demand never drops below zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Literal

import numpy as np

from production_planning.data import Instance
from production_planning.plan import Plan, plan_from_days

Focus = Literal["margin", "units"]
Scoring = Literal["original", "fixed"]
_ROUND = 9  # decimals used to make float ties exact before taking the first maximum


@dataclass(frozen=True)
class DayOptions:
    """All multisets of batches that fit in one day, in the original enumeration order."""

    items: list[tuple[int, ...]]
    counts: np.ndarray  # (n_options, n_products) batches per product
    minutes: np.ndarray  # (n_options,)
    enumerated_by_original: int  # multisets the 2024 script generated per day


def day_options(instance: Instance) -> DayOptions:
    n = instance.n
    max_batches = min(n, math.floor(instance.capacity / instance.minutes.min()))
    items: list[tuple[int, ...]] = []
    for size in range(1, max_batches + 1):
        for combo in combinations_with_replacement(range(n), size):
            if instance.minutes[list(combo)].sum() <= instance.capacity:
                items.append(combo)
    counts = np.zeros((len(items), n), int)
    for k, combo in enumerate(items):
        for p in combo:
            counts[k, p] += 1
    return DayOptions(
        items=items,
        counts=counts,
        minutes=counts @ instance.minutes,
        enumerated_by_original=math.comb(2 * n, n) - 1,
    )


@dataclass(frozen=True)
class DayChoice:
    day: int
    items: tuple[int, ...]
    claimed_margin: float  # margin as computed by the scoring that chose it
    claimed_units: int


@dataclass(frozen=True)
class GreedyResult:
    plan: Plan
    focus: Focus
    scoring: Scoring
    choices: list[DayChoice]
    remaining: np.ndarray  # remaining demand after the horizon (may be negative: original)

    @property
    def claimed_margin(self) -> float:
        """Total margin as the scoring reports it (overstated for ``original``)."""
        return float(sum(c.claimed_margin for c in self.choices))

    @property
    def claimed_units(self) -> int:
        return int(sum(c.claimed_units for c in self.choices))


def _first_best(keys: list[np.ndarray]) -> int:
    """Index of the lexicographic maximum of ``keys``, first in enumeration order on ties."""
    candidates = np.arange(len(keys[0]))
    for key in keys:
        values = np.round(key[candidates], _ROUND)
        candidates = candidates[values == values.max()]
    return int(candidates[0])


def greedy(
    instance: Instance,
    focus: Focus = "margin",
    scoring: Scoring = "fixed",
    options: DayOptions | None = None,
) -> GreedyResult:
    """Plan one day at a time, each day taking the best multiset for the remaining demand.

    ``focus="margin"`` maximises the day's margin (``foco_max_margem_contrib.py``);
    ``focus="units"`` maximises units sold first, then margin (``foco_misto.py``).
    """
    opts = options or day_options(instance)
    remaining = instance.demand.astype(int).copy()
    days: list[tuple[int, ...]] = []
    choices: list[DayChoice] = []
    for day in range(instance.days):
        if scoring == "original":
            per_batch_units = np.minimum(instance.units, remaining)
            units = opts.counts @ per_batch_units
            margin = opts.counts @ (instance.margin * per_batch_units)
            valid = margin > 0
        else:
            produced = opts.counts * instance.units
            sold = np.minimum(produced, np.maximum(remaining, 0))
            units = sold.sum(axis=1)
            margin = sold @ instance.margin
            valid = margin > 0
        if not valid.any():
            break
        idx = np.flatnonzero(valid)
        keys = [margin[idx]] if focus == "margin" else [units[idx].astype(float), margin[idx]]
        if scoring == "fixed":  # prefer the shorter day among equal-value options
            keys.append(-opts.minutes[idx])
        best = int(idx[_first_best(keys)])
        combo = opts.items[best]
        days.append(combo)
        choices.append(DayChoice(day + 1, combo, float(margin[best]), int(units[best])))
        made = opts.counts[best] * instance.units
        if scoring == "original":
            remaining = remaining - made
        else:
            remaining = remaining - np.minimum(made, np.maximum(remaining, 0))
    return GreedyResult(
        plan=plan_from_days(instance, days),
        focus=focus,
        scoring=scoring,
        choices=choices,
        remaining=remaining,
    )
