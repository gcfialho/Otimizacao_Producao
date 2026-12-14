"""A production plan and its (correct) evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from production_planning.data import Instance

TIME_TOL = 1e-9


@dataclass(frozen=True)
class PlanMetrics:
    produced: np.ndarray  # units produced per product over the horizon
    sold: np.ndarray  # units sold: min(produced, demand)
    minutes_per_day: np.ndarray
    margin: float  # contribution margin of the units sold (R$)

    @property
    def units_sold(self) -> int:
        return int(self.sold.sum())

    @property
    def units_produced(self) -> int:
        return int(self.produced.sum())

    @property
    def unsold(self) -> int:
        return self.units_produced - self.units_sold

    @property
    def minutes_used(self) -> float:
        return float(self.minutes_per_day.sum())


@dataclass(frozen=True)
class Plan:
    """``batches[p, d]`` = number of batches of product ``p`` made on day ``d``."""

    instance: Instance
    batches: np.ndarray

    def __post_init__(self) -> None:
        batches = np.asarray(self.batches)
        if batches.shape != (self.instance.n, self.instance.days):
            raise ValueError(
                f"batches must have shape {(self.instance.n, self.instance.days)}, "
                f"got {batches.shape}"
            )
        if (batches < 0).any() or not np.allclose(batches, np.round(batches)):
            raise ValueError("batches must be non-negative integers")
        object.__setattr__(self, "batches", np.round(batches).astype(int))

    def metrics(self) -> PlanMetrics:
        inst = self.instance
        produced = inst.units * self.batches.sum(axis=1)
        sold = np.minimum(produced, inst.demand)
        return PlanMetrics(
            produced=produced,
            sold=sold,
            minutes_per_day=inst.minutes @ self.batches,
            margin=float(inst.margin @ sold),
        )

    def is_feasible(self) -> bool:
        return bool((self.metrics().minutes_per_day <= self.instance.capacity + TIME_TOL).all())

    def day_items(self, day: int) -> list[str]:
        """Batches of one day as a list of product names (repeats for repeated batches)."""
        names = self.instance.names
        return [names[p] for p in range(self.instance.n) for _ in range(self.batches[p, day])]

    def canonical(self) -> Plan:
        """Days are interchangeable: order them by minutes used, then by content."""
        minutes = self.instance.minutes @ self.batches
        keys = [(-round(minutes[d], 9), *(-self.batches[:, d])) for d in range(self.instance.days)]
        order = sorted(range(self.instance.days), key=lambda d: keys[d])
        return Plan(self.instance, self.batches[:, order])


def plan_from_days(instance: Instance, days: list[tuple[int, ...]]) -> Plan:
    """Build a plan from a list of per-day multisets of product indices."""
    if len(days) > instance.days:
        raise ValueError("more days than the horizon")
    batches = np.zeros((instance.n, instance.days), int)
    for d, items in enumerate(days):
        for p in items:
            batches[p, d] += 1
    return Plan(instance, batches)
