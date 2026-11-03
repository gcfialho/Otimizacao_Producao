from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from production_planning import milp
from production_planning.data import Instance
from production_planning.greedy import greedy
from production_planning.plan import Plan


def brute_force(instance: Instance) -> tuple[float, int]:
    """Best margin and, among the optima, best units sold, by full enumeration."""
    caps = [int(instance.capacity // t) for t in instance.minutes]
    day_plans = [
        np.array(c)
        for c in product(*(range(k + 1) for k in caps))
        if np.array(c) @ instance.minutes <= instance.capacity
    ]
    best_margin, best_units = -1.0, -1
    for days in product(day_plans, repeat=instance.days):
        plan = Plan(instance, np.stack(days, axis=1))
        m = plan.metrics()
        if m.margin > best_margin + 1e-9:
            best_margin, best_units = m.margin, m.units_sold
    return best_margin, best_units


def test_matches_brute_force_on_tiny_instance(tiny: Instance) -> None:
    res = milp.solve(tiny)
    expected, _ = brute_force(tiny)
    assert res.plan.metrics().margin == pytest.approx(expected)
    assert res.stage_values["margin"] == pytest.approx(expected)
    assert res.plan.is_feasible()


def test_units_focus_maximises_units_first(tiny: Instance) -> None:
    by_units = milp.solve(tiny, focus="units").plan.metrics()
    by_margin = milp.solve(tiny, focus="margin").plan.metrics()
    assert by_units.units_sold >= by_margin.units_sold
    assert by_units.margin <= by_margin.margin + 1e-9


@pytest.fixture(scope="module")
def solved(instance: Instance) -> milp.MilpResult:
    return milp.solve(instance)


def test_full_instance_is_feasible_and_bounded(instance: Instance, solved) -> None:
    plan, m = solved.plan, solved.plan.metrics()
    assert plan.is_feasible()
    assert (m.sold <= instance.demand).all()
    assert m.margin == pytest.approx(solved.stage_values["margin"], abs=1e-6)
    assert m.margin <= milp.lp_bound(instance) + 1e-6
    assert milp.lp_bound(instance) <= instance.demand_upper_bound() + 1e-6


def test_milp_dominates_every_greedy(instance: Instance, solved) -> None:
    best = solved.plan.metrics().margin
    for focus in ("margin", "units"):
        for scoring in ("original", "fixed"):
            assert best >= greedy(instance, focus, scoring).plan.metrics().margin - 1e-9


def test_secondary_objective_removes_useless_batches(instance: Instance, solved) -> None:
    # Dropping any single batch must lose margin; otherwise minutes were not minimised.
    plan = solved.plan
    base = plan.metrics().margin
    for p, d in zip(*np.nonzero(plan.batches), strict=True):
        batches = plan.batches.copy()
        batches[p, d] -= 1
        assert Plan(instance, batches).metrics().margin < base - 1e-9


def test_rejects_malformed_plans(instance: Instance) -> None:
    with pytest.raises(ValueError, match="shape"):
        Plan(instance, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="non-negative"):
        Plan(instance, -np.ones((instance.n, instance.days)))
