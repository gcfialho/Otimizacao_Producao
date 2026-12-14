r"""Exact multi-period integer program, solved with HiGHS through ``scipy.optimize.milp``.

Variables: :math:`x_{pd} \in \mathbb{Z}_{\ge 0}` batches of product :math:`p` on day
:math:`d`, and :math:`s_p \ge 0` units of :math:`p` sold over the horizon.

.. math::

    \max \sum_p m_p s_p \quad \text{s.t.} \quad
    \sum_p t_p x_{pd} \le T \;\; \forall d, \qquad
    s_p \le q_p \sum_d x_{pd}, \qquad 0 \le s_p \le D_p.

Objectives are applied lexicographically: each later stage keeps the earlier optima
(within a small tolerance) as constraints. The default ``margin`` focus maximises the
margin, then minimises the minutes used, so the plan has no batch that adds nothing.
The ``units`` focus mirrors the original "mixed focus": units sold first, then margin,
then minutes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from production_planning.data import Instance
from production_planning.plan import Plan

Focus = Literal["margin", "units"]
_REL_TOL = 1e-9


@dataclass(frozen=True)
class MilpResult:
    plan: Plan
    focus: Focus
    stage_values: dict[str, float]
    seconds: float


class SolverError(RuntimeError):
    pass


def _model(instance: Instance) -> tuple[list[LinearConstraint], Bounds, np.ndarray]:
    n, days = instance.n, instance.days
    nx = n * days  # x[p, d] at index p * days + d, then s[p] at nx + p
    rows = []
    # Daily capacity.
    cap = np.zeros((days, nx + n))
    for d in range(days):
        cap[d, np.arange(n) * days + d] = instance.minutes
    rows.append(LinearConstraint(cap, -np.inf, instance.capacity))
    # Sales cannot exceed production: s_p - q_p * sum_d x_pd <= 0.
    link = np.zeros((n, nx + n))
    for p in range(n):
        link[p, p * days : (p + 1) * days] = -instance.units[p]
        link[p, nx + p] = 1.0
    rows.append(LinearConstraint(link, -np.inf, 0.0))
    max_batches = np.floor(instance.capacity / instance.minutes)
    upper = np.concatenate([np.repeat(max_batches, days), instance.demand.astype(float)])
    bounds = Bounds(np.zeros(nx + n), upper)
    integrality = np.concatenate([np.ones(nx), np.zeros(n)])
    return rows, bounds, integrality


def _objectives(instance: Instance) -> dict[str, np.ndarray]:
    n, days = instance.n, instance.days
    nx = n * days
    margin = np.concatenate([np.zeros(nx), instance.margin])
    units = np.concatenate([np.zeros(nx), np.ones(n)])
    minutes = np.concatenate([np.repeat(instance.minutes, days), np.zeros(n)])
    return {"margin": margin, "units": units, "minutes": minutes}


def solve(instance: Instance, focus: Focus = "margin", time_limit: float = 60.0) -> MilpResult:
    """Solve to proven optimality (``mip_rel_gap = 0``) for each lexicographic stage."""
    constraints, bounds, integrality = _model(instance)
    vectors = _objectives(instance)
    stages: list[tuple[str, int]] = (
        [("margin", 1), ("minutes", -1)]
        if focus == "margin"
        else [("units", 1), ("margin", 1), ("minutes", -1)]
    )
    start = time.perf_counter()
    values: dict[str, float] = {}
    solution = None
    for name, sense in stages:
        c = -sense * vectors[name]  # milp minimises
        res = milp(
            c,
            constraints=constraints,
            bounds=bounds,
            integrality=integrality,
            options={"mip_rel_gap": 0.0, "time_limit": time_limit},
        )
        if res.status != 0 or res.x is None:
            raise SolverError(f"stage {name!r}: {res.message}")
        solution = res.x
        value = float(vectors[name] @ solution)
        values[name] = value
        slack = _REL_TOL * max(1.0, abs(value))
        row = vectors[name][None, :]
        if sense > 0:
            constraints = [*constraints, LinearConstraint(row, value - slack, np.inf)]
        else:
            constraints = [*constraints, LinearConstraint(row, -np.inf, value + slack)]
    seconds = time.perf_counter() - start
    assert solution is not None
    batches = solution[: instance.n * instance.days].reshape(instance.n, instance.days)
    plan = Plan(instance, np.round(batches).astype(int)).canonical()
    return MilpResult(plan=plan, focus=focus, stage_values=values, seconds=seconds)


def lp_bound(instance: Instance) -> float:
    """Margin of the LP relaxation (batches may be fractional): an upper bound."""
    constraints, bounds, _ = _model(instance)
    c = -_objectives(instance)["margin"]
    res = milp(c, constraints=constraints, bounds=bounds)
    if res.status != 0:
        raise SolverError(res.message)
    return float(-res.fun)
