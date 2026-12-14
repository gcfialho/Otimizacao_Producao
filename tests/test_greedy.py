from __future__ import annotations

import numpy as np
import pytest

from production_planning.data import Instance
from production_planning.greedy import day_options, greedy

# Daily choices written by the 2024 scripts (escolhas_diarias*.xlsx), before cleanup.
ORIGINAL_MAX_MARGIN = [
    (["Escondidinho", "Escondidinho"], 692.78),
    (["Macarrão", "Macarrão"], 663.46014),
    (["Panqueca", "Panqueca"], 582.6),
    (["Empadão", "Estrogonofe"], 304.41),
    (["Bolinho", "Bolinho", "Empadão"], 284.33),
    (["Empadão", "Pão de queijo (12 unid)", "Pão de queijo (12 unid)"], 242.32),
    (["Pão de queijo (12 unid)"] * 3, 227.04),
    (["Lasanha"], 217.8),
    (["Esfiha", "Sanduíche natural"], 158.81334),
    (["Esfiha", "Sanduíche natural"], 158.81334),
]
ORIGINAL_MIXED = [
    (["Escondidinho", "Escondidinho"], 692.78),
    (["Macarrão", "Macarrão"], 663.46014),
    (["Panqueca", "Panqueca"], 582.6),
    (["Bolinho", "Bolinho", "Bolinho"], 273.0),
    (["Empadão", "Esfiha"], 212.06334),
    (["Empadão", "Esfiha"], 212.06334),
    (["Empadão", "Esfiha"], 200.69334),
    (["Esfiha", "Sanduíche natural"], 158.81334),
    (["Sanduíche natural"] * 3, 147.24),
    (["Sanduíche natural"] * 3, 147.24),
]
# "Produzido" column of comparacao_vendas_producao*.xlsx (demand minus remaining demand).
ORIGINAL_PRODUCED = {
    "margin": [26, 27, 44, 40, 18, 18, 42, 40, 20, 0, 16],
    "units": [39, 27, 44, 80, 0, 0, 42, 40, 0, 0, 56],
}


def test_day_options_are_exactly_the_feasible_multisets(instance: Instance) -> None:
    opts = day_options(instance)
    assert opts.enumerated_by_original == 705_431
    assert len(opts.items) == len(set(opts.items))
    assert (opts.minutes <= instance.capacity).all()
    # No feasible multiset has 4 batches: the 4 shortest already exceed a day.
    assert 4 * instance.minutes.min() > instance.capacity
    assert max(len(i) for i in opts.items) == 3


@pytest.mark.parametrize(
    ("focus", "expected"), [("margin", ORIGINAL_MAX_MARGIN), ("units", ORIGINAL_MIXED)]
)
def test_reproduces_the_2024_output_exactly(
    instance: Instance, focus: str, expected: list[tuple[list[str], float]]
) -> None:
    res = greedy(instance, focus=focus, scoring="original")
    assert len(res.choices) == len(expected)
    for choice, (names, claimed) in zip(res.choices, expected, strict=True):
        assert sorted(instance.names[p] for p in choice.items) == sorted(names)
        assert choice.claimed_margin == pytest.approx(claimed, abs=1e-6)
    produced = instance.demand - res.remaining
    assert produced.tolist() == ORIGINAL_PRODUCED[focus]


def test_original_scoring_overstates_its_margin(instance: Instance) -> None:
    res = greedy(instance, focus="margin", scoring="original")
    assert res.claimed_margin == pytest.approx(3532.37, abs=0.01)
    assert res.plan.metrics().margin == pytest.approx(2963.79, abs=0.01)
    assert res.claimed_margin > res.plan.metrics().margin
    assert (res.remaining < 0).any()  # remaining demand went negative


def test_original_scoring_double_counts_repeated_batches(tiny: Instance) -> None:
    # Product B: demand 7, batch of 4. Two batches -> 8 units but only 7 can be sold.
    # The original credits each batch min(4, 7) = 4 units, i.e. 8 units sold.
    opts = day_options(tiny)
    k = opts.items.index((1, 1))
    per_batch = np.minimum(tiny.units, tiny.demand)
    claimed = opts.counts[k] @ (tiny.margin * per_batch)
    assert claimed == pytest.approx(8 * 3.0)
    produced = opts.counts[k] * tiny.units
    correct = np.minimum(produced, tiny.demand) @ tiny.margin
    assert correct == pytest.approx(7 * 3.0)


@pytest.mark.parametrize("focus", ["margin", "units"])
@pytest.mark.parametrize("scoring", ["original", "fixed"])
def test_plans_respect_daily_capacity(instance: Instance, focus: str, scoring: str) -> None:
    plan = greedy(instance, focus=focus, scoring=scoring).plan
    assert plan.is_feasible()
    m = plan.metrics()
    assert (m.sold <= instance.demand).all()
    assert (m.sold <= m.produced).all()


@pytest.mark.parametrize("focus", ["margin", "units"])
def test_fixed_scoring_claims_what_it_earns(instance: Instance, focus: str) -> None:
    res = greedy(instance, focus=focus, scoring="fixed")
    assert res.claimed_margin == pytest.approx(res.plan.metrics().margin)
    assert res.claimed_units == res.plan.metrics().units_sold
    assert (res.remaining >= 0).all()


def test_fixed_greedy_beats_original(instance: Instance) -> None:
    original = greedy(instance, "margin", "original").plan.metrics().margin
    fixed = greedy(instance, "margin", "fixed").plan.metrics().margin
    assert fixed > original
