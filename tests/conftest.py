from __future__ import annotations

import pytest

from production_planning.data import Instance, Product, load_instance


@pytest.fixture(scope="session")
def instance() -> Instance:
    return load_instance()


@pytest.fixture
def tiny() -> Instance:
    """Three products, two days of 100 minutes: small enough to brute-force."""
    products = (
        Product("A", "meal", demand=10, margin=5.0, units_per_batch=6, minutes_per_batch=40),
        Product("B", "snack", demand=7, margin=3.0, units_per_batch=4, minutes_per_batch=25),
        Product("C", "dessert", demand=20, margin=1.5, units_per_batch=9, minutes_per_batch=30),
    )
    return Instance(products, days=2, capacity=100.0)
