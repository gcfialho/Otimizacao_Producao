"""Product data and planning instances."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "products.csv"

COLUMNS = (
    "product",
    "category",
    "demand_2w",
    "margin_per_unit_brl",
    "units_per_batch",
    "batch_time",
)


@dataclass(frozen=True)
class Product:
    """One recipe. A batch takes ``minutes_per_batch`` and yields ``units_per_batch`` units."""

    name: str
    category: str
    demand: int
    margin: float
    units_per_batch: int
    minutes_per_batch: float


@dataclass(frozen=True)
class Instance:
    """Products plus the planning horizon: ``days`` days of ``capacity`` minutes each."""

    products: tuple[Product, ...]
    days: int = 10
    capacity: float = 300.0
    # Derived arrays, in product order.
    demand: np.ndarray = field(init=False, repr=False, compare=False)
    margin: np.ndarray = field(init=False, repr=False, compare=False)
    units: np.ndarray = field(init=False, repr=False, compare=False)
    minutes: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.products:
            raise ValueError("an instance needs at least one product")
        if self.days < 1 or self.capacity <= 0:
            raise ValueError("days must be >= 1 and capacity > 0")
        object.__setattr__(self, "demand", np.array([p.demand for p in self.products], int))
        object.__setattr__(self, "margin", np.array([p.margin for p in self.products], float))
        object.__setattr__(self, "units", np.array([p.units_per_batch for p in self.products], int))
        object.__setattr__(
            self, "minutes", np.array([p.minutes_per_batch for p in self.products], float)
        )

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.products]

    @property
    def n(self) -> int:
        return len(self.products)

    def demand_upper_bound(self) -> float:
        """Margin if every unit of demand were sold: no plan can earn more."""
        return float(self.margin @ self.demand)


def parse_minutes(text: str) -> float:
    """``"HH:MM:SS"`` -> minutes (seconds kept as a fraction)."""
    parts = text.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"expected HH:MM:SS, got {text!r}")
    hours, minutes, seconds = (int(p) for p in parts)
    if not (0 <= minutes < 60 and 0 <= seconds < 60) or hours < 0:
        raise ValueError(f"invalid duration {text!r}")
    return hours * 60 + minutes + seconds / 60


def parse_decimal(text: str) -> float:
    """Accept both ``11.37`` and the Brazilian ``11,37`` (optionally with ``R$``)."""
    cleaned = text.replace("R$", "").strip()
    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    return float(cleaned)


def load_products(path: str | Path = DEFAULT_DATA) -> tuple[Product, ...]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        products = []
        for row in reader:
            product = Product(
                name=row["product"].strip(),
                category=row["category"].strip(),
                demand=int(row["demand_2w"]),
                margin=parse_decimal(row["margin_per_unit_brl"]),
                units_per_batch=int(row["units_per_batch"]),
                minutes_per_batch=parse_minutes(row["batch_time"]),
            )
            if product.demand < 0 or product.units_per_batch <= 0:
                raise ValueError(f"{product.name}: demand must be >= 0 and batch size > 0")
            if product.margin <= 0 or product.minutes_per_batch <= 0:
                raise ValueError(f"{product.name}: margin and batch time must be positive")
            products.append(product)
    if len({p.name for p in products}) != len(products):
        raise ValueError(f"{path}: duplicate product names")
    return tuple(products)


def load_instance(
    path: str | Path = DEFAULT_DATA, days: int = 10, capacity: float = 300.0
) -> Instance:
    return Instance(load_products(path), days=days, capacity=capacity)
