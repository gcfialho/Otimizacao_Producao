from __future__ import annotations

from pathlib import Path

import pytest

from production_planning.data import Instance, load_products, parse_decimal, parse_minutes


def test_parse_minutes() -> None:
    assert parse_minutes("01:28:31") == pytest.approx(88 + 31 / 60)
    assert parse_minutes("03:45:54") == pytest.approx(225.9)
    for bad in ("1:30", "01:61:00", "aa:bb:cc"):
        with pytest.raises(ValueError):
            parse_minutes(bad)


def test_parse_decimal_accepts_brazilian_format() -> None:
    assert parse_decimal("11,37") == pytest.approx(11.37)
    assert parse_decimal("R$ 1.234,5") == pytest.approx(1234.5)
    assert parse_decimal("15.745") == pytest.approx(15.745)


def test_bundled_data(instance: Instance) -> None:
    assert instance.n == 11
    assert instance.days == 10
    assert instance.capacity == 300
    assert int(instance.demand.sum()) == 350
    lasanha = instance.products[instance.names.index("Lasanha")]
    assert lasanha.margin == pytest.approx(18.15)
    assert lasanha.units_per_batch == 18
    assert lasanha.minutes_per_batch == pytest.approx(225.9)
    assert {p.category for p in instance.products} == {"meal", "snack", "dessert"}
    assert instance.demand_upper_bound() == pytest.approx(3626.54344)


def test_rejects_bad_rows(tmp_path: Path) -> None:
    header = "product,category,demand_2w,margin_per_unit_brl,units_per_batch,batch_time\n"
    path = tmp_path / "p.csv"
    path.write_text(header + "X,meal,5,2,0,01:00:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="batch size"):
        load_products(path)
    path.write_text(header + "X,meal,5,2,1,01:00:00\nX,meal,5,2,1,01:00:00\n", "utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_products(path)
    path.write_text("product,demand_2w\nX,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_products(path)
