from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from production_planning.cli import main


def test_solve_prints_plan(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve"]) == 0
    out = capsys.readouterr().out
    assert "Day 10" in out
    assert "Margin R$ 3,184.94" in out


def test_solve_original_reports_claim(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve", "--method", "greedy-original"]) == 0
    assert "reported R$ 3,532.37" in capsys.readouterr().out


def test_all_writes_results_and_figures(tmp_path: Path) -> None:
    out, img = tmp_path / "results", tmp_path / "img"
    assert main(["all", "--out-dir", str(out), "--img-dir", str(img)]) == 0
    rows = list(csv.DictReader((out / "comparison.csv").open(encoding="utf-8")))
    assert [r["strategy"] for r in rows][-2:] == ["milp", "milp-units"]
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    assert summary["bounds"]["all_demand_sold_brl"] == pytest.approx(3626.54)
    plans = json.loads((out / "plans.json").read_text("utf-8"))
    assert len(plans["milp"]["days"]) == 10
    for name in ("milp-schedule", "original-greedy-schedule", "demand-vs-sold", "margins"):
        assert (img / f"{name}.png").stat().st_size > 10_000


def test_custom_horizon(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["solve", "--days", "3", "--capacity", "240"]) == 0
    assert "Day  3" in capsys.readouterr().out
