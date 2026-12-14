"""``production-planning`` command line interface."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from production_planning import compare, figures, milp
from production_planning.data import DEFAULT_DATA, load_instance
from production_planning.greedy import greedy
from production_planning.plan import Plan


def _print_plan(plan: Plan, title: str) -> None:
    inst = plan.instance
    m = plan.metrics()
    print(f"\n{title}")
    for d in range(inst.days):
        items = ", ".join(plan.day_items(d)) or "-"
        print(f"  Day {d + 1:>2}  {m.minutes_per_day[d]:6.1f} min  {items}")
    print(f"\n  {'Product':<24}{'Demand':>7}{'Made':>6}{'Sold':>6}{'Margin R$':>11}")
    for p, name in enumerate(inst.names):
        print(
            f"  {name:<24}{inst.demand[p]:>7}{m.produced[p]:>6}{m.sold[p]:>6}"
            f"{inst.margin[p] * m.sold[p]:>11.2f}"
        )
    print(
        f"\n  Margin R$ {m.margin:,.2f} | sold {m.units_sold}/{inst.demand.sum()} units | "
        f"unsold {m.unsold} | {m.minutes_used:.1f}/{inst.capacity * inst.days:.0f} min"
    )


def _print_table(rows: list[dict[str, object]]) -> None:
    header = f"{'Strategy':<40}{'Margin R$':>11}{'Claimed R$':>12}{'Sold':>6}{'Unsold':>8}"
    header += f"{'Minutes':>9}{'Seconds':>9}"
    print(header)
    for r in rows:
        print(
            f"{r['label']!s:<40}{r['margin_brl']:>11,.2f}{r['claimed_margin_brl']:>12,.2f}"
            f"{r['units_sold']:>6}{r['units_unsold']:>8}{r['minutes_used']:>9,.1f}"
            f"{r['seconds']:>9.3f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="production-planning",
        description="Two-week production plan: original greedy vs. exact integer program.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=str(DEFAULT_DATA), help="products CSV")
    common.add_argument("--days", type=int, default=10, help="production days (default 10)")
    common.add_argument(
        "--capacity", type=float, default=300.0, help="minutes per day (default 300)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", parents=[common], help="solve and print one plan")
    p_solve.add_argument("--method", choices=["milp", "greedy", "greedy-original"], default="milp")
    p_solve.add_argument("--focus", choices=["margin", "units"], default="margin")

    p_cmp = sub.add_parser("compare", parents=[common], help="compare all strategies")
    p_cmp.add_argument("--out-dir", default="results", help="CSV/JSON output directory")

    p_all = sub.add_parser("all", parents=[common], help="compare + write figures")
    p_all.add_argument("--out-dir", default="results", help="CSV/JSON output directory")
    p_all.add_argument("--img-dir", default="docs/img", help="figure output directory")

    args = parser.parse_args(argv)
    instance = load_instance(args.data, days=args.days, capacity=args.capacity)

    if args.command == "solve":
        if args.method == "milp":
            res = milp.solve(instance, focus=args.focus)
            _print_plan(res.plan, f"MILP ({args.focus} focus), solved in {res.seconds:.2f} s")
        else:
            scoring = "original" if args.method == "greedy-original" else "fixed"
            g = greedy(instance, focus=args.focus, scoring=scoring)
            _print_plan(g.plan, f"Greedy ({args.focus} focus, {scoring} scoring)")
            if scoring == "original":
                print(f"  The original scoring reported R$ {g.claimed_margin:,.2f}")
        return 0

    comparison = compare.run(instance)
    _print_table(comparison.table(timing=True))
    print(
        f"\nUpper bounds: LP relaxation R$ {comparison.lp_bound:,.2f}; "
        f"all demand sold R$ {comparison.demand_bound:,.2f}"
    )
    written = compare.write(comparison, args.out_dir)
    if args.command == "all":
        written += figures.write_all(comparison, args.img_dir)
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
