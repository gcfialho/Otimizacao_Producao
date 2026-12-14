# Production Planning MILP

A two-week production plan for a small food kitchen: the original day-by-day brute-force greedy, reproduced and fixed, against an exact integer program solved with HiGHS.

[![CI](https://github.com/gcfialho/production-planning-milp/actions/workflows/ci.yml/badge.svg)](https://github.com/gcfialho/production-planning-milp/actions/workflows/ci.yml) ![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![MILP production plan: ten days of at most 300 minutes, one segment per batch](docs/img/milp-schedule.png)

## Highlights

- **The old result was overstated by 19%.** The 2024 script reported R\$ 3,532.37 of contribution margin. Its scoring credited every batch of a product with the full remaining demand, so two batches of Macarrão "sold" 42 units against a demand of 24. Scored correctly, the same plan earns R\$ 2,963.79.
- **Exact optimum in a fraction of a second.** A mixed-integer program with 110 integer and 11 continuous variables, solved to a zero optimality gap with `scipy.optimize.milp` (HiGHS), earns R\$ 3,184.94: 7.5% more than the original plan and 1.6% more than the greedy with its scoring fixed.
- **Faithful reproduction before replacement.** The original greedy is re-implemented and a test checks it reproduces all 20 daily choices and the production totals of the 2024 spreadsheets exactly. Enumerating only the batch counts that can fit in a day visits the same 71 options per day in the same order, instead of 705,431 multisets.
- **Lexicographic objectives.** After maximising margin the solver minimises minutes, so no plan contains a batch that adds nothing. A second mode maximises units sold first, then margin, which is what the original "mixed focus" script was after.
- **Packaged and tested.** uv project, src layout, a `production-planning` CLI, ruff, 26 pytest tests (including a brute-force check of the MILP on a small instance) and GitHub Actions on Python 3.12 and 3.13.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and all dependencies from `uv.lock`.

```bash
git clone https://github.com/gcfialho/production-planning-milp.git
cd production-planning-milp
uv sync

uv run production-planning solve                              # optimal plan, day by day
uv run production-planning solve --focus units                # units sold first, then margin
uv run production-planning solve --method greedy-original     # the 2024 heuristic and its claim
uv run production-planning compare                            # every strategy side by side
uv run production-planning all                                # + results/*.csv|json and docs/img/*.png
```

`--data`, `--days` and `--capacity` change the instance (defaults: `data/products.csv`, 10 days, 300 minutes per day).

## How it works

```mermaid
flowchart LR
    CSV[(data/products.csv)] --> D[data.py<br/>parse + validate]
    D --> G[greedy.py<br/>day-by-day heuristic<br/>original / fixed scoring]
    D --> M[milp.py<br/>HiGHS via scipy.optimize.milp<br/>lexicographic stages]
    G --> P[plan.py<br/>correct evaluation]
    M --> P
    P --> C[compare.py<br/>results/*.csv, *.json]
    C --> F[figures.py<br/>docs/img/*.png]
```

| Module | Responsibility |
| --- | --- |
| `data.py` | Products CSV (accepts `11,37` and `11.37`, `HH:MM:SS` batch times), validation, the `Instance` |
| `plan.py` | A plan as a batches matrix (product × day); units produced and sold, margin, minutes per day |
| `greedy.py` | Feasible day options in the original enumeration order; the greedy with the 2024 or the fixed scoring |
| `milp.py` | The integer program, its lexicographic stages and the LP-relaxation bound |
| `compare.py` | Runs all six strategies and writes `results/comparison.csv`, `summary.json` and `plans.json` |
| `figures.py`, `cli.py` | README figures and the `production-planning solve \| compare \| all` commands |

## Results

Measured with `uv run production-planning compare` on Python 3.12, NumPy 2.5.4, SciPy 1.18.1 (HiGHS) and Matplotlib 3.11.2. Demand is 350 units over two weeks; capacity is 10 days of 300 minutes.

| Strategy | Margin (R\$) | Margin the method reports (R\$) | Units sold | Units made but unsold | Minutes used |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original greedy, max margin (2024) | 2,963.79 | 3,532.37 | 242 | 49 | 2,683.4 |
| Original greedy, mixed focus (2024) | 2,781.73 | 3,289.95 | 286 | 42 | 2,643.2 |
| Greedy, max margin, fixed scoring | 3,135.86 | 3,135.86 | 279 | 23 | 2,678.9 |
| Greedy, mixed focus, fixed scoring | 3,012.10 | 3,012.10 | 299 | 17 | 2,680.7 |
| **MILP, max margin** | **3,184.94** | 3,184.94 | 287 | 23 | 2,759.7 |
| MILP, units first, then margin | 3,087.78 | 3,087.78 | 303 | 17 | 2,768.8 |

Two upper bounds put these in context. The LP relaxation, where batches may be fractional, reaches R\$ 3,459.45. Selling every unit of demand would earn R\$ 3,626.54, but that needs about 4,000 minutes of production and only 3,000 are available. The optimal plan captures 87.8% of it.

Each greedy runs in about a millisecond. Each MILP, two or three solves to a zero gap, takes about 0.2 to 0.3 s on an Apple-silicon laptop.

![Contribution margin by method, with the 2024 self-reported figure hatched](docs/img/margins.png)

- **Where the original plan lost money.** It spent its first three days on two batches each of the products with the best margin per minute (Escondidinho, Macarrão, Panqueca), then filled later days with what was left. It made 42 Macarrão for a demand of 24, 20 Pão de queijo packs for a demand of 12 (three batches on day 7, when 4 were still needed), and only 40 of the 80 Esfihas.
- **What the optimum does differently.** It pairs Esfiha (155 min) with a 139 to 141 min meal to fill 294 to 296 minutes on three days, sells all 80 Esfihas and keeps Macarrão to one batch. The gain over the fixed greedy is small (R\$ 49.08) because the greedy is not a bad heuristic once it is scored correctly. The gain over what was actually delivered is R\$ 221.15.
- **Quiche is never produced.** At R\$ 0.27 of margin per production minute it is the least profitable item by a factor of two, so every method leaves its demand of 28 unmet.
- **The units-first plan** sells 303 of 350 units for R\$ 97.16 less than the margin optimum, a choice for the business, not for the solver.

![Units sold per product by the original greedy, the fixed greedy and the MILP, against demand](docs/img/demand-vs-sold.png)

The original plan is in [`docs/img/original-greedy-schedule.png`](docs/img/original-greedy-schedule.png), and every plan, day by day, in [`results/plans.json`](results/plans.json).

## Methodology

### Data

Each product $p$ has a two-week demand $D_p$ in units, a contribution margin $m_p$ in R\$ per unit, a batch size $q_p$ in units and a batch time $t_p$ in minutes. Margin is earned only on units sold, and at most $D_p$ units of $p$ can be sold.

### Integer program

With $x_{pd} \in \mathbb{Z}_{\ge 0}$ the number of batches of $p$ on day $d$ and $s_p$ the units of $p$ sold over the horizon:

$$
\begin{aligned}
\max_{x,\,s}\quad & \sum_p m_p\, s_p\\
\text{s.t.}\quad & \sum_p t_p\, x_{pd} \le T && \forall d \in \{1,\dots,10\},\ T = 300\\
& s_p \le q_p \sum_d x_{pd},\qquad 0 \le s_p \le D_p && \forall p\\
& x_{pd} \in \{0, 1, \dots, \lfloor T / t_p \rfloor\}.
\end{aligned}
$$

Each objective is solved with `mip_rel_gap = 0`, then fixed (to within $10^{-9}$, relative) as a constraint for the next stage:

1. **`margin` focus:** maximise $\sum_p m_p s_p$, then minimise production minutes $\sum_{p,d} t_p x_{pd}$.
2. **`units` focus:** maximise $\sum_p s_p$, then margin, then minutes.

Days are interchangeable, so the solver's plan is reported with days sorted by minutes used.

### Why an integer program, not a hand-made search

The 2024 README argued that Simplex could not handle this problem because the decisions are discrete and later days depend on earlier ones. The first part is right about plain LP. Batches must be whole, and the LP relaxation (R\$ 3,459.45) is not achievable. But that is exactly what mixed-integer programming adds on top of the simplex method: branch and bound, with cuts, over LP relaxations. The coupling between days is not a problem either. Modelling all ten days at once is what removes it, because the greedy commits to day 1 without knowing what days 2 to 10 will need. The brute force was optimal for each day on its own, never for the two weeks.

### The original greedy and its scoring

For each day, both 2024 scripts enumerated every multiset of up to 11 batches (`itertools.combinations_with_replacement`), kept those within 300 minutes and positive margin, and took the best:

- **`foco_max_margem_contrib.py`:** the highest margin.
- **`foco_misto.py`:** the most units sold, then the highest margin.

The 2024 scoring has two bugs:

- Each batch in a multiset was credited $\min(q_p, \text{remaining}_p)$ on its own. Two batches of Macarrão ($q = 21$, demand 24) were credited 42 units.
- Remaining demand was then reduced by the full batch size, so it could become negative.

`greedy.py` keeps both behaviours behind `scoring="original"` to reproduce and measure them. `scoring="fixed"` credits $\min(\text{units made that day}, \text{remaining}_p)$, never lets remaining demand drop below zero, and breaks ties by the shorter day.

## Project structure

```
.
├── src/production_planning/   # data, plan, greedy, milp, compare, figures, cli
├── data/products.csv          # 11 products: demand, margin, batch size, batch time
├── results/                   # comparison.csv, summary.json, plans.json (from `all`)
├── docs/img/                  # README figures (from `all`)
├── tests/
└── .github/workflows/ci.yml
```

## Testing

```bash
uv run pytest                                        # 26 tests
uv run ruff check . && uv run ruff format --check .
```

The tests cover:

- **Data:** time and decimal parsing, the bundled data set, and rejection of malformed rows.
- **Greedy:**
  - the exact reproduction of the 2024 daily choices and production totals;
  - the overstated R\$ 3,532.37 against the correctly scored R\$ 2,963.79;
  - double counting on a constructed two-batch case;
  - capacity and demand limits for every strategy.
- **MILP:**
  - equality with a brute-force enumeration of every plan on a 3-product, 2-day instance;
  - feasibility and the LP and demand bounds on the full instance;
  - dominance over every greedy;
  - no removable batch in the optimal plan.
- **CLI:** each command, and the CSV, JSON and PNG outputs.

## Limitations & roadmap

- **Deterministic, two-week demand.** The model plans against a single demand forecast. It has no stock, shelf life or carry-over between weeks, and margin on unsold units is simply zero (no waste cost).
- **No setup times or staff constraints.** A batch is the only unit of work, and a day is a single 300-minute pool.
- **Data provenance.** The figures come from the original repository and look like a real small business's sales, margins and recipe times. Where they come from is not documented here.
- **Natural extensions:** a waste cost for unsold units, perishability (sell within $k$ days), stochastic demand with scenarios, and a weekly rolling horizon.

Originally written in 2024 as a production-planning exercise for a small food business, and rebuilt in 2026.

## Author

Guilherme Fialho · Machine Learning Engineer (GenAI/LLMs) and Data Engineer · [LinkedIn](https://www.linkedin.com/in/guilherme-cagide-fialho/) · [GitHub](https://github.com/gcfialho)

Released under the [MIT License](LICENSE).
