# Should We Build a Second Factory? A Monte Carlo Capacity-Investment Model

A decision model for a drywall (gypsum board) manufacturer whose sales are growing toward the limit of its only plant. It answers three questions management actually asks:

1. **How likely is it that demand outgrows the plant, and when?**
2. **Is a second plant worth building — and is it worth building now?**
3. **Which assumptions does the answer depend on most?**

The project is inspired by a real analysis I did as a financial analyst: three years of sales data at a drywall producer supported the decision to build a second factory. This repository rebuilds that kind of analysis with simulation, discounted cash flow and sensitivity analysis.

> **Data note:** all inputs are illustrative, public-range assumptions (see `config/assumptions.yaml`). No company data is used.

## Key findings (base assumptions, 10,000 simulations)

- **Capacity runs out soon.** Demand exceeds the existing plant's capacity in more than half of simulated futures from **year 4**, and in 85% of them by year 5. Without a second plant the company would lose an expected **148 million m²** of sales over 15 years.
- **But building today destroys value on average.** Starting now gives a mean NPV of **-5.4M USD** and only a **36%** chance of a positive NPV: the plant would sit partly idle for its first years while capex and fixed costs run.
- **Timing is the real decision.** Expected NPV peaks when construction starts around **year 4-5** (mean NPV about **+7.4M**, 65-68% chance of positive NPV).
- **A simple adaptive rule beats any fixed date.** "Decide to build once demand reaches 100% of current capacity" gives a mean NPV of **+7.8M** and a **66%** chance of positive NPV, because it waits longer when demand grows slowly and moves earlier when it grows fast. That is the value of keeping the option open.
- **Demand growth drives everything.** The break-even mean growth rate for building now is **6.5% per year**. Demand growth and selling price move the NPV far more than capex or the discount rate.

| Strategy | Mean NPV (USD M) | 5th-95th percentile | P(NPV > 0) | Median IRR |
|---|---:|---:|---:|---:|
| Build now | -5.4 | -33.0 to 29.8 | 36% | 11.2% |
| Build in year 2 | 3.5 | -22.6 to 35.8 | 54% | 15.1% |
| Build in year 4 | 7.2 | -15.4 to 34.5 | 65% | 19.4% |
| Build when plant is full (adaptive) | 7.8 | -13.4 to 36.0 | 66% | 19.2% |

Full tables: [`results/summary.md`](results/summary.md) · machine-readable: [`results/summary.json`](results/summary.json)

## Charts

![Demand vs capacity](results/01_demand_vs_capacity.png)
![Shortage probability](results/02_shortage_probability.png)
![NPV by strategy](results/03_npv_distribution.png)
![Build timing](results/05_build_timing.png)
![Tornado](results/04_tornado_sensitivity.png)

## Method

**1. Simulate the market.** For each of 10,000 paths, yearly demand growth, price growth and variable-cost growth are drawn from normal distributions and compounded over a 15-year horizon. Variable-cost volatility stands in for gas-price shocks.

**2. Model the incremental cash flows of the new plant.** Only demand above the existing plant's capacity counts as new volume, capped by the new plant's capacity and its ramp-up (60% → 85% → 100%):

```
new volume_t = min(demand_t, existing + new capacity_t) - min(demand_t, existing)
EBITDA_t     = new volume_t × (price_t - variable cost_t) - fixed opex
FCF_t        = EBITDA_t - tax_t - capex_t (+ salvage in the final year)
```

Capex is spread over a 2-year construction period, depreciated straight-line, and taxed at the 10% Kyrgyz profit-tax rate.

**3. Value it.** NPV at a 14% WACC, IRR (vectorised bisection), and payback for every path.

**4. Compare strategies.** Fixed decision years (0-10) and adaptive utilisation triggers (build once demand reaches 85-110% of capacity). All strategies run on the same simulated paths, so differences come from the strategy and not from sampling noise.

**5. Sensitivity.** A one-at-a-time tornado on the deterministic base case, and a bisection search for break-even demand growth.

## Assumptions

| Input | Value |
|---|---|
| Existing capacity / current demand | 25 / 21 million m² per year |
| Demand growth | 6% ± 5% per year |
| Price | 3.00 USD/m², +2% ± 3% per year |
| Variable cost | 1.90 USD/m², +2.5% ± 4% per year |
| New plant | 20 million m², 40M USD capex, 2-year build, 2.5M USD/yr fixed opex |
| Discount rate / tax | 14% / 10% |
| Horizon | 15 years, salvage at 20% of capex |

Change any value in `config/assumptions.yaml` and rerun.

## Limitations

- Growth shocks are independent year to year; real construction demand moves in multi-year cycles (an AR(1) or regime-switching model would be a natural extension).
- Unserved demand is assumed lost; in practice some could be met with imports, overtime or price increases.
- The 15-year horizon with a 20% salvage value undervalues plants built late, which slightly favours earlier builds.
- No financing structure, working capital or loss carry-forward is modelled.
- The adaptive rule assumes demand is observed perfectly at year end.

## Run it

```bash
pip install -r requirements.txt
python run.py          # writes charts and summaries to results/
python -m pytest -q    # unit tests for the cash-flow, NPV, IRR and payback logic
```

## Project structure

```
config/assumptions.yaml   all inputs in one place
src/model.py              simulation, cash flows, NPV, IRR, payback, trigger rule
run.py                    strategies, sensitivity, charts, summaries
tests/test_model.py       unit tests
results/                  generated charts and tables
```

**Tools:** Python, NumPy, Matplotlib, PyYAML, pytest
