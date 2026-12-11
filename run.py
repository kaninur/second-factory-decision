"""Run the full second-factory analysis and write charts + summary to results/.

Usage:  python run.py [--config config/assumptions.yaml]
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model import (incremental_cash_flows, irr, load_assumptions, npv,
                       payback_year, simulate_paths, trigger_build_year)

# Palette: fixed categorical order, recessive greys for axes/text.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight",
})

TRIGGER = 1.00  # adaptive rule: decide to build once demand reaches 100% of existing capacity
TIMING_YEARS = range(0, 11)
TRIGGER_LEVELS = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10]


# ---------------------------------------------------------------- analysis
def evaluate(a, paths, build_year):
    cf = incremental_cash_flows(a, paths, build_year)
    v = npv(cf["fcf"], a["finance"]["discount_rate"])
    r = irr(cf["fcf"])
    b = np.broadcast_to(np.asarray(build_year), v.shape)
    built = b >= 0
    pb = payback_year(cf["fcf"]) - np.where(b >= 0, b, 0)  # years after the decision
    return {
        "npv": v,
        "summary": {
            "mean_npv": float(v.mean()),
            "median_npv": float(np.median(v)),
            "p5_npv": float(np.percentile(v, 5)),
            "p95_npv": float(np.percentile(v, 95)),
            "prob_npv_positive": float((v > 0).mean()),
            "prob_plant_built": float(built.mean()),
            "median_irr": float(np.nanmedian(r[built])) if built.any() else None,
            "median_payback_years_after_decision": float(np.nanmedian(pb[built])) if built.any() and
            np.isfinite(pb[built]).any() else None,
        },
    }


def base_npv(a, build_year=0):
    p = simulate_paths(a, deterministic=True)
    cf = incremental_cash_flows(a, p, build_year)
    return float(npv(cf["fcf"], a["finance"]["discount_rate"])[0])


def set_in(a, keys, value):
    b = copy.deepcopy(a)
    d = b
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value
    return b


SENSITIVITIES = [  # label, path in config, low, high
    ("Demand growth (3% to 9%/yr)", ("market", "growth_mean"), 0.03, 0.09),
    ("Selling price (-15% / +15%)", ("market", "price_usd_per_m2"), 2.55, 3.45),
    ("Variable cost (+15% / -15%)", ("costs", "variable_cost_usd_per_m2"), 2.185, 1.615),
    ("Capex (+25% / -25%)", ("new_plant", "capex"), 50.0, 30.0),
    ("Discount rate (17% / 11%)", ("finance", "discount_rate"), 0.17, 0.11),
    ("Fixed opex (+40% / -40%)", ("new_plant", "fixed_opex"), 3.5, 1.5),
]


def tornado(a):
    rows = []
    for label, keys, lo, hi in SENSITIVITIES:
        rows.append((label, base_npv(set_in(a, keys, lo)), base_npv(set_in(a, keys, hi))))
    rows.sort(key=lambda r: abs(r[2] - r[1]))
    return rows


def breakeven_growth(a, lo=0.0, hi=0.15):
    """Mean demand growth at which the base-case NPV of building now is zero."""
    f = lambda g: base_npv(set_in(a, ("market", "growth_mean"), g))
    if np.sign(f(lo)) == np.sign(f(hi)):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.sign(f(mid)) == np.sign(f(lo)) else (lo, mid)
    return (lo + hi) / 2


def timing_sweep(a, paths):
    r = a["finance"]["discount_rate"]
    rows = []
    for b in TIMING_YEARS:
        v = npv(incremental_cash_flows(a, paths, b)["fcf"], r)
        rows.append({"decision_year": b, "mean_npv": float(v.mean()), "prob_npv_positive": float((v > 0).mean())})
    return rows


def trigger_sweep(a, paths):
    r = a["finance"]["discount_rate"]
    rows = []
    for t in TRIGGER_LEVELS:
        b = trigger_build_year(a, paths, t)
        v = npv(incremental_cash_flows(a, paths, b)["fcf"], r)
        rows.append({"utilisation_trigger": t, "mean_npv": float(v.mean()),
                     "prob_npv_positive": float((v > 0).mean()),
                     "median_decision_year": float(np.median(b[b >= 0])) if (b >= 0).any() else None})
    return rows


# ---------------------------------------------------------------- charts
def chart_timing(rows, adaptive_mean, out):
    x = [r["decision_year"] for r in rows]
    y = [r["mean_npv"] for r in rows]
    best = int(np.argmax(y))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6, label="Fixed decision year")
    ax.axhline(adaptive_mean, color=ORANGE, lw=2, ls="--", label="Adaptive rule: build when plant is full")
    ax.axhline(0, color=INK, lw=1)
    ax.annotate(f"Best fixed year: {x[best]}\n(mean NPV {y[best]:.1f}M)", (x[best], y[best]),
                xytext=(x[best] + 1.2, y[best] - 6), color=INK, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xticks(x)
    ax.set_xlabel("Year the decision to build is taken (0 = today)")
    ax.set_ylabel("Mean NPV, USD millions")
    ax.set_title("When to build: expected NPV by decision year")
    ax.legend(frameon=False, loc="lower center", fontsize=9)
    fig.savefig(out / "05_build_timing.png")
    plt.close(fig)


def chart_capacity(a, paths, out):
    H = a["horizon_years"]
    yrs = np.arange(1, H + 1)
    d = paths.demand
    p5, p25, p50, p75, p95 = np.percentile(d, [5, 25, 50, 75, 95], axis=0)
    cap1 = a["existing_plant"]["capacity"]
    cap2 = cap1 + a["new_plant"]["capacity"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(yrs, p5, p95, color=BLUE, alpha=0.15, lw=0, label="Demand, 90% range")
    ax.fill_between(yrs, p25, p75, color=BLUE, alpha=0.30, lw=0, label="Demand, 50% range")
    ax.plot(yrs, p50, color=BLUE, lw=2, label="Demand, median")
    ax.axhline(cap1, color=ORANGE, lw=2, ls="--")
    ax.axhline(cap2, color=AQUA, lw=2, ls="--")
    ax.text(H, cap1, " Existing plant", va="center", color=INK, fontsize=9)
    ax.text(H, cap2, " With second plant", va="center", color=INK, fontsize=9)
    ax.set_xlim(1, H)
    ax.set_xlabel("Year")
    ax.set_ylabel("Million m² of board per year")
    ax.set_title("Simulated demand vs. production capacity")
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(out / "01_demand_vs_capacity.png")
    plt.close(fig)


def chart_shortage(a, paths, out):
    yrs = np.arange(1, a["horizon_years"] + 1)
    prob = (paths.demand > a["existing_plant"]["capacity"]).mean(axis=0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(yrs, prob * 100, color=BLUE, width=0.7)
    for x, y in zip(yrs, prob):
        if x in (1, 3, 5, 10, 15):
            ax.text(x, y * 100 + 2, f"{y:.0%}", ha="center", color=INK, fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_xticks(yrs)
    ax.set_xlabel("Year")
    ax.set_ylabel("Probability (%)")
    ax.set_title("Chance that demand exceeds existing capacity")
    fig.savefig(out / "02_shortage_probability.png")
    plt.close(fig)


def chart_npv(results, out):
    """Percentile range per strategy: P5-P95 whisker, P25-P75 bar, median dot."""
    names = list(results)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, n in enumerate(names):
        v = results[n]["npv"]
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        ax.plot([p5, p95], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        ax.barh(i, p75 - p25, left=p25, height=0.42, color=BLUE, alpha=0.45)
        ax.plot(p50, i, "o", color=BLUE, ms=8, mec="white", mew=2)
        ax.text(p95 + 2, i, f"P(NPV>0) = {results[n]['summary']['prob_npv_positive']:.0%}",
                va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.grid(axis="y", visible=False)
    lo = min(np.percentile(results[n]["npv"], 5) for n in names)
    hi = max(np.percentile(results[n]["npv"], 95) for n in names)
    ax.set_xlim(lo - 5, hi + 22)
    ax.set_xlabel("NPV, USD millions  (line = 5th-95th percentile, bar = 25th-75th, dot = median)")
    ax.set_title("NPV range by build strategy (10,000 simulations)")
    fig.savefig(out / "03_npv_distribution.png")
    plt.close(fig)


def chart_tornado(rows, base, out):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))
    for i, (label, lo, hi) in enumerate(rows):
        ax.barh(i, lo - base, left=base, color=ORANGE, height=0.6)
        ax.barh(i, hi - base, left=base, color=BLUE, height=0.6)
        ax.text(min(lo, hi) - 1, i, f"{min(lo, hi):.0f}", va="center", ha="right", fontsize=8, color=INK)
        ax.text(max(lo, hi) + 1, i, f"{max(lo, hi):.0f}", va="center", ha="left", fontsize=8, color=INK)
    ax.axvline(base, color=INK, lw=1)
    lo_all = min(min(r[1], r[2]) for r in rows)
    hi_all = max(max(r[1], r[2]) for r in rows)
    ax.set_xlim(lo_all - 6, hi_all + 5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("NPV of building now, USD millions")
    ax.set_title(f"What drives the NPV (base case = {base:.1f}M)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Unfavourable case"),
                       Patch(color=BLUE, label="Favourable case")],
              frameon=False, loc="lower right", fontsize=9)
    fig.savefig(out / "04_tornado_sensitivity.png")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/assumptions.yaml")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    a = load_assumptions(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = simulate_paths(a)
    strategies = {f"Build in year {b}" if b else "Build now": b for b in a["decision"]["build_years"]}
    strategies["Build when plant is full (adaptive)"] = trigger_build_year(a, paths, TRIGGER)
    results = {name: evaluate(a, paths, b) for name, b in strategies.items()}

    cap1 = a["existing_plant"]["capacity"]
    shortage = (paths.demand > cap1).mean(axis=0)
    lost_volume = np.maximum(paths.demand - cap1, 0)
    lost_margin = lost_volume * (paths.price - paths.variable_cost)

    rows = tornado(a)
    base = base_npv(a)
    be = breakeven_growth(a)

    chart_capacity(a, paths, out)
    chart_shortage(a, paths, out)
    chart_npv(results, out)
    chart_tornado(rows, base, out)
    timing = timing_sweep(a, paths)
    triggers = trigger_sweep(a, paths)
    chart_timing(timing, results["Build when plant is full (adaptive)"]["summary"]["mean_npv"], out)

    first_year_50 = int(np.argmax(shortage >= 0.5) + 1) if (shortage >= 0.5).any() else None
    summary = {
        "assumptions_file": args.config,
        "n_simulations": a["n_simulations"],
        "capacity": {
            "prob_shortage_by_year": {int(i + 1): round(float(p), 3) for i, p in enumerate(shortage)},
            "first_year_shortage_more_likely_than_not": first_year_50,
            "expected_lost_volume_m_m2_without_plant": round(float(lost_volume.sum(axis=1).mean()), 1),
            "expected_lost_gross_margin_usd_m_without_plant": round(float(lost_margin.sum(axis=1).mean()), 1),
        },
        "strategies": {n: {k: (round(v, 3) if isinstance(v, float) else v)
                           for k, v in r["summary"].items()} for n, r in results.items()},
        "base_case_npv_build_now": round(base, 2),
        "breakeven_mean_growth": round(be, 4) if be is not None else None,
        "tornado": [{"driver": l, "npv_low_case": round(lo, 2), "npv_high_case": round(hi, 2)}
                    for l, lo, hi in reversed(rows)],
        "timing_sweep": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in timing],
        "trigger_sweep": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in triggers],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, out / "summary.md")
    print(json.dumps(summary, indent=2))


def write_markdown(s, path):
    lines = ["# Results summary", "",
             f"{s['n_simulations']:,} Monte Carlo simulations. All figures in USD millions.", "",
             "## Strategy comparison", "",
             "| Strategy | Mean NPV | P5 NPV | P95 NPV | P(NPV > 0) | Median IRR | Median payback (years after decision) | P(plant built) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r in s["strategies"].items():
        irr_txt = f"{r['median_irr']:.1%}" if r["median_irr"] is not None else "-"
        pb_txt = f"{r['median_payback_years_after_decision']:.0f}" if r["median_payback_years_after_decision"] is not None else "-"
        lines.append(f"| {n} | {r['mean_npv']:.1f} | {r['p5_npv']:.1f} | {r['p95_npv']:.1f} | "
                     f"{r['prob_npv_positive']:.0%} | {irr_txt} | {pb_txt} | {r['prob_plant_built']:.0%} |")
    c = s["capacity"]
    lines += ["", "## Capacity risk without a second plant", "",
              f"- Demand exceeds existing capacity in more than half of simulations from year "
              f"{c['first_year_shortage_more_likely_than_not']}.",
              f"- Expected lost sales over the horizon: {c['expected_lost_volume_m_m2_without_plant']} million m², "
              f"worth {c['expected_lost_gross_margin_usd_m_without_plant']}M of gross margin (undiscounted).",
              "", "## Sensitivity (base case, build now)", "",
              f"Base-case NPV: {s['base_case_npv_build_now']}M. "
              f"Break-even mean demand growth: "
              f"{s['breakeven_mean_growth']:.1%} per year." if s["breakeven_mean_growth"] is not None else "",
              "", "| Driver | NPV, unfavourable | NPV, favourable |", "|---|---:|---:|"]
    for t in s["tornado"]:
        lines.append(f"| {t['driver']} | {t['npv_low_case']:.1f} | {t['npv_high_case']:.1f} |")
    lines += ["", "## Timing: fixed decision year", "",
              "| Decision year | Mean NPV | P(NPV > 0) |", "|---:|---:|---:|"]
    for t in s["timing_sweep"]:
        lines.append(f"| {t['decision_year']} | {t['mean_npv']:.1f} | {t['prob_npv_positive']:.0%} |")
    lines += ["", "## Timing: adaptive utilisation trigger", "",
              "| Build when demand reaches | Mean NPV | P(NPV > 0) | Median decision year |",
              "|---:|---:|---:|---:|"]
    for t in s["trigger_sweep"]:
        lines.append(f"| {t['utilisation_trigger']:.0%} of capacity | {t['mean_npv']:.1f} | "
                     f"{t['prob_npv_positive']:.0%} | {t['median_decision_year']:.0f} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
