"""Deterministic appraisal, sensitivity, break-even and Monte Carlo for a
HYPOTHETICAL 1 MW organic Rankine cycle project.

Every cost, price, rate, tax and incentive value below is an illustrative
placeholder chosen only to exercise the model. None is a market, statutory
or recommended value. Replace all of them with site-specific data.

Run from the repository root after ``pip install -e .``::

    python examples/basic_appraisal.py

Figures are written to ``examples/output/`` if matplotlib is installed.
"""

from __future__ import annotations

from pathlib import Path

from whpecon import (
    ProjectInputs,
    Normal,
    Triangular,
    Uniform,
    break_even,
    evaluate,
    format_summary,
    run_monte_carlo,
    tornado,
)

OUTPUT = Path(__file__).resolve().parent / "output"

# ---- illustrative inputs (hypothetical; replace with your own) -----------
project = ProjectInputs(
    name="Hypothetical 1 MW ORC (illustrative inputs)",
    net_capacity_kw=1000.0,
    installed_cost_per_kw=3000.0,        # illustrative
    fixed_om_per_kw_year=60.0,           # illustrative
    variable_om_per_mwh=5.0,             # illustrative
    capacity_factor=0.85,
    degradation_rate=0.005,
    project_life_years=20,
    electricity_price_per_mwh=90.0,      # illustrative
    electricity_price_escalation=0.02,   # illustrative
    om_escalation=0.02,                  # illustrative
    discount_rate=0.08,                  # illustrative
    inflation_rate=0.02,                 # illustrative
    income_tax_rate=0.25,                # illustrative, not a statutory rate
    depreciation="macrs5",
    incentive_fraction=0.10,             # illustrative, not a statutory incentive
    incentive_basis_reduction=0.5,       # illustrative
    debt_fraction=0.5,                   # illustrative
    debt_interest_rate=0.06,             # illustrative
    debt_term_years=10,
    salvage_fraction=0.05,               # illustrative
)

# ---- illustrative uncertainty ranges (hypothetical) ----------------------
uncertainty = {
    "capital_cost": Triangular(2.6e6, 3.0e6, 3.9e6),
    "electricity_price_per_mwh": Normal(90.0, 12.0, low=40.0, high=140.0),
    "capacity_factor": Triangular(0.70, 0.85, 0.92),
    "fixed_om_per_kw_year": Uniform(50.0, 80.0),
}


def main() -> None:
    print("All inputs in this example are hypothetical placeholders.\n")
    results = evaluate(project)
    print(format_summary(results, show_formula=False))

    print("\nAnnual cash flows, thousands of currency units")
    print(results.cash_flows.format(scale=1000.0))

    print()
    table = tornado(project, variation=0.10)
    print(table.format())

    print()
    for name in ("electricity_price_per_mwh", "capital_cost", "full_load_hours"):
        be = break_even(project, name)
        print(f"Break-even {name:<28} {be.value:>14,.2f}   "
              f"(base {float(project.get_parameter(name)):,.2f})")

    print()
    mc = run_monte_carlo(project, uncertainty, n_samples=5000, seed=1)
    print(mc.format())

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping figures")
        return

    OUTPUT.mkdir(exist_ok=True)
    cf = results.cash_flows

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.bar(cf.year, cf.after_tax_cash_flow / 1e3, color="#4c72b0", label="after-tax cash flow")
    ax.plot(cf.year, cf.cumulative_after_tax_cash_flow / 1e3, color="#c44e52", marker="o",
            ms=3, label="cumulative")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("year")
    ax.set_ylabel("thousand currency units")
    ax.set_title("Hypothetical project: after-tax project cash flow")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "cash_flow.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    rows = list(reversed(table.rows))
    for k, row in enumerate(rows):
        lo, hi = sorted((row.npv_low, row.npv_high))
        ax.barh(k, (hi - lo) / 1e3, left=lo / 1e3, color="#4c72b0")
    ax.axvline(table.base_npv / 1e3, color="black", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.parameter for r in rows], fontsize=8)
    ax.set_xlabel("after-tax NPV, thousand currency units")
    ax.set_title("Hypothetical project: +/-10 % one-at-a-time sensitivity")
    fig.tight_layout()
    fig.savefig(OUTPUT / "tornado.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.hist(mc.npv_after_tax / 1e3, bins=60, color="#4c72b0")
    for q in mc.percentiles("npv_after_tax"):
        ax.axvline(q / 1e3, color="#c44e52", lw=1.0)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("after-tax NPV, thousand currency units")
    ax.set_ylabel("samples")
    ax.set_title("Hypothetical project: Monte Carlo NPV (P10, P50, P90 marked)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "monte_carlo_npv.png", dpi=150)
    print(f"\nFigures written to {OUTPUT}")


if __name__ == "__main__":
    main()
