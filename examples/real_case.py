"""Run the model on published U.S. data (see data/SOURCES.md).

Three things are printed:

1. A reproduction of the "cost of power" ranges in Table 1 of the U.S. EPA
   fact sheet "Waste Heat to Power Systems" from the fact sheet's own cost
   inputs and financing assumptions (10 years, 15 %, 7,500 h/yr).
2. The levelised cost for every technology and size class in Table 4 of the
   U.S. DOE fact sheet "Waste Heat to Power" (2021), on the EPA basis.
3. An appraisal of the 1-5 MW ORC class against EIA average industrial
   electricity prices for 2025.

Run from the repository root after ``pip install -e .``::

    python examples/real_case.py

The script reads only files committed in ``data/`` and ``examples/``; it
does not access the network.
"""

from __future__ import annotations

import csv
from pathlib import Path

from whpecon import (
    ProjectInputs,
    break_even,
    capital_recovery_factor,
    evaluate,
    load_project_file,
    tornado,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EXAMPLES = ROOT / "examples"


def read_csv(name: str) -> list[dict[str, str]]:
    with open(DATA / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def screening_case(cost_per_kw: float, om_per_kwh: float, hours: float, years: int,
                   rate: float, price_per_mwh: float = 0.0) -> ProjectInputs:
    """Pre-tax, constant-money case on the EPA fact-sheet basis.

    The capacity is arbitrary (1,000 kW): levelised cost, IRR and payback do
    not depend on it.
    """
    return ProjectInputs(
        net_capacity_kw=1000.0,
        installed_cost_per_kw=cost_per_kw,
        variable_om_per_mwh=om_per_kwh * 1000.0,
        operating_hours=hours,
        project_life_years=years,
        discount_rate=rate,
        electricity_price_per_mwh=price_per_mwh,
    )


def reproduce_epa_table1() -> None:
    table = read_csv("epa_whp_fact_sheet_table1.csv")
    assumptions = {r["edition"]: r for r in read_csv("epa_whp_fact_sheet_assumptions.csv")}
    print("1. EPA 'Waste Heat to Power Systems', Table 1: published vs recomputed ($/kWh)")
    print("   recomputed = installed cost x CRF(cost of capital, years) / hours [+ O&M]")
    header = (f"   {'edition':<8} {'column':<6} {'end':<5} {'$/kW':>6} {'O&M':>6} "
              f"{'amortized capital':>26} {'total power cost':>26}")
    print(header)
    print(f"   {'':<8} {'':<6} {'':<5} {'':>6} {'':>6} "
          f"{'publ.':>8} {'model':>8} {'diff':>8} {'publ.':>8} {'model':>8} {'diff':>8}")
    for edition, column in (("2012-05", "all"), ("2022-04", "ORC")):
        rows = {r["item"]: r for r in table if r["edition"] == edition and r["column"] == column}
        a = assumptions[edition]
        years = int(a["amortization_years"])
        rate = float(a["cost_of_capital"])
        hours = float(a["annual_operating_hours"])
        for end in ("low", "high"):
            cost = float(rows["installed_cost"][end])
            om = float(rows["om_cost"][end])
            res = evaluate(screening_case(cost, om, hours, years, rate))
            total = res.lcoe_nominal / 1000.0                      # $/kWh
            amortized = total - om
            pub_amort = float(rows["amortized_capital"][end])
            pub_total = float(rows["total_power_cost"][end])
            print(f"   {edition:<8} {column:<6} {end:<5} {cost:>6,.0f} {om:>6.3f} "
                  f"{pub_amort:>8.3f} {amortized:>8.4f} {amortized / pub_amort - 1:>+8.1%} "
                  f"{pub_total:>8.3f} {total:>8.4f} {total / pub_total - 1:>+8.1%}")
    a = assumptions["2022-04"]
    crf = capital_recovery_factor(float(a["cost_of_capital"]), int(a["amortization_years"]))
    print(f"   CRF(15 %, 10 yr) = {crf:.6f} per year")


def lcoe_by_size_class() -> None:
    a = read_csv("epa_whp_fact_sheet_assumptions.csv")[0]
    years, rate, hours = int(a["amortization_years"]), float(a["cost_of_capital"]), float(
        a["annual_operating_hours"])
    print()
    print("2. DOE 2021 Table 4 costs on the EPA basis (10 yr, 15 %, 7,500 h/yr)")
    print(f"   {'technology':<10} {'size class':<12} {'$/kW':>6} {'O&M $/kWh':>10} "
          f"{'capital $/kWh':>14} {'LCOE $/kWh':>11}")
    for r in read_csv("doe_whp_fact_sheet_2021_table4.csv"):
        cost = float(r["installed_cost_usd_per_kw"])
        om = float(r["om_cost_usd_per_kwh"])
        lcoe = evaluate(screening_case(cost, om, hours, years, rate)).lcoe_nominal / 1000.0
        print(f"   {r['technology']:<10} {r['size_class']:<12} {cost:>6,.0f} {om:>10.3f} "
              f"{lcoe - om:>14.4f} {lcoe:>11.4f}")


def appraise_against_eia_prices() -> None:
    project = load_project_file(EXAMPLES / "real_inputs_doe_orc_1to5mw_us2025.json")
    base = project.inputs
    print()
    print("3. ORC, 1-5 MW class (DOE 2021: $3,000/kW, $0.012/kWh), 2,000 kW assumed,")
    print("   7,500 h/yr, 10-year horizon, 15 % discount rate, pre-tax, no escalation,")
    print("   against EIA 2025 average industrial prices")
    res0 = evaluate(base)
    print(f"   LCOE = {res0.lcoe_nominal:.2f} $/MWh for every row (it does not depend on the price)")
    print(f"   {'area':<14} {'price $/MWh':>11} {'NPV $':>12} {'IRR':>7} {'payback yr':>10} "
          f"{'disc. payback':>13} {'break-even $/kW':>15}")
    for r in read_csv("eia_epa2025_table2_10_industrial_price.csv"):
        price = float(r["industrial_price_2025_cents_per_kwh"]) * 10.0   # cents/kWh -> $/MWh
        case = base.with_parameter("electricity_price_per_mwh", price)
        res = evaluate(case)
        irr = "n/a" if res.irr_pretax.value is None else f"{res.irr_pretax.value:.1%}"
        pay = "none" if res.simple_payback_years is None else f"{res.simple_payback_years:.2f}"
        dpay = ("> 10 yr" if res.discounted_payback_years is None
                else f"{res.discounted_payback_years:.2f}")
        be = break_even(case, "installed_cost_per_kw", metric="npv_pretax")
        print(f"   {r['area']:<14} {price:>11.1f} {res.npv_pretax:>12,.0f} {irr:>7} {pay:>10} "
              f"{dpay:>13} {be.value:>15,.0f}")
    be_price = break_even(base, "electricity_price_per_mwh", metric="npv_pretax")
    print(f"   Break-even electricity price (NPV = 0): {be_price.value:.2f} $/MWh")
    print()
    print("   Sensitivity of the U.S.-average case (+/-10 % on each input):")
    table = tornado(base, parameters=["electricity_price_per_mwh", "full_load_hours",
                                      "capital_cost", "discount_rate", "variable_om_per_mwh"],
                    npv_metric="npv_pretax")
    for line in table.format().splitlines():
        print("   " + line)


def main() -> None:
    print("Real-data test of whpecon. Sources and retrieval dates: data/SOURCES.md")
    print("Costs are as published (2012, 2021); prices are 2025. No inflation adjustment.")
    print()
    reproduce_epa_table1()
    lcoe_by_size_class()
    appraise_against_eia_prices()


if __name__ == "__main__":
    main()
