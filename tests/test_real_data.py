"""Tests on published data committed in data/ (offline; see data/SOURCES.md).

The expected values are computed here by hand formulas, independently of the
model. Where a test compares with a figure printed by the publisher, the
difference found is recorded as it is; no input was adjusted to reduce it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from whpecon import ProjectInputs, break_even, evaluate, load_project_file
from whpecon.cli import main

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
EXAMPLES = REPO / "examples"
REAL_INPUT_FILES = sorted(EXAMPLES.glob("real_inputs_*.json"))


def read_csv(name: str) -> list[dict[str, str]]:
    with open(DATA / name, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def epa_table1() -> dict[tuple[str, str, str], tuple[float, float]]:
    return {(r["edition"], r["column"], r["item"]): (float(r["low"]), float(r["high"]))
            for r in read_csv("epa_whp_fact_sheet_table1.csv")}


@pytest.fixture(scope="module")
def epa_basis() -> dict[str, float]:
    rows = read_csv("epa_whp_fact_sheet_assumptions.csv")
    # both editions state the same basis
    assert len({(r["amortization_years"], r["cost_of_capital"], r["annual_operating_hours"])
                for r in rows}) == 1
    r = rows[0]
    return {"years": int(r["amortization_years"]), "rate": float(r["cost_of_capital"]),
            "hours": float(r["annual_operating_hours"])}


@pytest.fixture(scope="module")
def doe_table4() -> list[dict[str, str]]:
    return read_csv("doe_whp_fact_sheet_2021_table4.csv")


@pytest.fixture(scope="module")
def eia_prices() -> dict[str, float]:
    """Area -> 2025 average industrial price in $/MWh."""
    return {r["area"]: float(r["industrial_price_2025_cents_per_kwh"]) * 10.0
            for r in read_csv("eia_epa2025_table2_10_industrial_price.csv")}


def crf_textbook(i: float, n: int) -> float:
    return i * (1 + i) ** n / ((1 + i) ** n - 1)


def screening_case(cost_per_kw, om_per_kwh, basis, price_per_mwh=0.0) -> ProjectInputs:
    return ProjectInputs(
        net_capacity_kw=1000.0, installed_cost_per_kw=cost_per_kw,
        variable_om_per_mwh=om_per_kwh * 1000.0, operating_hours=basis["hours"],
        project_life_years=basis["years"], discount_rate=basis["rate"],
        electricity_price_per_mwh=price_per_mwh)


# ------------------------------------------------------- data integrity

def test_two_sources_agree_on_cost_ranges(epa_table1, doe_table4):
    """The EPA (2022) ranges are the extremes of the DOE (2021) size classes.
    The two documents were retrieved separately, so this also guards against
    transcription errors."""
    for tech in ("ORC", "SRC"):
        costs = [float(r["installed_cost_usd_per_kw"]) for r in doe_table4 if r["technology"] == tech]
        oms = [float(r["om_cost_usd_per_kwh"]) for r in doe_table4 if r["technology"] == tech]
        assert len(costs) == 5
        assert epa_table1[("2022-04", tech, "installed_cost")] == (min(costs), max(costs))
        assert epa_table1[("2022-04", tech, "om_cost")] == (min(oms), max(oms))


def test_sources_file_documents_every_data_file():
    text = (DATA / "SOURCES.md").read_text(encoding="utf-8")
    for path in DATA.glob("*.csv"):
        assert path.name in text, f"{path.name} is not documented in SOURCES.md"
    for fragment in (
        "https://www.epa.gov/sites/default/files/2015-07/documents/waste_heat_to_power_systems.pdf",
        "https://19january2017snapshot.epa.gov/",
        "https://betterbuildingssolutioncenter.energy.gov/",
        "https://www.eia.gov/electricity/annual/html/epa_02_10.html",
        "2026-12-31",
    ):
        assert fragment in text


def test_eia_prices_are_plausible_transcriptions(eia_prices):
    assert set(eia_prices) == {"U.S. Total", "California", "Indiana", "Louisiana", "Ohio",
                               "Pennsylvania", "Texas"}
    assert eia_prices["U.S. Total"] == pytest.approx(85.1)
    assert all(20.0 < p < 400.0 for p in eia_prices.values())     # $/MWh, unit sanity check


# --------------------------------------------- annotated real-input files

def test_real_input_files_exist():
    assert len(REAL_INPUT_FILES) == 3


@pytest.mark.parametrize("path", REAL_INPUT_FILES, ids=lambda p: p.name)
def test_every_real_input_is_sourced_or_marked_as_assumption(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    fields = set(doc["project"]) - {"name"}
    sources = {k for k in doc["_sources"] if not k.startswith("_")}
    assumptions = {k for k in doc["_assumptions"] if not k.startswith("_")}
    assert sources.isdisjoint(assumptions)
    assert fields == sources | assumptions
    assert all("ASSUMPTION" in doc["_assumptions"][k] for k in assumptions)
    assert "_all_other_inputs" in doc["_assumptions"]
    # inputs that are not listed must really be at their neutral defaults
    p = load_project_file(path).inputs
    assert (p.fixed_om_per_kw_year, p.degradation_rate, p.income_tax_rate, p.incentive_fraction,
            p.debt_fraction, p.salvage_fraction, p.inflation_rate, p.om_escalation,
            p.electricity_price_escalation, p.carbon_price_per_tonne) == (0.0,) * 10
    assert p.construction_years == 1


@pytest.mark.parametrize(
    "filename, tech, size_class",
    [("real_inputs_doe_orc_1to5mw_us2025.json", "ORC", "1-5 MW"),
     ("real_inputs_epa2022_orc_low_cost.json", "ORC", ">20 MW"),
     ("real_inputs_epa2022_orc_high_cost.json", "ORC", "50-500 kW")],
)
def test_real_input_values_match_the_data_files(filename, tech, size_class, doe_table4,
                                                epa_basis, eia_prices):
    p = load_project_file(EXAMPLES / filename).inputs
    (row,) = [r for r in doe_table4 if r["technology"] == tech and r["size_class"] == size_class]
    assert p.installed_cost_per_kw == float(row["installed_cost_usd_per_kw"])
    assert p.variable_om_per_mwh == pytest.approx(float(row["om_cost_usd_per_kwh"]) * 1000.0)
    assert p.operating_hours == epa_basis["hours"]
    assert p.project_life_years == epa_basis["years"]
    assert p.discount_rate == epa_basis["rate"]
    assert p.electricity_price_per_mwh == pytest.approx(eia_prices["U.S. Total"])


# ---------------------------------------- reproduction of EPA Table 1

def test_epa_capital_recovery_factor(epa_basis):
    res = evaluate(screening_case(3000.0, 0.012, epa_basis))
    assert res.capital_recovery_factor == pytest.approx(crf_textbook(0.15, 10), rel=1e-12)
    assert res.capital_recovery_factor == pytest.approx(0.199252, abs=5e-7)


@pytest.mark.parametrize(
    "edition, column, end, diff_amortized, diff_total",
    [
        ("2012-05", "all", "low", -0.034, -0.031),
        ("2012-05", "all", "high", -0.150, +0.010),
        ("2022-04", "ORC", "low", -0.082, -0.009),
        ("2022-04", "ORC", "high", -0.044, +0.100),
    ],
)
def test_epa_table1_cost_of_power(epa_table1, epa_basis, edition, column, end,
                                  diff_amortized, diff_total):
    """Model LCOE on EPA's stated basis versus the range EPA printed.

    The model must equal the hand formula exactly. The differences from the
    printed figures are the ones reported in the README (to 0.1 percentage
    point); they are recorded, not minimised.
    """
    k = 0 if end == "low" else 1
    cost = epa_table1[(edition, column, "installed_cost")][k]
    om = epa_table1[(edition, column, "om_cost")][k]
    published_amortized = epa_table1[(edition, column, "amortized_capital")][k]
    published_total = epa_table1[(edition, column, "total_power_cost")][k]

    amortized_by_hand = cost * crf_textbook(epa_basis["rate"], epa_basis["years"]) / epa_basis["hours"]
    lcoe = evaluate(screening_case(cost, om, epa_basis)).lcoe_nominal / 1000.0   # $/kWh
    assert lcoe == pytest.approx(amortized_by_hand + om, rel=1e-12)

    assert (lcoe - om) / published_amortized - 1.0 == pytest.approx(diff_amortized, abs=0.001)
    assert lcoe / published_total - 1.0 == pytest.approx(diff_total, abs=0.001)


def test_epa_2022_edition_reprints_the_2012_cost_of_power(epa_table1):
    """Documented observation used in the README discussion: the 2022 edition
    changed the installed-cost and O&M ranges but prints the same amortized
    capital and total power cost ranges as the 2012 edition."""
    for item in ("amortized_capital", "total_power_cost"):
        assert epa_table1[("2022-04", "ORC", item)] == epa_table1[("2012-05", "all", item)]
    assert epa_table1[("2022-04", "ORC", "installed_cost")] != epa_table1[("2012-05", "all", "installed_cost")]
    # neither printed table is additive at both ends: total != amortized + O&M
    for edition, column in (("2012-05", "all"), ("2022-04", "ORC")):
        a = epa_table1[(edition, column, "amortized_capital")]
        o = epa_table1[(edition, column, "om_cost")]
        t = epa_table1[(edition, column, "total_power_cost")]
        assert t[1] < a[1] + o[1] - 0.01


def test_published_low_end_reproduced_within_a_few_percent(epa_table1, epa_basis):
    """Summary statement in the README: the total-power-cost figures that can
    be reproduced are the low ends of both editions and the 2012 high end."""
    for edition, column, k in (("2012-05", "all", 0), ("2012-05", "all", 1), ("2022-04", "ORC", 0)):
        cost = epa_table1[(edition, column, "installed_cost")][k]
        om = epa_table1[(edition, column, "om_cost")][k]
        lcoe = evaluate(screening_case(cost, om, epa_basis)).lcoe_nominal / 1000.0
        assert lcoe == pytest.approx(epa_table1[(edition, column, "total_power_cost")][k], rel=0.035)


# --------------------------------------------- DOE Table 4 size classes

def test_levelised_cost_by_size_class(doe_table4, epa_basis):
    crf = crf_textbook(epa_basis["rate"], epa_basis["years"])
    lcoe: dict[tuple[str, str], float] = {}
    for r in doe_table4:
        cost, om = float(r["installed_cost_usd_per_kw"]), float(r["om_cost_usd_per_kwh"])
        value = evaluate(screening_case(cost, om, epa_basis)).lcoe_nominal / 1000.0
        assert value == pytest.approx(cost * crf / epa_basis["hours"] + om, rel=1e-12)
        lcoe[(r["technology"], r["size_class"])] = value
    classes = ["50-500 kW", "500-1000 kW", "1-5 MW", "5-20 MW", ">20 MW"]
    for tech in ("ORC", "SRC"):
        series = [lcoe[(tech, c)] for c in classes]
        assert series == sorted(series, reverse=True)           # economies of scale
    assert all(lcoe[("ORC", c)] > lcoe[("SRC", c)] for c in classes)
    # values quoted in the README
    assert lcoe[("ORC", "1-5 MW")] == pytest.approx(0.0917, abs=5e-5)
    assert lcoe[("SRC", ">20 MW")] == pytest.approx(0.0369, abs=5e-5)
    assert lcoe[("ORC", "50-500 kW")] == pytest.approx(0.1376, abs=5e-5)


# -------------------------------- appraisal against EIA industrial prices

def test_appraisal_against_eia_prices(eia_prices, epa_basis):
    base = load_project_file(EXAMPLES / "real_inputs_doe_orc_1to5mw_us2025.json").inputs
    n, i, hours = epa_basis["years"], epa_basis["rate"], epa_basis["hours"]
    pwf = (1 - (1 + i) ** -n) / i
    cost_per_kw, om = 3000.0, 12.0                    # $/kW, $/MWh (DOE Table 4, ORC 1-5 MW)
    lcoe = cost_per_kw * crf_textbook(i, n) / hours * 1000.0 + om          # $/MWh
    assert evaluate(base).lcoe_nominal == pytest.approx(lcoe, rel=1e-12)
    assert lcoe == pytest.approx(91.70, abs=0.005)

    positive = []
    for area, price in eia_prices.items():
        case = base.with_parameter("electricity_price_per_mwh", price)
        res = evaluate(case)
        saving_per_kw = hours / 1000.0 * (price - om)                      # $/kW-yr
        npv_by_hand = base.net_capacity_kw * (-cost_per_kw + saving_per_kw * pwf)
        assert res.npv_pretax == pytest.approx(npv_by_hand, rel=1e-10, abs=1e-6)
        assert res.npv_after_tax == res.npv_pretax                         # no tax in this case
        assert (res.npv_pretax > 0) == (price > lcoe)
        assert res.simple_payback_years == pytest.approx(cost_per_kw / saving_per_kw, rel=1e-10)
        irr = res.irr_pretax.value
        assert irr * (1 + irr) ** n / ((1 + irr) ** n - 1) == pytest.approx(
            saving_per_kw / cost_per_kw, rel=1e-9)
        assert (irr > i) == (price > lcoe)
        be = break_even(case, "installed_cost_per_kw", metric="npv_pretax")
        assert be.value == pytest.approx(saving_per_kw * pwf, rel=1e-9)
        if res.npv_pretax > 0:
            positive.append(area)
            assert res.discounted_payback_years is not None
        else:
            assert res.discounted_payback_years is None

    be_price = break_even(base, "electricity_price_per_mwh", metric="npv_pretax")
    assert be_price.value == pytest.approx(lcoe, rel=1e-9)

    # figures quoted in the README table
    assert sorted(positive) == ["California", "Pennsylvania"]
    us = evaluate(base)
    assert us.npv_pretax == pytest.approx(-496_920, abs=1.0)
    assert us.irr_pretax.value == pytest.approx(0.128, abs=0.0005)
    assert us.simple_payback_years == pytest.approx(5.47, abs=0.005)


def test_cli_runs_on_real_input_file(capsys):
    code = main([str(EXAMPLES / "real_inputs_doe_orc_1to5mw_us2025.json"), "--no-formula",
                 "--break-even", "electricity_price_per_mwh"])
    out = capsys.readouterr().out
    assert code == 0
    assert "REAL-DATA CASE" in out
    assert "91.70 per MWh" in out
    assert "Break-even electricity_price_per_mwh (after-tax project NPV = 0): 91.70" in out
