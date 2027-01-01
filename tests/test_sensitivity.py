"""Tornado table and break-even solver."""

from __future__ import annotations

import dataclasses

import pytest

from whpecon import break_even, evaluate, tornado
from whpecon.sensitivity import DEFAULT_TORNADO_PARAMETERS


# ------------------------------------------------------------ break-even

@pytest.mark.parametrize(
    "parameter",
    ["electricity_price_per_mwh", "capital_cost", "installed_cost_per_kw",
     "full_load_hours", "discount_rate", "fixed_om_per_kw_year"],
)
def test_break_even_gives_zero_npv(full_project, parameter):
    be = break_even(full_project, parameter)
    assert be.value is not None, be.reason
    at = evaluate(full_project.with_parameter(parameter, be.value))
    assert abs(at.npv_after_tax) < 1e-8 * full_project.capital_cost
    assert abs(be.residual) < 1e-8 * full_project.capital_cost


def test_break_even_price_closed_form(annuity_project):
    """No tax, no escalation: the break-even price is the LCOE,
    (C CRF + fixed O&M) / E + variable O&M."""
    p = annuity_project
    res = evaluate(p)
    expected = (p.capital_cost * res.capital_recovery_factor + 45.0 * 750.0) \
        / p.first_year_energy_mwh + 4.0
    be = break_even(p, "electricity_price_per_mwh")
    assert be.value == pytest.approx(expected, rel=1e-9)
    assert be.value == pytest.approx(res.lcoe_nominal, rel=1e-9)


def test_break_even_capital_cost_closed_form(annuity_project):
    """No tax: break-even capital cost = A * PWF(i, n)."""
    p = annuity_project
    i, n = p.discount_rate, p.project_life_years
    annual = p.first_year_energy_mwh * (85.0 - 4.0) - 45.0 * 750.0
    be = break_even(p, "capital_cost")
    assert be.value == pytest.approx(annual * (1 - (1 + i) ** -n) / i, rel=1e-9)


def test_break_even_discount_rate_is_irr(full_project):
    be = break_even(full_project, "discount_rate")
    assert be.value == pytest.approx(evaluate(full_project).irr_after_tax.value, rel=1e-9)


def test_break_even_escalating_price_equals_real_after_tax_lcoe(full_project):
    p = dataclasses.replace(full_project, export_fraction=0.0, carbon_price_per_tonne=0.0,
                            electricity_price_escalation=full_project.inflation_rate)
    be = break_even(p, "electricity_price_per_mwh")
    assert be.value == pytest.approx(evaluate(p).lcoe_after_tax_real, rel=1e-9)


def test_break_even_other_metric_and_target(full_project):
    be = break_even(full_project, "electricity_price_per_mwh", metric="npv_equity", target=5.0e5)
    at = evaluate(full_project.with_parameter("electricity_price_per_mwh", be.value))
    assert at.npv_equity == pytest.approx(5.0e5, rel=1e-8)


def test_break_even_with_explicit_bounds(annuity_project):
    auto = break_even(annuity_project, "electricity_price_per_mwh")
    bounded = break_even(annuity_project, "electricity_price_per_mwh", bounds=(1.0, 500.0))
    assert bounded.value == pytest.approx(auto.value, rel=1e-9)


def test_break_even_not_found_returns_reason(annuity_project):
    # variable O&M cannot make the NPV zero inside this narrow interval
    be = break_even(annuity_project, "variable_om_per_mwh", bounds=(0.0, 1.0))
    assert be.value is None
    assert "does not change sign" in be.reason
    assert not bool(be)


def test_break_even_rejects_unsuitable_parameters(annuity_project):
    with pytest.raises(ValueError, match="whole-year"):
        break_even(annuity_project, "project_life_years")
    with pytest.raises(ValueError, match="not numeric"):
        break_even(annuity_project, "depreciation")
    with pytest.raises(ValueError, match="zero"):
        break_even(annuity_project, "salvage_fraction")


# --------------------------------------------------------------- tornado

def test_tornado_rows_match_direct_evaluation(full_project):
    table = tornado(full_project, variation=0.10)
    base = evaluate(full_project)
    assert table.base_npv == base.npv_after_tax
    assert table.base_lcoe == base.lcoe_nominal
    for row in table.rows:
        lo = evaluate(full_project.with_parameter(row.parameter, row.low_value))
        hi = evaluate(full_project.with_parameter(row.parameter, row.high_value))
        assert row.npv_low == pytest.approx(lo.npv_after_tax, rel=1e-12)
        assert row.npv_high == pytest.approx(hi.npv_after_tax, rel=1e-12)
        assert row.lcoe_low == pytest.approx(lo.lcoe_nominal, rel=1e-12)
        assert row.lcoe_high == pytest.approx(hi.lcoe_nominal, rel=1e-12)
        if row.parameter != "project_life_years":
            assert row.low_value == pytest.approx(0.9 * row.base_value, rel=1e-12)
            assert row.high_value == pytest.approx(1.1 * row.base_value, rel=1e-12)


def test_tornado_sorted_and_directions(full_project):
    table = tornado(full_project, variation=0.10)
    swings = [r.npv_swing for r in table.rows]
    assert swings == sorted(swings, reverse=True)
    rows = {r.parameter: r for r in table.rows}
    assert set(rows) | set(table.skipped) == set(DEFAULT_TORNADO_PARAMETERS)
    # directions that must hold for any profitable project
    assert rows["capital_cost"].npv_high < rows["capital_cost"].npv_low
    assert rows["capital_cost"].lcoe_high > rows["capital_cost"].lcoe_low
    assert rows["electricity_price_per_mwh"].npv_high > rows["electricity_price_per_mwh"].npv_low
    assert rows["electricity_price_per_mwh"].lcoe_swing == pytest.approx(0.0, abs=1e-12)
    assert rows["full_load_hours"].lcoe_high < rows["full_load_hours"].lcoe_low
    assert rows["discount_rate"].npv_high < rows["discount_rate"].npv_low
    assert rows["project_life_years"].low_value == 16 and rows["project_life_years"].high_value == 20


def test_tornado_linear_input_is_symmetric(annuity_project):
    """NPV is linear in price without tax, so the +/- deviations are equal:
    dNPV = +/- x * p * E * PWF(i, n)."""
    table = tornado(annuity_project, parameters=["electricity_price_per_mwh"], variation=0.2)
    row = table.rows[0]
    p = annuity_project
    i, n = p.discount_rate, p.project_life_years
    delta = 0.2 * 85.0 * p.first_year_energy_mwh * (1 - (1 + i) ** -n) / i
    assert row.npv_high - table.base_npv == pytest.approx(delta, rel=1e-9)
    assert table.base_npv - row.npv_low == pytest.approx(delta, rel=1e-9)


def test_tornado_skips_zero_inputs_and_clips(annuity_project):
    table = tornado(annuity_project, parameters=["degradation_rate", "capacity_factor"],
                    variation=0.5)
    assert table.skipped == ("degradation_rate",)
    (row,) = table.rows
    assert row.low_value == pytest.approx(0.41)
    assert row.high_value == 1.0                      # 1.23 clipped to the physical limit
    text = table.format()
    assert "capacity_factor" in text and "skipped" in text


def test_tornado_rejects_non_numeric(annuity_project):
    with pytest.raises(ValueError):
        tornado(annuity_project, parameters=["depreciation"])
    with pytest.raises(ValueError):
        tornado(annuity_project, variation=0.0)
