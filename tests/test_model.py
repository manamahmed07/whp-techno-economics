"""Cash-flow model checked against closed-form results."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from whpecon import (
    MACRS_5_HALF_YEAR,
    ProjectInputs,
    build_cash_flows,
    capital_recovery_factor,
    evaluate,
    finance,
    npv,
)

REL = 1e-9


def replace(p: ProjectInputs, **kw) -> ProjectInputs:
    return dataclasses.replace(p, **kw)


# ------------------------------------------- constant-annuity closed form

def test_annuity_npv_closed_form(annuity_project):
    p = annuity_project
    i, n = p.discount_rate, p.project_life_years
    cap = 750.0 * 2800.0
    energy = 750.0 * 0.82 * 8760.0 / 1000.0          # MWh/yr
    annual = energy * (85.0 - 4.0) - 45.0 * 750.0    # net annual saving
    expected = -cap + annual * (1 - (1 + i) ** -n) / i
    res = evaluate(p)
    assert res.npv_pretax == pytest.approx(expected, rel=REL)
    assert res.npv_after_tax == pytest.approx(expected, rel=REL)
    assert res.npv_equity == pytest.approx(expected, rel=REL)


def test_annuity_lcoe_closed_form(annuity_project):
    p = annuity_project
    cap = 750.0 * 2800.0
    energy = 750.0 * 0.82 * 8760.0 / 1000.0
    crf = capital_recovery_factor(p.discount_rate, p.project_life_years)
    expected = (cap * crf + 45.0 * 750.0) / energy + 4.0
    res = evaluate(p)
    assert res.capital_recovery_factor == pytest.approx(crf, rel=1e-15)
    assert res.lcoe_nominal == pytest.approx(expected, rel=REL)
    # no inflation and no tax: all four LCOE variants coincide
    assert res.lcoe_real == pytest.approx(expected, rel=REL)
    assert res.lcoe_after_tax_nominal == pytest.approx(expected, rel=REL)
    assert res.lcoe_after_tax_real == pytest.approx(expected, rel=REL)


def test_annuity_irr_payback_and_bcr(annuity_project):
    p = annuity_project
    cap = p.capital_cost
    energy = p.first_year_energy_mwh
    annual = energy * (85.0 - 4.0) - 45.0 * 750.0
    res = evaluate(p)
    r = res.irr_after_tax.value
    # annuity equation: CRF(IRR, n) = A / C
    assert capital_recovery_factor(r, p.project_life_years) == pytest.approx(annual / cap, rel=REL)
    assert abs(npv(r, res.cash_flows.after_tax_cash_flow)) < 1e-9 * cap
    assert res.simple_payback_years == pytest.approx(cap / annual, rel=REL)
    pwf = 1.0 / res.capital_recovery_factor
    bcr = energy * 85.0 * pwf / (cap + (45.0 * 750.0 + 4.0 * energy) * pwf)
    assert res.benefit_cost_ratio == pytest.approx(bcr, rel=REL)
    # selling at the LCOE gives NPV = 0
    at_lcoe = evaluate(replace(p, electricity_price_per_mwh=res.lcoe_nominal))
    assert abs(at_lcoe.npv_pretax) < 1e-9 * cap


def test_capacity_factor_and_operating_hours_are_equivalent(annuity_project):
    a = evaluate(annuity_project)
    b = evaluate(replace(annuity_project, capacity_factor=None, operating_hours=0.82 * 8760.0))
    assert b.npv_pretax == pytest.approx(a.npv_pretax, rel=1e-12)
    c = evaluate(replace(annuity_project, installed_cost_per_kw=None,
                         total_installed_cost=750.0 * 2800.0))
    assert c.npv_pretax == pytest.approx(a.npv_pretax, rel=1e-12)


# ----------------------------------------------- escalation / degradation

def test_escalation_and_degradation_geometric_series(annuity_project):
    """Revenue in year t is E (1-d)^(t-1) p (1+e)^t: a geometric series."""
    e, d, eo = 0.03, 0.01, 0.015
    p = replace(annuity_project, electricity_price_escalation=e, degradation_rate=d,
                om_escalation=eo)
    i, n = p.discount_rate, p.project_life_years
    energy = p.first_year_energy_mwh

    def geometric(first: float, ratio: float) -> float:
        return first * (1 - ratio**n) / (1 - ratio)

    q_rev = (1 + e) * (1 - d) / (1 + i)
    q_vom = (1 + eo) * (1 - d) / (1 + i)
    q_fom = (1 + eo) / (1 + i)
    pv_rev = geometric(energy * 85.0 * (1 + e) / (1 + i), q_rev)
    pv_vom = geometric(energy * 4.0 * (1 + eo) / (1 + i), q_vom)
    pv_fom = geometric(45.0 * 750.0 * (1 + eo) / (1 + i), q_fom)
    pv_energy = geometric(energy / (1 + i), (1 - d) / (1 + i))
    res = evaluate(p)
    assert res.npv_pretax == pytest.approx(-p.capital_cost + pv_rev - pv_vom - pv_fom, rel=REL)
    assert res.lcoe_nominal == pytest.approx(
        (p.capital_cost + pv_vom + pv_fom) / pv_energy, rel=REL
    )
    assert res.cash_flows.energy_mwh.sum() == pytest.approx(
        energy * (1 - (1 - d) ** n) / d, rel=REL
    )


def test_real_and_nominal_analyses_agree(annuity_project):
    """A nominal analysis in which everything escalates at inflation must
    match a constant-money analysis at the real discount rate."""
    g, i_nom = 0.025, 0.09
    i_real = (1 + i_nom) / (1 + g) - 1
    nominal = evaluate(replace(annuity_project, discount_rate=i_nom, inflation_rate=g,
                               electricity_price_escalation=g, om_escalation=g))
    real = evaluate(replace(annuity_project, discount_rate=i_real))
    assert nominal.real_discount_rate == pytest.approx(i_real, rel=1e-15)
    assert nominal.npv_pretax == pytest.approx(real.npv_pretax, rel=REL)
    assert nominal.lcoe_real == pytest.approx(real.lcoe_nominal, rel=REL)
    assert nominal.lcoe_real == pytest.approx(real.lcoe_real, rel=REL)
    assert nominal.irr_after_tax_real == pytest.approx(real.irr_after_tax.value, rel=1e-9)
    assert nominal.capital_recovery_factor_real == pytest.approx(
        real.capital_recovery_factor, rel=1e-12)
    # a nominally flat price must be higher than the base-year real price
    assert nominal.lcoe_nominal > nominal.lcoe_real


# ----------------------------------------------------- depreciation / tax

def test_macrs_fractions_sum_to_one():
    assert MACRS_5_HALF_YEAR == (0.20, 0.32, 0.192, 0.1152, 0.1152, 0.0576)
    assert sum(MACRS_5_HALF_YEAR) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "dep, years",
    [("macrs5", None), ("straight_line", None), ("straight_line", 7), ((0.5, 0.3, 0.2), None)],
)
def test_total_depreciation_equals_basis(annuity_project, dep, years):
    p = replace(annuity_project, income_tax_rate=0.3, depreciation=dep, depreciation_years=years,
                incentive_fraction=0.2, incentive_basis_reduction=0.5)
    basis = p.capital_cost * (1 - 0.5 * 0.2)
    assert p.depreciable_basis == pytest.approx(basis, rel=1e-15)
    cf = build_cash_flows(p)
    assert cf.depreciation.sum() == pytest.approx(basis, rel=1e-12)
    assert cf.depreciation[0] == 0.0                      # nothing before operation
    assert cf.disposal_gain[-1] == pytest.approx(0.0, abs=1e-6)


def test_macrs_depreciation_by_year(annuity_project):
    p = replace(annuity_project, income_tax_rate=0.3, depreciation="macrs5")
    cf = build_cash_flows(p)
    np.testing.assert_allclose(cf.depreciation[1:7], p.capital_cost * np.array(MACRS_5_HALF_YEAR),
                               rtol=1e-14)
    assert np.all(cf.depreciation[7:] == 0.0)


def test_schedule_longer_than_life_is_written_off_at_disposal(annuity_project):
    p = replace(annuity_project, project_life_years=4, income_tax_rate=0.3, depreciation="macrs5")
    cf = build_cash_flows(p)
    taken = p.capital_cost * sum(MACRS_5_HALF_YEAR[:4])
    assert cf.depreciation.sum() == pytest.approx(taken, rel=1e-12)
    assert cf.disposal_gain[-1] == pytest.approx(-(p.capital_cost - taken), rel=1e-12)
    # total deductions still equal the basis
    assert cf.depreciation.sum() - cf.disposal_gain.sum() == pytest.approx(p.capital_cost, rel=1e-12)


def test_zero_tax_after_tax_equals_pretax(full_project):
    p = replace(full_project, income_tax_rate=0.0)
    res = evaluate(p)
    cf = res.cash_flows
    np.testing.assert_allclose(cf.after_tax_cash_flow, cf.pretax_cash_flow, rtol=0, atol=0)
    np.testing.assert_allclose(cf.equity_after_tax_cash_flow, cf.equity_pretax_cash_flow,
                               rtol=0, atol=0)
    assert res.npv_after_tax == pytest.approx(res.npv_pretax, rel=1e-14)
    assert res.irr_after_tax.value == pytest.approx(res.irr_pretax.value, rel=1e-12)
    assert res.lcoe_after_tax_nominal == pytest.approx(res.lcoe_nominal, rel=1e-12)
    # and the depreciation method is then irrelevant
    sl = evaluate(replace(p, depreciation="straight_line"))
    assert sl.npv_after_tax == pytest.approx(res.npv_after_tax, rel=1e-14)


def test_after_tax_npv_closed_form_straight_line(annuity_project):
    """NPV_at = -C + (1-T) A PWF(i,n) + T (C/m) PWF(i,m) for straight-line
    depreciation over m years and a level pre-tax saving A."""
    tax, m = 0.28, 10
    p = replace(annuity_project, income_tax_rate=tax, depreciation_years=m)
    i, n = p.discount_rate, p.project_life_years
    cap, energy = p.capital_cost, p.first_year_energy_mwh
    annual = energy * (85.0 - 4.0) - 45.0 * 750.0
    pwf_n = (1 - (1 + i) ** -n) / i
    pwf_m = (1 - (1 + i) ** -m) / i
    expected = -cap + (1 - tax) * annual * pwf_n + tax * cap / m * pwf_m
    res = evaluate(p)
    assert res.npv_after_tax == pytest.approx(expected, rel=REL)
    # after-tax LCOE (Short, Packey & Holt form):
    # [C - T PV(dep) + (1-T) PV(O&M)] / ((1-T) PV(E))
    om = 45.0 * 750.0 + 4.0 * energy
    lcoe = (cap - tax * cap / m * pwf_m + (1 - tax) * om * pwf_n) / ((1 - tax) * energy * pwf_n)
    assert res.lcoe_after_tax_nominal == pytest.approx(lcoe, rel=REL)


def test_after_tax_lcoe_is_the_zero_npv_price(full_project):
    """With a flat price and no carbon or export revenue, the after-tax
    nominal LCOE is the price at which after-tax NPV = 0."""
    p = replace(full_project, export_fraction=0.0, carbon_price_per_tonne=0.0,
                electricity_price_escalation=0.0)
    lcoe = evaluate(p).lcoe_after_tax_nominal
    at = evaluate(replace(p, electricity_price_per_mwh=lcoe))
    assert abs(at.npv_after_tax) < 1e-9 * p.capital_cost
    # price escalating with inflation <-> real LCOE
    p_real = replace(p, electricity_price_escalation=p.inflation_rate)
    lcoe_real = evaluate(p_real).lcoe_after_tax_real
    at = evaluate(replace(p_real, electricity_price_per_mwh=lcoe_real))
    assert abs(at.npv_after_tax) < 1e-9 * p.capital_cost
    # pre-tax equivalents
    pre = evaluate(replace(p, electricity_price_per_mwh=evaluate(p).lcoe_nominal))
    assert abs(pre.npv_pretax) < 1e-9 * p.capital_cost


def test_tax_is_rate_times_taxable_income(full_project):
    cf = build_cash_flows(full_project)
    t = full_project.income_tax_rate
    np.testing.assert_allclose(cf.income_tax, t * cf.taxable_income, rtol=1e-14)
    np.testing.assert_allclose(
        cf.taxable_income,
        cf.revenue_total - cf.om_total - cf.depreciation + cf.disposal_gain, rtol=1e-14)
    np.testing.assert_allclose(cf.after_tax_cash_flow, cf.pretax_cash_flow - cf.income_tax,
                               rtol=1e-14)
    np.testing.assert_allclose(cf.cumulative_after_tax_cash_flow,
                               np.cumsum(cf.after_tax_cash_flow), rtol=1e-14)


def test_loss_carryforward(annuity_project):
    # heavy first-year depreciation forces a loss in operating year 1
    p = replace(annuity_project, income_tax_rate=0.3, depreciation=(1.0,))
    offset = build_cash_flows(p)
    carry = build_cash_flows(replace(p, tax_loss_treatment="carryforward"))
    assert offset.taxable_income[1] < 0 and offset.income_tax[1] < 0
    assert np.all(carry.income_tax >= 0.0)
    # all losses are eventually used, so total tax is identical ...
    assert carry.income_tax.sum() == pytest.approx(offset.income_tax.sum(), rel=1e-12)
    # ... but it is paid later, so the carry-forward NPV is lower
    assert evaluate(replace(p, tax_loss_treatment="carryforward")).npv_after_tax < evaluate(
        p).npv_after_tax
    # hand calculation of the first taxed year
    ti = offset.taxable_income
    pool = -ti[1]
    k = 2
    while pool >= ti[k]:
        assert carry.income_tax[k] == 0.0
        pool -= ti[k]
        k += 1
    assert carry.income_tax[k] == pytest.approx(0.3 * (ti[k] - pool), rel=1e-12)


# ---------------------------------------------------- incentive / salvage

def test_incentive_and_salvage_closed_form(annuity_project):
    s, f, tax = 0.10, 0.25, 0.3
    base = replace(annuity_project, income_tax_rate=tax)
    i, n, cap = base.discount_rate, base.project_life_years, base.capital_cost
    ref = evaluate(base)
    # incentive in the first operating year, no basis reduction
    inc = evaluate(replace(base, incentive_fraction=f))
    assert inc.npv_after_tax - ref.npv_after_tax == pytest.approx(f * cap / (1 + i), rel=REL)
    # incentive paid with the capital outlay at t = 0
    inc0 = evaluate(replace(base, incentive_fraction=f, incentive_timing="with_capex"))
    assert inc0.npv_after_tax - ref.npv_after_tax == pytest.approx(f * cap, rel=REL)
    # basis reduction b removes tax shield T * b * f * C/n per year
    b = 0.5
    red = evaluate(replace(base, incentive_fraction=f, incentive_basis_reduction=b))
    lost = tax * b * f * cap / n * (1 - (1 + i) ** -n) / i
    assert inc.npv_after_tax - red.npv_after_tax == pytest.approx(lost, rel=REL)
    # salvage of a fully depreciated asset is taxed in full
    sal = evaluate(replace(base, salvage_fraction=s))
    assert sal.npv_pretax - ref.npv_pretax == pytest.approx(s * cap / (1 + i) ** n, rel=REL)
    assert sal.npv_after_tax - ref.npv_after_tax == pytest.approx(
        (1 - tax) * s * cap / (1 + i) ** n, rel=REL)


def test_negative_salvage_is_decommissioning_cost(annuity_project):
    p = replace(annuity_project, salvage_fraction=-0.1)
    cf = build_cash_flows(p)
    assert cf.salvage[-1] == pytest.approx(-0.1 * p.capital_cost)
    ref = evaluate(annuity_project)
    res = evaluate(p)
    assert res.npv_pretax < ref.npv_pretax
    assert res.lcoe_nominal > ref.lcoe_nominal


# ------------------------------------------------------ revenue streams

def test_export_and_carbon_revenue(full_project):
    p = full_project
    cf = build_cash_flows(p)
    t = cf.year.astype(float)
    e = cf.energy_mwh
    np.testing.assert_allclose(cf.revenue_avoided_purchase, 0.8 * e * 95.0 * 1.025**t, rtol=1e-13)
    np.testing.assert_allclose(cf.revenue_export, 0.2 * e * 50.0 * 1.01**t, rtol=1e-13)
    np.testing.assert_allclose(cf.revenue_carbon, e * 0.45 * 30.0 * 1.03**t, rtol=1e-13)
    np.testing.assert_allclose(cf.om_variable, e * 6.0 * 1.02**t, rtol=1e-13)
    op = cf.operating_year > 0
    np.testing.assert_allclose(cf.om_fixed[op], 55.0 * 1200.0 * 1.02 ** t[op], rtol=1e-13)
    assert np.all(cf.om_fixed[~op] == 0.0)
    # energy: P h / 1000 (1-d)^(k-1)
    k = cf.operating_year[op]
    np.testing.assert_allclose(e[op], 1200.0 * 7200.0 / 1000.0 * (1 - 0.006) ** (k - 1), rtol=1e-13)
    assert np.all(e[~op] == 0.0)


def test_export_requires_price(annuity_project):
    with pytest.raises(ValueError, match="export_price_per_mwh"):
        replace(annuity_project, export_fraction=0.3)


# ------------------------------------------------------- construction

def test_construction_period_timeline(full_project):
    p = full_project
    cf = build_cash_flows(p)
    cap = p.capital_cost
    assert len(cf.year) == 2 + 18
    np.testing.assert_allclose(cf.capex[:2], [0.4 * cap, 0.6 * cap], rtol=1e-14)
    assert np.all(cf.capex[2:] == 0.0)
    assert list(cf.operating_year[:4]) == [0, 0, 1, 2]
    assert cf.incentive[2] == pytest.approx(0.15 * cap)
    assert cf.incentive.sum() == pytest.approx(0.15 * cap)
    assert cf.salvage[-1] == pytest.approx(0.08 * cap)


def test_construction_delay_closed_form(annuity_project):
    """Two-year build with equal instalments: capital at t = 0, 1 and the
    annuity shifted by one year."""
    p = replace(annuity_project, construction_years=2)
    i, n, cap = p.discount_rate, p.project_life_years, p.capital_cost
    annual = p.first_year_energy_mwh * (85.0 - 4.0) - 45.0 * 750.0
    pwf = (1 - (1 + i) ** -n) / i
    expected = -cap / 2 - cap / 2 / (1 + i) + annual * pwf / (1 + i)
    res = evaluate(p)
    assert res.npv_pretax == pytest.approx(expected, rel=REL)
    # payback from start of operation = payback from t = 0 minus (c - 1)
    assert res.simple_payback_years == pytest.approx(1 + cap / annual, rel=REL)
    assert res.simple_payback_from_start_of_operation == pytest.approx(cap / annual, rel=REL)
    lcoe = (cap / 2 + cap / 2 / (1 + i)) / (p.first_year_energy_mwh * pwf / (1 + i)) \
        + 45.0 * 750.0 / p.first_year_energy_mwh + 4.0
    assert res.lcoe_nominal == pytest.approx(lcoe, rel=REL)


# --------------------------------------------------------------- debt

def test_debt_level_payment_is_principal_times_crf(full_project):
    p = full_project
    cf = build_cash_flows(p)
    c, term = p.construction_years, p.debt_term_years
    principal = p.debt_fraction * p.capital_cost
    payment = principal * capital_recovery_factor(p.debt_interest_rate, term)
    assert cf.debt_draw.sum() == pytest.approx(principal, rel=1e-14)
    np.testing.assert_allclose(cf.debt_service[c:c + term], payment, rtol=1e-12)
    assert np.all(cf.debt_service[c + term:] == 0.0)
    assert cf.debt_principal.sum() == pytest.approx(principal, rel=1e-12)
    # balance reaches zero at the end of the term and stays there
    assert cf.debt_balance[c - 1] == pytest.approx(principal, rel=1e-14)
    assert abs(cf.debt_balance[c + term - 1]) < 1e-9 * principal
    assert np.all(np.abs(cf.debt_balance[c + term:]) < 1e-9 * principal)
    assert np.all(np.diff(cf.debt_balance[c - 1:c + term]) < 0)
    # interest each year is rate times the opening balance
    np.testing.assert_allclose(cf.debt_interest[1:],
                               p.debt_interest_rate * cf.debt_balance[:-1], rtol=1e-12, atol=1e-6)
    # interest-only payment during construction on the first drawdown
    assert cf.debt_interest[1] == pytest.approx(
        p.debt_interest_rate * p.debt_fraction * 0.4 * p.capital_cost, rel=1e-14)
    assert cf.debt_principal[1] == 0.0


def test_debt_amortisation_closed_form_balance(annuity_project):
    r, term = 0.065, 9
    p = replace(annuity_project, debt_fraction=0.7, debt_interest_rate=r, debt_term_years=term)
    cf = build_cash_flows(p)
    d0 = 0.7 * p.capital_cost
    pay = d0 * capital_recovery_factor(r, term)
    for k in range(1, term + 1):
        # B_k = D (1+r)^k - PMT ((1+r)^k - 1) / r
        expected = d0 * (1 + r) ** k - pay * ((1 + r) ** k - 1) / r
        assert cf.debt_balance[k] == pytest.approx(expected, rel=1e-9, abs=1e-9 * d0)


def test_zero_interest_debt(annuity_project):
    p = replace(annuity_project, debt_fraction=0.5, debt_interest_rate=0.0, debt_term_years=5)
    cf = build_cash_flows(p)
    np.testing.assert_allclose(cf.debt_principal[1:6], 0.5 * p.capital_cost / 5, rtol=1e-14)
    assert np.all(cf.debt_interest == 0.0)


def test_equity_plus_debt_reconciles_to_project(full_project):
    cf = build_cash_flows(full_project)
    scale = full_project.capital_cost
    # pre-tax: equity + lenders = project
    np.testing.assert_allclose(cf.equity_pretax_cash_flow + cf.lender_cash_flow,
                               cf.pretax_cash_flow, rtol=0, atol=1e-12 * scale)
    # after-tax: equity + lenders - interest tax shield = project (unlevered)
    np.testing.assert_allclose(
        cf.equity_after_tax_cash_flow + cf.lender_cash_flow - cf.interest_tax_shield,
        cf.after_tax_cash_flow, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(cf.interest_tax_shield,
                               full_project.income_tax_rate * cf.debt_interest,
                               rtol=0, atol=1e-12 * scale)
    # lenders earn exactly the loan rate
    assert finance.irr(cf.lender_cash_flow).value == pytest.approx(
        full_project.debt_interest_rate, abs=1e-10)


def test_equity_npv_equals_project_npv_when_debt_costs_the_discount_rate(annuity_project):
    """No tax and loan rate = discount rate: the loan has zero NPV, so
    leverage does not change NPV (but it raises the equity IRR)."""
    p = replace(annuity_project, debt_fraction=0.6,
                debt_interest_rate=annuity_project.discount_rate, debt_term_years=10)
    res = evaluate(p)
    assert res.npv_equity == pytest.approx(res.npv_after_tax, rel=REL)
    assert res.irr_equity.value > res.irr_after_tax.value
    # fully debt-financed: equity has no outflow, so no IRR
    full = evaluate(replace(p, debt_fraction=1.0))
    assert full.irr_equity.value is None
    assert "no sign change" in full.irr_equity.reason


def test_no_debt_equity_equals_project(annuity_project):
    cf = build_cash_flows(replace(annuity_project, income_tax_rate=0.25))
    np.testing.assert_array_equal(cf.equity_after_tax_cash_flow, cf.after_tax_cash_flow)
    assert np.all(cf.debt_balance == 0.0)


# ------------------------------------------------------ inputs / I-O

def test_unprofitable_project_has_no_payback(annuity_project):
    res = evaluate(replace(annuity_project, electricity_price_per_mwh=10.0))
    assert res.npv_after_tax < 0
    assert res.simple_payback_years is None
    assert res.discounted_payback_years is None
    assert res.irr_after_tax.value is None
    assert res.benefit_cost_ratio < 1.0


@pytest.mark.parametrize(
    "bad",
    [
        {"net_capacity_kw": 0.0},
        {"capacity_factor": 1.2},
        {"capacity_factor": None},
        {"operating_hours": 5000.0},                      # both given
        {"total_installed_cost": 1.0e6},                  # both given
        {"income_tax_rate": 1.0},
        {"depreciation": "macrs7"},
        {"depreciation": (0.5, 0.4)},
        {"construction_years": 0},
        {"project_life_years": 12.5},
        {"capex_schedule": (0.5, 0.5)},                   # length != construction_years
        {"debt_fraction": 0.5},                           # no term
        {"debt_fraction": 0.5, "debt_term_years": 30},    # term > life
        {"tax_loss_treatment": "refund"},
        {"incentive_fraction": 1.5},
        {"discount_rate": -1.0},
    ],
)
def test_invalid_inputs_rejected(annuity_project, bad):
    with pytest.raises(ValueError):
        replace(annuity_project, **bad)


def test_json_round_trip(tmp_path, full_project):
    path = tmp_path / "project.json"
    full_project.to_json(path)
    loaded = ProjectInputs.from_json(path)
    assert loaded == full_project
    assert evaluate(loaded).npv_after_tax == evaluate(full_project).npv_after_tax
    # nested layout, comment keys and integer-valued floats
    data = full_project.to_dict()
    data["_comment"] = "ignored"
    data["project_life_years"] = 18.0
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps({"project": data}), encoding="utf-8")
    assert ProjectInputs.from_json(nested) == full_project
    with pytest.raises(ValueError, match="unknown project input"):
        ProjectInputs.from_dict({**full_project.to_dict(), "capex": 1.0})
    with pytest.raises(ValueError):
        ProjectInputs.from_dict({"net_capacity_kw": 100.0})


def test_with_parameter_and_get_parameter(annuity_project):
    p = annuity_project
    assert p.get_parameter("capital_cost") == 750.0 * 2800.0
    assert p.get_parameter("full_load_hours") == pytest.approx(0.82 * 8760.0)
    q = p.with_parameter("capital_cost", 1.5e6)
    assert q.capital_cost == 1.5e6 and q.installed_cost_per_kw is None
    assert q.with_parameter("installed_cost_per_kw", 2000.0).capital_cost == 1.5e6
    assert p.with_parameter("full_load_hours", 6000.0).first_year_energy_mwh == pytest.approx(4500.0)
    assert p.with_parameter("project_life_years", 16.6).project_life_years == 17
    with pytest.raises(KeyError):
        p.with_parameter("no_such_input", 1.0)


def test_cash_flow_table_output(tmp_path, full_project):
    cf = build_cash_flows(full_project)
    text = cf.format()
    assert len(text.splitlines()) == 2 + len(cf.year)
    path = tmp_path / "cf.csv"
    cf.to_csv(path)
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    assert rows[0].split(",")[:3] == ["year", "operating_year", "energy_mwh"]
    assert len(rows) == 1 + len(cf.year)
    last = dict(zip(rows[0].split(","), rows[-1].split(",")))
    assert float(last["after_tax_cash_flow"]) == pytest.approx(cf.after_tax_cash_flow[-1], rel=1e-10)
