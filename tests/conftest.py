"""Shared fixtures. All numbers are arbitrary test values, not market data."""

from __future__ import annotations

import pytest

from whpecon import ProjectInputs


@pytest.fixture
def annuity_project() -> ProjectInputs:
    """Constant-annuity project: no tax, escalation, degradation, debt or salvage."""
    return ProjectInputs(
        net_capacity_kw=750.0,
        installed_cost_per_kw=2800.0,
        fixed_om_per_kw_year=45.0,
        variable_om_per_mwh=4.0,
        capacity_factor=0.82,
        project_life_years=15,
        electricity_price_per_mwh=85.0,
        discount_rate=0.07,
    )


@pytest.fixture
def full_project() -> ProjectInputs:
    """Project exercising every feature of the model."""
    return ProjectInputs(
        name="test project",
        net_capacity_kw=1200.0,
        installed_cost_per_kw=3100.0,
        fixed_om_per_kw_year=55.0,
        variable_om_per_mwh=6.0,
        operating_hours=7200.0,
        degradation_rate=0.006,
        construction_years=2,
        capex_schedule=(0.4, 0.6),
        project_life_years=18,
        electricity_price_per_mwh=95.0,
        electricity_price_escalation=0.025,
        om_escalation=0.02,
        export_fraction=0.2,
        export_price_per_mwh=50.0,
        export_price_escalation=0.01,
        discount_rate=0.085,
        equity_discount_rate=0.11,
        inflation_rate=0.02,
        income_tax_rate=0.27,
        depreciation="macrs5",
        incentive_fraction=0.15,
        incentive_basis_reduction=0.5,
        debt_fraction=0.6,
        debt_interest_rate=0.055,
        debt_term_years=12,
        salvage_fraction=0.08,
        carbon_price_per_tonne=30.0,
        carbon_price_escalation=0.03,
        emission_factor_t_per_mwh=0.45,
    )
