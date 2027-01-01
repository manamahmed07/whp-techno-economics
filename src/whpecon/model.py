"""Annual cash-flow model and appraisal metrics.

Timeline
--------
``t = 0 .. c-1``    construction; capital instalments paid at each ``t``.
``t = c .. c+n-1``  operating years ``k = 1 .. n``; all operating cash flows
                    are taken at year end.

Equations (year ``t``, operating year ``k = t - c + 1``)
--------------------------------------------------------
Energy [MWh]::

    E_t = P_net [kW] * h [h/yr] / 1000 * (1 - d)^(k - 1)

Revenue::

    R_t = (1 - x) E_t p_el (1 + e_el)^t          avoided purchases
        + x E_t p_ex (1 + e_ex)^t                export
        + E_t EF p_CO2 (1 + e_CO2)^t             avoided emissions

O&M::

    OM_t = (f_om P_net + v_om E_t) (1 + e_om)^t

Pre-tax project cash flow::

    CF_pre_t = -Capex_t + Incentive_t + R_t - OM_t + Salvage_t

Tax (unlevered)::

    TI_t  = R_t - OM_t - Dep_t + (Salvage_t - BookValue_t)   [last term in final year only]
    Tax_t = T * TI_t                      ("offset" loss treatment)
    CF_at_t = CF_pre_t - Tax_t

Debt (principal ``D = f_debt * C``, drawn pro rata with the capital
instalments, interest-only during construction, level payments
``D * CRF(r_d, term)`` from ``t = c``)::

    Equity_pre_t = CF_pre_t + Draw_t - Interest_t - Principal_t
    Equity_at_t  = Equity_pre_t - T * (TI_t - Interest_t)
"""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import finance
from .finance import IRRResult
from .inputs import ProjectInputs

__all__ = [
    "CashFlowTable",
    "ProjectResults",
    "LCOE_FORMULA",
    "build_cash_flows",
    "evaluate",
    "METRICS",
    "get_metric",
]

LCOE_FORMULA = """\
LCOE (pre-tax, project basis), currency per MWh:
  LCOE_nominal = PV_i[Capex - Incentive + O&M - Salvage] / sum_t E_t / (1 + i)^t
  LCOE_real    = PV_i[Capex - Incentive + O&M - Salvage] / sum_t E_t / (1 + i_r)^t
LCOE (after-tax), currency per MWh:
  LCOE_at = -NPV_i[after-tax cash flow with zero revenue] / ((1 - T) * sum_t E_t / (1 + d)^t)
            with d = i for the nominal and d = i_r for the real value
where PV_i is present value at the nominal discount rate i, i_r = (1 + i)/(1 + g) - 1
is the real discount rate, g is inflation, T the income tax rate and E_t the energy
in year t. LCOE_nominal is the price, constant in money of the day, and LCOE_real the
price, constant in base-year money (rising with inflation), at which discounted revenue
equals discounted cost. Carbon revenue is not netted off. The after-tax value assumes
tax losses are used in the year they arise."""


@dataclass(frozen=True)
class CashFlowTable:
    """Annual cash flows. Every array has length ``c + n`` (``t = 0 .. c+n-1``).

    All monetary columns are in nominal currency of the year. Costs
    (``capex``, ``om_fixed``, ``om_variable``, ``income_tax``,
    ``debt_interest``, ``debt_principal``) are stored as positive numbers and
    subtracted in the cash-flow columns.
    """

    year: np.ndarray
    operating_year: np.ndarray
    energy_mwh: np.ndarray
    capex: np.ndarray
    incentive: np.ndarray
    revenue_avoided_purchase: np.ndarray
    revenue_export: np.ndarray
    revenue_carbon: np.ndarray
    om_fixed: np.ndarray
    om_variable: np.ndarray
    salvage: np.ndarray
    pretax_cash_flow: np.ndarray
    depreciation: np.ndarray
    disposal_gain: np.ndarray
    taxable_income: np.ndarray
    income_tax: np.ndarray
    after_tax_cash_flow: np.ndarray
    debt_draw: np.ndarray
    debt_interest: np.ndarray
    debt_principal: np.ndarray
    debt_balance: np.ndarray
    equity_pretax_cash_flow: np.ndarray
    equity_taxable_income: np.ndarray
    equity_income_tax: np.ndarray
    equity_after_tax_cash_flow: np.ndarray
    interest_tax_shield: np.ndarray
    cumulative_after_tax_cash_flow: np.ndarray

    @property
    def revenue_total(self) -> np.ndarray:
        """Avoided purchases + export + carbon revenue."""
        return self.revenue_avoided_purchase + self.revenue_export + self.revenue_carbon

    @property
    def om_total(self) -> np.ndarray:
        """Fixed + variable O&M."""
        return self.om_fixed + self.om_variable

    @property
    def debt_service(self) -> np.ndarray:
        """Interest + principal paid to lenders."""
        return self.debt_interest + self.debt_principal

    @property
    def lender_cash_flow(self) -> np.ndarray:
        """Cash flow seen by lenders: ``-draw + interest + principal``."""
        return -self.debt_draw + self.debt_service

    def columns(self) -> dict[str, np.ndarray]:
        """All stored columns as a name -> array dict, in definition order."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def to_csv(self, path: str | Path) -> None:
        """Write the full table to a CSV file."""
        cols = self.columns()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols.keys())
            for row in zip(*cols.values()):
                writer.writerow([f"{float(v):.12g}" for v in row])

    def to_dataframe(self):  # pragma: no cover - thin optional wrapper
        """Return the table as a ``pandas.DataFrame`` (pandas is optional)."""
        import pandas as pd

        return pd.DataFrame(self.columns()).set_index("year")

    def format(self, columns: Sequence[str] | None = None, scale: float = 1.0) -> str:
        """Fixed-width text table.

        Parameters
        ----------
        columns:
            Column names to show (properties such as ``revenue_total`` are
            accepted). Default: a compact project + equity view.
        scale:
            Monetary values are divided by this (e.g. ``1000`` for thousands).
            ``year``, ``operating_year`` and ``energy_mwh`` are not scaled.
        """
        if columns is None:
            columns = (
                "year", "energy_mwh", "revenue_total", "om_total", "pretax_cash_flow",
                "depreciation", "income_tax", "after_tax_cash_flow",
                "debt_service", "equity_after_tax_cash_flow",
            )
        short = {
            "year": "yr",
            "operating_year": "op_yr",
            "energy_mwh": "MWh",
            "revenue_total": "revenue",
            "revenue_avoided_purchase": "rev_avoid",
            "revenue_export": "rev_export",
            "revenue_carbon": "rev_carbon",
            "om_total": "O&M",
            "pretax_cash_flow": "CF_pretax",
            "depreciation": "deprec",
            "income_tax": "tax",
            "after_tax_cash_flow": "CF_aftertax",
            "debt_service": "debt_serv",
            "debt_balance": "debt_bal",
            "equity_pretax_cash_flow": "eq_pretax",
            "equity_after_tax_cash_flow": "eq_aftertax",
            "cumulative_after_tax_cash_flow": "cum_CF_at",
        }
        unscaled = {"year", "operating_year", "energy_mwh"}
        data = [np.asarray(getattr(self, c), dtype=float) for c in columns]
        heads = [short.get(c, c) for c in columns]
        cells: list[list[str]] = []
        for c, arr in zip(columns, data):
            if c in ("year", "operating_year"):
                cells.append([f"{int(v):d}" for v in arr])
            elif c in unscaled:
                cells.append([f"{v:,.1f}" for v in arr])
            else:
                cells.append([f"{v / scale:,.0f}" for v in arr])
        widths = [max(len(h), *(len(s) for s in col)) for h, col in zip(heads, cells)]
        lines = ["  ".join(h.rjust(w) for h, w in zip(heads, widths))]
        lines.append("  ".join("-" * w for w in widths))
        for i in range(len(self.year)):
            lines.append("  ".join(col[i].rjust(w) for col, w in zip(cells, widths)))
        return "\n".join(lines)


@dataclass(frozen=True)
class ProjectResults:
    """Appraisal metrics for one set of inputs.

    NPVs are at ``t = 0`` in currency units. IRRs, MIRR and rates are decimal
    fractions per year. Paybacks are in years. LCOEs are in currency per MWh.
    """

    inputs: ProjectInputs
    cash_flows: CashFlowTable

    npv_pretax: float
    """NPV of pre-tax project cash flows at ``discount_rate``."""
    npv_after_tax: float
    """NPV of after-tax project (unlevered) cash flows at ``discount_rate``."""
    npv_equity: float
    """NPV of after-tax equity cash flows at the equity discount rate."""

    irr_pretax: IRRResult
    irr_after_tax: IRRResult
    irr_equity: IRRResult
    mirr_after_tax: float | None
    """MIRR of after-tax project cash flows; finance and reinvestment rate
    both equal to ``discount_rate``."""

    simple_payback_years: float | None
    """Simple payback of after-tax project cash flows, from ``t = 0``."""
    discounted_payback_years: float | None
    """Discounted payback of after-tax project cash flows, from ``t = 0``."""

    lcoe_nominal: float
    lcoe_real: float
    lcoe_after_tax_nominal: float
    lcoe_after_tax_real: float

    benefit_cost_ratio: float
    """PV(revenue + incentive + positive salvage) / PV(capex + O&M +
    decommissioning), pre-tax, at ``discount_rate``."""
    capital_recovery_factor: float
    """CRF at ``discount_rate`` over ``project_life_years`` [1/yr]."""
    capital_recovery_factor_real: float
    """CRF at the real discount rate over ``project_life_years`` [1/yr]."""
    real_discount_rate: float

    @property
    def irr_after_tax_real(self) -> float | None:
        """Real after-tax project IRR, ``(1 + IRR) / (1 + g) - 1``."""
        if self.irr_after_tax.value is None:
            return None
        return finance.real_rate(self.irr_after_tax.value, self.inputs.inflation_rate)

    @property
    def simple_payback_from_start_of_operation(self) -> float | None:
        """Simple payback measured from the start of the first operating
        year, i.e. ``simple_payback_years - (c - 1)``."""
        if self.simple_payback_years is None:
            return None
        return self.simple_payback_years - (self.inputs.construction_years - 1)

    @property
    def discounted_payback_from_start_of_operation(self) -> float | None:
        """Discounted payback measured from the start of the first operating
        year. Discounting is still to ``t = 0``."""
        if self.discounted_payback_years is None:
            return None
        return self.discounted_payback_years - (self.inputs.construction_years - 1)


def _income_tax(taxable_income: np.ndarray, rate: float, treatment: str) -> np.ndarray:
    """Income tax per year.

    ``offset``: ``tax_t = T * TI_t`` (negative when the project makes a loss
    that shelters other income of the owner).

    ``carryforward``: losses accumulate in a pool and are set against later
    positive taxable income; tax is never negative.
    """
    if treatment == "offset" or rate == 0.0:
        return rate * taxable_income
    tax = np.zeros_like(taxable_income)
    pool = 0.0
    for j, ti in enumerate(taxable_income):
        if ti < 0.0:
            pool += -ti
        else:
            used = min(pool, ti)
            pool -= used
            tax[j] = rate * (ti - used)
    return tax


def build_cash_flows(p: ProjectInputs) -> CashFlowTable:
    """Build the annual cash-flow table for a project (see module docstring)."""
    c = p.construction_years
    n = p.project_life_years
    periods = c + n
    idx = np.arange(periods)
    t = idx.astype(float)
    operating = idx >= c
    op_year = np.where(operating, idx - c + 1, 0)
    cap = p.capital_cost

    # --- energy ---------------------------------------------------------
    energy = np.zeros(periods)
    energy[operating] = p.first_year_energy_mwh * (1.0 - p.degradation_rate) ** (
        op_year[operating] - 1
    )

    # --- capital, incentive, salvage -----------------------------------
    capex = np.zeros(periods)
    capex[:c] = cap * np.asarray(p.capex_fractions)
    incentive = np.zeros(periods)
    if p.incentive_fraction > 0.0:
        if p.incentive_timing == "with_capex":
            incentive[:c] = p.incentive_fraction * capex[:c]
        else:
            incentive[c] = p.incentive_fraction * cap
    salvage = np.zeros(periods)
    salvage[-1] = p.salvage_fraction * cap

    # --- revenue ---------------------------------------------------------
    x = p.export_fraction
    rev_avoid = (1.0 - x) * energy * p.electricity_price_per_mwh * (
        1.0 + p.electricity_price_escalation
    ) ** t
    if x > 0.0:
        e_ex = (
            p.electricity_price_escalation
            if p.export_price_escalation is None
            else p.export_price_escalation
        )
        rev_export = x * energy * float(p.export_price_per_mwh) * (1.0 + e_ex) ** t
    else:
        rev_export = np.zeros(periods)
    rev_carbon = (
        energy
        * p.emission_factor_t_per_mwh
        * p.carbon_price_per_tonne
        * (1.0 + p.carbon_price_escalation) ** t
    )
    revenue = rev_avoid + rev_export + rev_carbon

    # --- O&M -------------------------------------------------------------
    om_index = (1.0 + p.om_escalation) ** t
    om_fixed = np.where(operating, p.fixed_om_per_kw_year * p.net_capacity_kw * om_index, 0.0)
    om_variable = energy * p.variable_om_per_mwh * om_index
    om = om_fixed + om_variable

    pretax = -capex + incentive + revenue - om + salvage

    # --- depreciation and tax (unlevered) -------------------------------
    basis = p.depreciable_basis
    fractions = np.asarray(p.depreciation_fractions, dtype=float)
    m = min(fractions.size, n)
    depreciation = np.zeros(periods)
    depreciation[c:c + m] = basis * fractions[:m]
    # Gain (or loss) on disposal in the final year: salvage less remaining
    # book value. Any basis not yet depreciated when the project ends is
    # therefore written off here, so total deductions always equal the basis.
    disposal_gain = np.zeros(periods)
    disposal_gain[-1] = salvage[-1] - (basis - depreciation.sum())

    taxable = revenue - om - depreciation + disposal_gain
    tax = _income_tax(taxable, p.income_tax_rate, p.tax_loss_treatment)
    after_tax = pretax - tax

    # --- debt ------------------------------------------------------------
    draw = p.debt_fraction * capex
    interest = np.zeros(periods)
    principal = np.zeros(periods)
    balance = np.zeros(periods)
    if p.debt_fraction > 0.0:
        r = p.debt_interest_rate
        term = p.debt_term_years
        bal = 0.0
        payment = 0.0
        for j in range(periods):
            if j < c:
                # interest-only on what was drawn at earlier instalments
                interest[j] = r * bal
                bal += draw[j]
            elif j < c + term:
                if j == c:
                    payment = bal * finance.capital_recovery_factor(r, term)
                interest[j] = r * bal
                principal[j] = payment - interest[j]
                bal -= principal[j]
            balance[j] = bal

    equity_pretax = pretax + draw - interest - principal
    equity_taxable = taxable - interest
    equity_tax = _income_tax(equity_taxable, p.income_tax_rate, p.tax_loss_treatment)
    equity_after_tax = equity_pretax - equity_tax

    return CashFlowTable(
        year=idx,
        operating_year=op_year,
        energy_mwh=energy,
        capex=capex,
        incentive=incentive,
        revenue_avoided_purchase=rev_avoid,
        revenue_export=rev_export,
        revenue_carbon=rev_carbon,
        om_fixed=om_fixed,
        om_variable=om_variable,
        salvage=salvage,
        pretax_cash_flow=pretax,
        depreciation=depreciation,
        disposal_gain=disposal_gain,
        taxable_income=taxable,
        income_tax=tax,
        after_tax_cash_flow=after_tax,
        debt_draw=draw,
        debt_interest=interest,
        debt_principal=principal,
        debt_balance=balance,
        equity_pretax_cash_flow=equity_pretax,
        equity_taxable_income=equity_taxable,
        equity_income_tax=equity_tax,
        equity_after_tax_cash_flow=equity_after_tax,
        interest_tax_shield=tax - equity_tax,
        cumulative_after_tax_cash_flow=np.cumsum(after_tax),
    )


def evaluate(p: ProjectInputs) -> ProjectResults:
    """Run the cash-flow model and compute all appraisal metrics.

    See :data:`LCOE_FORMULA` for the levelised-cost definitions and
    :mod:`whpecon.finance` for NPV, IRR, MIRR and payback.
    """
    cf = build_cash_flows(p)
    i = p.discount_rate
    i_real = p.real_discount_rate
    i_eq = p.effective_equity_discount_rate
    tax_rate = p.income_tax_rate
    df = finance.discount_factors(i, p.n_periods)
    df_real = finance.discount_factors(i_real, p.n_periods)

    npv_pretax = float(np.sum(cf.pretax_cash_flow * df))
    npv_after_tax = float(np.sum(cf.after_tax_cash_flow * df))
    npv_equity = finance.npv(i_eq, cf.equity_after_tax_cash_flow)

    # --- levelised cost ---------------------------------------------------
    pv_energy_nominal = float(np.sum(cf.energy_mwh * df))
    pv_energy_real = float(np.sum(cf.energy_mwh * df_real))
    om = cf.om_total
    pv_cost = float(np.sum((cf.capex - cf.incentive + om - cf.salvage) * df))
    lcoe_nominal = pv_cost / pv_energy_nominal
    lcoe_real = pv_cost / pv_energy_real

    # After-tax: cash flow the project would have with zero revenue, with
    # every deduction used in the year it arises.
    tax_no_revenue = tax_rate * (-om - cf.depreciation + cf.disposal_gain)
    cf_no_revenue = -cf.capex + cf.incentive - om + cf.salvage - tax_no_revenue
    pv_net_cost_after_tax = -float(np.sum(cf_no_revenue * df))
    lcoe_at_nominal = pv_net_cost_after_tax / ((1.0 - tax_rate) * pv_energy_nominal)
    lcoe_at_real = pv_net_cost_after_tax / ((1.0 - tax_rate) * pv_energy_real)

    # --- benefit-cost ratio ----------------------------------------------
    pv_benefit = float(
        np.sum((cf.revenue_total + cf.incentive + np.maximum(cf.salvage, 0.0)) * df)
    )
    pv_outlay = float(np.sum((cf.capex + om + np.maximum(-cf.salvage, 0.0)) * df))
    bcr = pv_benefit / pv_outlay if pv_outlay > 0.0 else float("inf")

    return ProjectResults(
        inputs=p,
        cash_flows=cf,
        npv_pretax=npv_pretax,
        npv_after_tax=npv_after_tax,
        npv_equity=npv_equity,
        irr_pretax=finance.irr(cf.pretax_cash_flow, guess=i),
        irr_after_tax=finance.irr(cf.after_tax_cash_flow, guess=i),
        irr_equity=finance.irr(cf.equity_after_tax_cash_flow, guess=i_eq),
        mirr_after_tax=finance.mirr(cf.after_tax_cash_flow, i, i),
        simple_payback_years=finance.simple_payback(cf.after_tax_cash_flow),
        discounted_payback_years=finance.discounted_payback(i, cf.after_tax_cash_flow),
        lcoe_nominal=lcoe_nominal,
        lcoe_real=lcoe_real,
        lcoe_after_tax_nominal=lcoe_at_nominal,
        lcoe_after_tax_real=lcoe_at_real,
        benefit_cost_ratio=bcr,
        capital_recovery_factor=finance.capital_recovery_factor(i, p.project_life_years),
        capital_recovery_factor_real=finance.capital_recovery_factor(
            i_real, p.project_life_years
        ),
        real_discount_rate=i_real,
    )


# --------------------------------------------------------------------------
# Scalar metrics by name (used by sensitivity, break-even and Monte Carlo)
# --------------------------------------------------------------------------

def _nan_if_none(value: float | None) -> float:
    return float("nan") if value is None else float(value)


METRICS = {
    "npv_pretax": lambda r: r.npv_pretax,
    "npv_after_tax": lambda r: r.npv_after_tax,
    "npv_equity": lambda r: r.npv_equity,
    "irr_pretax": lambda r: _nan_if_none(r.irr_pretax.value),
    "irr_after_tax": lambda r: _nan_if_none(r.irr_after_tax.value),
    "irr_equity": lambda r: _nan_if_none(r.irr_equity.value),
    "mirr_after_tax": lambda r: _nan_if_none(r.mirr_after_tax),
    "simple_payback_years": lambda r: _nan_if_none(r.simple_payback_years),
    "discounted_payback_years": lambda r: _nan_if_none(r.discounted_payback_years),
    "lcoe_nominal": lambda r: r.lcoe_nominal,
    "lcoe_real": lambda r: r.lcoe_real,
    "lcoe_after_tax_nominal": lambda r: r.lcoe_after_tax_nominal,
    "lcoe_after_tax_real": lambda r: r.lcoe_after_tax_real,
    "benefit_cost_ratio": lambda r: r.benefit_cost_ratio,
}
"""Scalar result metrics addressable by name. Undefined values map to NaN."""


def get_metric(results: ProjectResults, name: str) -> float:
    """Return a scalar metric of ``results`` by name (see :data:`METRICS`)."""
    try:
        return float(METRICS[name](results))
    except KeyError:
        raise KeyError(
            f"unknown metric {name!r}; choose from {sorted(METRICS)}"
        ) from None
