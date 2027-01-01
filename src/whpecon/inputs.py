"""Project input definition.

:class:`ProjectInputs` is an immutable dataclass holding every quantity the
cash-flow model needs. It has no cost, price, tax or incentive defaults:
those must be supplied by the user for the specific site, jurisdiction and
date. The only defaults are neutral values (zero escalation, zero tax, zero
incentive, no debt).

Conventions
-----------
* Currency is arbitrary but must be consistent. Energy prices and variable
  O&M are per MWh; capacity-related quantities are per kW.
* Time index ``t = 0, 1, ..., N`` in years, cash flows at year end.
* Construction takes ``c = construction_years`` (>= 1). Capital is spent at
  ``t = 0 .. c-1``; operation covers ``t = c .. c+n-1`` where
  ``n = project_life_years``. With ``c = 1`` the capital is spent at
  ``t = 0`` and the first operating cash flow arrives at ``t = 1``.
* Prices and O&M costs are given in base-year (``t = 0``) money and are
  escalated as ``base * (1 + escalation)^t``. Escalation rates are nominal
  (they include general inflation).
* The capital cost is the total as-spent amount; it is not escalated.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .finance import real_rate

__all__ = [
    "HOURS_PER_YEAR",
    "MACRS_5_HALF_YEAR",
    "NAMED_DEPRECIATION_SCHEDULES",
    "WHOLE_YEAR_FIELDS",
    "ProjectInputs",
]

HOURS_PER_YEAR: float = 8760.0

#: 5-year MACRS, half-year convention, 200 % declining balance switching to
#: straight line (IRS Publication 946, Table A-1). Fractions of the
#: depreciable basis for recovery years 1 to 6.
MACRS_5_HALF_YEAR: tuple[float, ...] = (0.20, 0.32, 0.192, 0.1152, 0.1152, 0.0576)

NAMED_DEPRECIATION_SCHEDULES: dict[str, tuple[float, ...]] = {
    "macrs5": MACRS_5_HALF_YEAR,
}

#: Inputs that must be whole numbers of years.
WHOLE_YEAR_FIELDS = (
    "construction_years",
    "project_life_years",
    "debt_term_years",
    "depreciation_years",
)

_PSEUDO_PARAMETERS = ("capital_cost", "full_load_hours")


@dataclass(frozen=True, kw_only=True)
class ProjectInputs:
    """Inputs for a waste-heat-to-power investment appraisal.

    Technical
    ---------
    net_capacity_kw:
        Net electric capacity at the point of use [kW].
    capacity_factor:
        Annual net energy divided by ``net_capacity_kw * 8760 h`` [-], in
        (0, 1]. Give this *or* ``operating_hours``.
    operating_hours:
        Equivalent full-load hours per year [h/yr], in (0, 8760]. Give this
        *or* ``capacity_factor``.
    degradation_rate:
        Fractional loss of annual output per operating year [-/yr]. Energy
        in operating year ``k`` is ``E_1 (1 - d)^(k-1)``.
    construction_years:
        Whole years of construction ``c`` (>= 1).
    capex_schedule:
        Optional fractions of the capital cost spent at ``t = 0 .. c-1``
        (must sum to 1). Default: equal instalments.
    project_life_years:
        Operating life ``n`` [yr].

    Costs
    -----
    installed_cost_per_kw / total_installed_cost:
        Capital cost, either per kW of net capacity or as a total. Give
        exactly one.
    fixed_om_per_kw_year:
        Fixed O&M [currency/kW-yr], base-year money.
    variable_om_per_mwh:
        Variable O&M [currency/MWh], base-year money.
    om_escalation:
        Nominal O&M escalation [1/yr].
    salvage_fraction:
        Salvage value at the end of the last operating year as a fraction of
        the capital cost, in money of that year. A negative value represents
        a net decommissioning cost.

    Revenue
    -------
    electricity_price_per_mwh:
        Price of the purchased electricity that on-site generation displaces
        [currency/MWh], base-year money.
    electricity_price_escalation:
        Nominal escalation of that price [1/yr].
    export_fraction:
        Fraction of generation exported instead of used on site [-].
    export_price_per_mwh:
        Price received for exported energy [currency/MWh], base-year money.
        Required when ``export_fraction > 0``.
    export_price_escalation:
        Nominal escalation of the export price [1/yr]. Default: same as
        ``electricity_price_escalation``.
    carbon_price_per_tonne, carbon_price_escalation, emission_factor_t_per_mwh:
        Optional value of avoided emissions:
        ``energy [MWh] * emission_factor [tCO2/MWh] * carbon_price
        [currency/tCO2]``. The emission factor of the displaced electricity
        is a user input. Applied to all generation.

    Finance and tax
    ---------------
    discount_rate:
        Nominal discount rate for project (unlevered) cash flows [1/yr].
    equity_discount_rate:
        Nominal discount rate for equity cash flows [1/yr]. Default:
        ``discount_rate``.
    inflation_rate:
        General inflation [1/yr]; used only to convert between nominal and
        real quantities (real discount rate, real LCOE, real IRR).
    income_tax_rate:
        Income tax rate on the project's taxable income, in [0, 1).
    tax_loss_treatment:
        ``"offset"``: a loss in any year reduces tax on the owner's other
        income in the same year (tax may be negative). ``"carryforward"``:
        losses are carried forward without limit or interest and set against
        later project income only.
    depreciation:
        ``"straight_line"``, a named schedule (``"macrs5"``) or a sequence
        of yearly fractions of the depreciable basis summing to 1. The
        schedule starts in the first operating year.
    depreciation_years:
        Straight-line period [yr]. Default: ``project_life_years``.
    incentive_fraction:
        Investment incentive (grant or investment tax credit) as a fraction
        of the capital cost. User input, default 0. Modelled as a cash
        inflow that is not itself taxable.
    incentive_basis_reduction:
        Fraction ``b`` of the incentive that is subtracted from the
        depreciable basis: ``basis = C (1 - b * incentive_fraction)``.
    incentive_timing:
        ``"first_operating_year"`` (received at ``t = c``) or
        ``"with_capex"`` (received pro rata with each capital instalment).
    debt_fraction:
        Fraction of each capital instalment financed by debt [-].
    debt_interest_rate:
        Annual interest rate on debt [1/yr].
    debt_term_years:
        Repayment term [yr], starting in the first operating year, level
        (annuity) payments. Must not exceed ``project_life_years``.
    """

    net_capacity_kw: float
    electricity_price_per_mwh: float
    discount_rate: float

    installed_cost_per_kw: float | None = None
    total_installed_cost: float | None = None
    fixed_om_per_kw_year: float = 0.0
    variable_om_per_mwh: float = 0.0
    om_escalation: float = 0.0
    salvage_fraction: float = 0.0

    capacity_factor: float | None = None
    operating_hours: float | None = None
    degradation_rate: float = 0.0
    construction_years: int = 1
    capex_schedule: tuple[float, ...] | None = None
    project_life_years: int = 20

    electricity_price_escalation: float = 0.0
    export_fraction: float = 0.0
    export_price_per_mwh: float | None = None
    export_price_escalation: float | None = None
    carbon_price_per_tonne: float = 0.0
    carbon_price_escalation: float = 0.0
    emission_factor_t_per_mwh: float = 0.0

    equity_discount_rate: float | None = None
    inflation_rate: float = 0.0
    income_tax_rate: float = 0.0
    tax_loss_treatment: str = "offset"
    depreciation: str | tuple[float, ...] = "straight_line"
    depreciation_years: int | None = None
    incentive_fraction: float = 0.0
    incentive_basis_reduction: float = 0.0
    incentive_timing: str = "first_operating_year"
    debt_fraction: float = 0.0
    debt_interest_rate: float = 0.0
    debt_term_years: int = 0

    name: str = ""

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        def put(field: str, value: Any) -> None:
            object.__setattr__(self, field, value)

        for f in WHOLE_YEAR_FIELDS:
            v = getattr(self, f)
            if v is None:
                continue
            if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
                raise ValueError(f"{f} must be a whole number of years, got {v!r}")
            put(f, int(v))

        if self.capex_schedule is not None:
            put("capex_schedule", tuple(float(x) for x in self.capex_schedule))
        if not isinstance(self.depreciation, str):
            put("depreciation", tuple(float(x) for x in self.depreciation))

        if not self.net_capacity_kw > 0:
            raise ValueError("net_capacity_kw must be positive")

        if (self.installed_cost_per_kw is None) == (self.total_installed_cost is None):
            raise ValueError(
                "give exactly one of installed_cost_per_kw and total_installed_cost"
            )
        if self.capital_cost < 0:
            raise ValueError("capital cost must not be negative")

        if (self.capacity_factor is None) == (self.operating_hours is None):
            raise ValueError("give exactly one of capacity_factor and operating_hours")
        if self.capacity_factor is not None and not 0 < self.capacity_factor <= 1:
            raise ValueError("capacity_factor must be in (0, 1]")
        if self.operating_hours is not None and not (
            0 < self.operating_hours <= HOURS_PER_YEAR
        ):
            raise ValueError("operating_hours must be in (0, 8760]")

        if not 0 <= self.degradation_rate < 1:
            raise ValueError("degradation_rate must be in [0, 1)")
        if self.construction_years < 1:
            raise ValueError("construction_years must be at least 1")
        if self.project_life_years < 1:
            raise ValueError("project_life_years must be at least 1")
        if self.capex_schedule is not None:
            if len(self.capex_schedule) != self.construction_years:
                raise ValueError(
                    "capex_schedule must have one entry per construction year"
                )
            if any(x < 0 for x in self.capex_schedule) or abs(
                sum(self.capex_schedule) - 1.0
            ) > 1e-9:
                raise ValueError("capex_schedule must be non-negative and sum to 1")

        if self.fixed_om_per_kw_year < 0 or self.variable_om_per_mwh < 0:
            raise ValueError("O&M costs must not be negative")
        if self.electricity_price_per_mwh < 0:
            raise ValueError("electricity_price_per_mwh must not be negative")
        for f in (
            "discount_rate",
            "inflation_rate",
            "electricity_price_escalation",
            "om_escalation",
            "carbon_price_escalation",
        ):
            if not getattr(self, f) > -1:
                raise ValueError(f"{f} must be greater than -1")
        if self.equity_discount_rate is not None and not self.equity_discount_rate > -1:
            raise ValueError("equity_discount_rate must be greater than -1")
        if self.export_price_escalation is not None and not (
            self.export_price_escalation > -1
        ):
            raise ValueError("export_price_escalation must be greater than -1")

        if not 0 <= self.export_fraction <= 1:
            raise ValueError("export_fraction must be in [0, 1]")
        if self.export_fraction > 0 and self.export_price_per_mwh is None:
            raise ValueError("export_price_per_mwh is required when export_fraction > 0")
        if self.export_price_per_mwh is not None and self.export_price_per_mwh < 0:
            raise ValueError("export_price_per_mwh must not be negative")
        if self.carbon_price_per_tonne < 0 or self.emission_factor_t_per_mwh < 0:
            raise ValueError("carbon price and emission factor must not be negative")

        if not 0 <= self.income_tax_rate < 1:
            raise ValueError("income_tax_rate must be in [0, 1)")
        if self.tax_loss_treatment not in ("offset", "carryforward"):
            raise ValueError("tax_loss_treatment must be 'offset' or 'carryforward'")

        if isinstance(self.depreciation, str):
            if (
                self.depreciation != "straight_line"
                and self.depreciation not in NAMED_DEPRECIATION_SCHEDULES
            ):
                raise ValueError(
                    f"unknown depreciation schedule {self.depreciation!r}; use "
                    "'straight_line', one of "
                    f"{sorted(NAMED_DEPRECIATION_SCHEDULES)} or a list of fractions"
                )
        else:
            if len(self.depreciation) == 0 or any(x < 0 for x in self.depreciation):
                raise ValueError("depreciation fractions must be non-negative")
            if abs(sum(self.depreciation) - 1.0) > 1e-6:
                raise ValueError("depreciation fractions must sum to 1")
        if self.depreciation_years is not None and self.depreciation_years < 1:
            raise ValueError("depreciation_years must be at least 1")

        if not 0 <= self.incentive_fraction <= 1:
            raise ValueError("incentive_fraction must be in [0, 1]")
        if not 0 <= self.incentive_basis_reduction <= 1:
            raise ValueError("incentive_basis_reduction must be in [0, 1]")
        if self.incentive_timing not in ("first_operating_year", "with_capex"):
            raise ValueError(
                "incentive_timing must be 'first_operating_year' or 'with_capex'"
            )

        if not 0 <= self.debt_fraction <= 1:
            raise ValueError("debt_fraction must be in [0, 1]")
        if self.debt_fraction > 0:
            if self.debt_interest_rate < 0:
                raise ValueError("debt_interest_rate must not be negative")
            if not 1 <= self.debt_term_years <= self.project_life_years:
                raise ValueError(
                    "debt_term_years must be between 1 and project_life_years"
                )
        if not -1 <= self.salvage_fraction <= 1:
            raise ValueError("salvage_fraction must be in [-1, 1]")

    # ------------------------------------------------------------------
    # derived quantities
    # ------------------------------------------------------------------
    @property
    def capital_cost(self) -> float:
        """Total installed capital cost ``C`` [currency]."""
        if self.total_installed_cost is not None:
            return float(self.total_installed_cost)
        return float(self.installed_cost_per_kw) * self.net_capacity_kw

    @property
    def full_load_hours(self) -> float:
        """Equivalent full-load hours per year [h/yr] (= 8760 * capacity factor)."""
        if self.operating_hours is not None:
            return float(self.operating_hours)
        return float(self.capacity_factor) * HOURS_PER_YEAR

    @property
    def first_year_energy_mwh(self) -> float:
        """Net energy in the first operating year, ``P * h / 1000`` [MWh]."""
        return self.net_capacity_kw * self.full_load_hours / 1000.0

    @property
    def real_discount_rate(self) -> float:
        """Real discount rate ``(1 + i) / (1 + g) - 1`` [1/yr]."""
        return real_rate(self.discount_rate, self.inflation_rate)

    @property
    def effective_equity_discount_rate(self) -> float:
        """Equity discount rate, defaulting to ``discount_rate`` [1/yr]."""
        if self.equity_discount_rate is None:
            return self.discount_rate
        return self.equity_discount_rate

    @property
    def depreciable_basis(self) -> float:
        """Depreciable basis ``C (1 - b * incentive_fraction)`` [currency]."""
        return self.capital_cost * (
            1.0 - self.incentive_basis_reduction * self.incentive_fraction
        )

    @property
    def depreciation_fractions(self) -> tuple[float, ...]:
        """Yearly fractions of the depreciable basis, from operating year 1."""
        if isinstance(self.depreciation, str):
            if self.depreciation == "straight_line":
                years = self.depreciation_years or self.project_life_years
                return tuple([1.0 / years] * years)
            return NAMED_DEPRECIATION_SCHEDULES[self.depreciation]
        return self.depreciation

    @property
    def capex_fractions(self) -> tuple[float, ...]:
        """Fractions of the capital cost spent at ``t = 0 .. c-1``."""
        if self.capex_schedule is not None:
            return self.capex_schedule
        c = self.construction_years
        return tuple([1.0 / c] * c)

    @property
    def n_periods(self) -> int:
        """Length of the cash-flow vectors, ``c + n`` (t = 0 .. c+n-1)."""
        return self.construction_years + self.project_life_years

    # ------------------------------------------------------------------
    # parameter access by name (used by sensitivity and Monte Carlo)
    # ------------------------------------------------------------------
    @staticmethod
    def parameter_names() -> tuple[str, ...]:
        """Names accepted by :meth:`get_parameter` / :meth:`with_parameter`."""
        return tuple(f.name for f in dataclasses.fields(ProjectInputs)) + _PSEUDO_PARAMETERS

    def get_parameter(self, name: str) -> Any:
        """Return an input by name.

        Besides the dataclass fields, two derived names are accepted:
        ``"capital_cost"`` (total installed cost) and ``"full_load_hours"``.
        ``installed_cost_per_kw`` and ``capacity_factor`` are derived when
        the project was specified with the alternative input.
        """
        if name == "capital_cost":
            return self.capital_cost
        if name == "full_load_hours":
            return self.full_load_hours
        if name == "installed_cost_per_kw":
            return self.capital_cost / self.net_capacity_kw
        if name == "total_installed_cost":
            return self.capital_cost
        if name == "capacity_factor":
            return self.full_load_hours / HOURS_PER_YEAR
        if name == "operating_hours":
            return self.full_load_hours
        if name == "equity_discount_rate":
            return self.effective_equity_discount_rate
        if name not in self.parameter_names():
            raise KeyError(f"unknown parameter {name!r}")
        return getattr(self, name)

    def with_parameter(self, name: str, value: Any) -> "ProjectInputs":
        """Return a copy with one input changed (inputs are re-validated).

        Setting ``capital_cost`` / ``total_installed_cost`` fixes the total
        cost (it no longer scales with capacity); setting
        ``installed_cost_per_kw`` makes it scale again. Likewise for
        ``full_load_hours`` / ``operating_hours`` versus ``capacity_factor``.
        Whole-year inputs are rounded to the nearest integer.
        """
        if name in ("capital_cost", "total_installed_cost"):
            return dataclasses.replace(
                self, total_installed_cost=float(value), installed_cost_per_kw=None
            )
        if name == "installed_cost_per_kw":
            return dataclasses.replace(
                self, installed_cost_per_kw=float(value), total_installed_cost=None
            )
        if name in ("full_load_hours", "operating_hours"):
            return dataclasses.replace(
                self, operating_hours=float(value), capacity_factor=None
            )
        if name == "capacity_factor":
            return dataclasses.replace(
                self, capacity_factor=float(value), operating_hours=None
            )
        if name not in self.parameter_names():
            raise KeyError(f"unknown parameter {name!r}")
        if name in WHOLE_YEAR_FIELDS and value is not None:
            value = int(round(float(value)))
        return dataclasses.replace(self, **{name: value})

    # ------------------------------------------------------------------
    # (de)serialisation
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProjectInputs":
        """Build from a mapping. Keys starting with ``_`` are ignored
        (use them for comments in JSON); any other unknown key is an error.
        """
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key.startswith("_"):
                continue
            if key not in known:
                raise ValueError(f"unknown project input {key!r}")
            kwargs[key] = value
        try:
            return cls(**kwargs)
        except TypeError as exc:  # missing required field
            raise ValueError(str(exc)) from exc

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict representation suitable for ``json.dump``."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = list(v) if isinstance(v, tuple) else v
        return out

    @classmethod
    def from_json(cls, path: str | Path) -> "ProjectInputs":
        """Load from a JSON file.

        The file may hold the inputs at top level or under a ``"project"``
        key (the layout used by the command-line tool).
        """
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "project" in data:
            data = data["project"]
        return cls.from_dict(data)

    def to_json(self, path: str | Path) -> None:
        """Write the inputs to a JSON file."""
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
            fh.write("\n")

