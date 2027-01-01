"""whpecon: techno-economic appraisal of waste-heat-to-power projects.

Turns a technical design (net kW, operating hours) and a set of user-supplied
cost, price, tax and financing inputs into an annual cash-flow table and the
usual appraisal metrics (NPV, IRR, MIRR, payback, LCOE, benefit-cost ratio),
with one-at-a-time sensitivity, break-even and Monte Carlo analysis.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .finance import (
    IRRResult,
    capital_recovery_factor,
    discount_factors,
    discounted_payback,
    irr,
    mirr,
    npv,
    present_worth_annuity_factor,
    real_rate,
    simple_payback,
)
from .inputs import (
    MACRS_5_HALF_YEAR,
    NAMED_DEPRECIATION_SCHEDULES,
    ProjectInputs,
)
from .model import (
    LCOE_FORMULA,
    CashFlowTable,
    ProjectResults,
    build_cash_flows,
    evaluate,
    get_metric,
)
from .montecarlo import (
    Distribution,
    Lognormal,
    MonteCarloResult,
    Normal,
    Triangular,
    Uniform,
    distribution_from_dict,
    run_monte_carlo,
    sample_inputs,
)
from .report import ProjectFile, format_summary, load_project_file
from .sensitivity import (
    BreakEvenResult,
    TornadoRow,
    TornadoTable,
    break_even,
    tornado,
)

__all__ = [
    "__version__",
    "IRRResult",
    "capital_recovery_factor",
    "present_worth_annuity_factor",
    "discount_factors",
    "npv",
    "irr",
    "mirr",
    "simple_payback",
    "discounted_payback",
    "real_rate",
    "MACRS_5_HALF_YEAR",
    "NAMED_DEPRECIATION_SCHEDULES",
    "ProjectInputs",
    "LCOE_FORMULA",
    "CashFlowTable",
    "ProjectResults",
    "build_cash_flows",
    "evaluate",
    "get_metric",
    "Distribution",
    "Triangular",
    "Normal",
    "Uniform",
    "Lognormal",
    "distribution_from_dict",
    "sample_inputs",
    "MonteCarloResult",
    "run_monte_carlo",
    "ProjectFile",
    "load_project_file",
    "format_summary",
    "TornadoRow",
    "TornadoTable",
    "tornado",
    "BreakEvenResult",
    "break_even",
]
