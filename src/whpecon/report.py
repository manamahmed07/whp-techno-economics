"""Plain-text reporting and project-file loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .finance import IRRResult
from .inputs import ProjectInputs
from .model import ProjectResults
from .montecarlo import Distribution, distribution_from_dict

__all__ = ["ProjectFile", "load_project_file", "format_summary"]


@dataclass(frozen=True)
class ProjectFile:
    """Contents of a project JSON file."""

    inputs: ProjectInputs
    distributions: dict[str, Distribution] = field(default_factory=dict)
    correlations: dict[tuple[str, str], float] = field(default_factory=dict)
    description: str = ""


def load_project_file(path: str | Path) -> ProjectFile:
    """Read a project JSON file.

    Layout::

        {
          "description": "free text",
          "project": { ...ProjectInputs fields... },
          "uncertainty": {
            "<input name>": {"dist": "triangular", "low": .., "mode": .., "high": ..},
            ...
          },
          "correlations": [["<input a>", "<input b>", <spearman rho>], ...]
        }

    ``uncertainty`` and ``correlations`` are optional. Keys starting with
    ``_`` are ignored everywhere and can hold comments. A file holding only
    the ``ProjectInputs`` fields at top level is also accepted.
    """
    with open(path, "r", encoding="utf-8") as fh:
        data: Any = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("project file must contain a JSON object")
    if "project" not in data:
        return ProjectFile(inputs=ProjectInputs.from_dict(data))
    allowed = {"project", "uncertainty", "correlations", "description"}
    for key in data:
        if not key.startswith("_") and key not in allowed:
            raise ValueError(f"unknown top-level key {key!r} in project file")
    inputs = ProjectInputs.from_dict(data["project"])
    distributions = {
        name: distribution_from_dict(spec)
        for name, spec in data.get("uncertainty", {}).items()
        if not name.startswith("_")
    }
    correlations: dict[tuple[str, str], float] = {}
    for item in data.get("correlations", []):
        if len(item) != 3:
            raise ValueError("each correlation must be [input_a, input_b, rho]")
        correlations[(str(item[0]), str(item[1]))] = float(item[2])
    return ProjectFile(
        inputs=inputs,
        distributions=distributions,
        correlations=correlations,
        description=str(data.get("description", "")),
    )


def _money(value: float) -> str:
    return f"{value:,.0f}"


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2%}"


def _irr(result: IRRResult) -> str:
    if result.value is None:
        return f"n/a ({result.reason})"
    text = f"{result.value:.2%}"
    if result.multiple_roots:
        text += f"  [{result.reason}]"
    return text


def _years(value: float | None) -> str:
    return "not reached within the project life" if value is None else f"{value:.2f} yr"


def format_summary(results: ProjectResults, show_formula: bool = True) -> str:
    """Multi-line text summary of inputs and appraisal metrics.

    Monetary values are in the currency of the inputs; no currency symbol is
    printed because the model is currency-agnostic.
    """
    p = results.inputs
    cf = results.cash_flows
    lines: list[str] = []

    def row(label: str, value: str) -> None:
        lines.append(f"  {label:<44}{value}")

    lines.append(f"Project: {p.name or '(unnamed)'}")
    lines.append("Inputs")
    row("Net capacity", f"{p.net_capacity_kw:,.1f} kW")
    row("Equivalent full-load hours", f"{p.full_load_hours:,.0f} h/yr "
        f"(capacity factor {p.full_load_hours / 8760.0:.3f})")
    row("First-year net energy", f"{p.first_year_energy_mwh:,.1f} MWh")
    row("Capital cost", f"{_money(p.capital_cost)} "
        f"({p.capital_cost / p.net_capacity_kw:,.0f} per kW)")
    row("Construction / operating life", f"{p.construction_years} yr / {p.project_life_years} yr")
    row("Discount rate nominal / real", f"{p.discount_rate:.2%} / {results.real_discount_rate:.2%}")
    row("Income tax rate", f"{p.income_tax_rate:.1%} (losses: {p.tax_loss_treatment})")
    dep = p.depreciation if isinstance(p.depreciation, str) else "custom schedule"
    row("Depreciation", f"{dep}, basis {_money(p.depreciable_basis)}")
    row("Investment incentive", f"{p.incentive_fraction:.1%} of capital cost")
    if p.debt_fraction > 0:
        row("Debt", f"{p.debt_fraction:.0%} of capital cost at {p.debt_interest_rate:.2%} "
            f"over {p.debt_term_years} yr, payment {_money(cf.debt_service.max())}/yr")
    else:
        row("Debt", "none")

    lines.append("Results")
    row("NPV pre-tax, project", _money(results.npv_pretax))
    row("NPV after-tax, project", _money(results.npv_after_tax))
    row("NPV after-tax, equity", _money(results.npv_equity))
    row("IRR pre-tax, project", _irr(results.irr_pretax))
    row("IRR after-tax, project (nominal)", _irr(results.irr_after_tax))
    row("IRR after-tax, project (real)", _rate(results.irr_after_tax_real))
    row("IRR after-tax, equity", _irr(results.irr_equity))
    row("MIRR after-tax, project", _rate(results.mirr_after_tax))
    row("Simple payback (after-tax, from t = 0)", _years(results.simple_payback_years))
    row("Discounted payback (after-tax, from t = 0)", _years(results.discounted_payback_years))
    row("LCOE pre-tax, nominal", f"{results.lcoe_nominal:,.2f} per MWh")
    row("LCOE pre-tax, real", f"{results.lcoe_real:,.2f} per MWh")
    row("LCOE after-tax, nominal", f"{results.lcoe_after_tax_nominal:,.2f} per MWh")
    row("LCOE after-tax, real", f"{results.lcoe_after_tax_real:,.2f} per MWh")
    row("Benefit-cost ratio (pre-tax)", f"{results.benefit_cost_ratio:.3f}")
    row("Capital recovery factor nominal / real",
        f"{results.capital_recovery_factor:.5f} / {results.capital_recovery_factor_real:.5f} per yr")
    if show_formula:
        from .model import LCOE_FORMULA

        lines.append("")
        lines.append(LCOE_FORMULA)
    return "\n".join(lines)
