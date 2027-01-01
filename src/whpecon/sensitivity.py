"""One-at-a-time sensitivity (tornado table) and break-even solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

from .inputs import HOURS_PER_YEAR, WHOLE_YEAR_FIELDS, ProjectInputs
from .model import evaluate, get_metric

__all__ = [
    "DEFAULT_TORNADO_PARAMETERS",
    "TornadoRow",
    "TornadoTable",
    "tornado",
    "BreakEvenResult",
    "break_even",
]

DEFAULT_TORNADO_PARAMETERS: tuple[str, ...] = (
    "capital_cost",
    "electricity_price_per_mwh",
    "full_load_hours",
    "fixed_om_per_kw_year",
    "variable_om_per_mwh",
    "discount_rate",
    "electricity_price_escalation",
    "om_escalation",
    "degradation_rate",
    "income_tax_rate",
    "incentive_fraction",
    "project_life_years",
)

# Physical / logical limits applied when a perturbed value would leave the
# valid range. The value actually used is reported in the table.
_BOUNDS: dict[str, tuple[float, float]] = {
    "capacity_factor": (1e-9, 1.0),
    "full_load_hours": (1e-6, HOURS_PER_YEAR),
    "operating_hours": (1e-6, HOURS_PER_YEAR),
    "export_fraction": (0.0, 1.0),
    "income_tax_rate": (0.0, 0.999999),
    "incentive_fraction": (0.0, 1.0),
    "incentive_basis_reduction": (0.0, 1.0),
    "debt_fraction": (0.0, 1.0),
    "degradation_rate": (0.0, 0.999999),
    "salvage_fraction": (-1.0, 1.0),
}


def _clip(name: str, value: float) -> float:
    if name in _BOUNDS:
        lo, hi = _BOUNDS[name]
        return min(max(value, lo), hi)
    return value


@dataclass(frozen=True)
class TornadoRow:
    """Effect of moving one input down and up while all others stay at base.

    ``low_value`` / ``high_value`` are the input values actually evaluated
    (after clipping to the valid range and rounding of whole-year inputs).
    ``npv_low`` is the NPV metric with the input at ``low_value``; it is not
    necessarily the lower NPV.
    """

    parameter: str
    base_value: float
    low_value: float
    high_value: float
    npv_low: float
    npv_high: float
    lcoe_low: float
    lcoe_high: float

    @property
    def npv_swing(self) -> float:
        """``|npv_high - npv_low|``."""
        return abs(self.npv_high - self.npv_low)

    @property
    def lcoe_swing(self) -> float:
        """``|lcoe_high - lcoe_low|``."""
        return abs(self.lcoe_high - self.lcoe_low)


@dataclass(frozen=True)
class TornadoTable:
    """Result of :func:`tornado`, rows sorted by decreasing NPV swing."""

    rows: tuple[TornadoRow, ...]
    variation: float
    npv_metric: str
    lcoe_metric: str
    base_npv: float
    base_lcoe: float
    skipped: tuple[str, ...]
    """Parameters whose base value is zero (a relative change has no effect)."""

    def format(self) -> str:
        """Fixed-width text table."""
        pct = f"{self.variation:.0%}"
        head = (
            f"One-at-a-time sensitivity, each input -{pct} / +{pct}\n"
            f"base {self.npv_metric} = {self.base_npv:,.0f}; "
            f"base {self.lcoe_metric} = {self.base_lcoe:,.2f} per MWh\n"
        )
        w = max([len(r.parameter) for r in self.rows] + [9])
        lines = [
            f"{'parameter':<{w}}  {'low value':>12}  {'high value':>12}  "
            f"{'NPV @low':>13}  {'NPV @high':>13}  {'NPV swing':>13}  "
            f"{'LCOE @low':>9}  {'LCOE @high':>10}",
            "-" * (w + 96),
        ]
        for r in self.rows:
            lines.append(
                f"{r.parameter:<{w}}  {r.low_value:>12,.4g}  {r.high_value:>12,.4g}  "
                f"{r.npv_low:>13,.0f}  {r.npv_high:>13,.0f}  {r.npv_swing:>13,.0f}  "
                f"{r.lcoe_low:>9,.2f}  {r.lcoe_high:>10,.2f}"
            )
        if self.skipped:
            lines.append("skipped (base value is zero): " + ", ".join(self.skipped))
        return head + "\n".join(lines)


def tornado(
    inputs: ProjectInputs,
    parameters: Sequence[str] | None = None,
    variation: float = 0.10,
    npv_metric: str = "npv_after_tax",
    lcoe_metric: str = "lcoe_nominal",
) -> TornadoTable:
    """One-at-a-time sensitivity of NPV and LCOE.

    Each selected input ``v`` is set in turn to ``v (1 - variation)`` and
    ``v (1 + variation)`` with every other input at its base value, and the
    model is re-evaluated. The change is relative to the input's own value,
    so a rate of 8 % varied by 10 % becomes 7.2 % and 8.8 %.

    Parameters
    ----------
    inputs:
        Base case.
    parameters:
        Names accepted by :meth:`ProjectInputs.with_parameter`. Default:
        :data:`DEFAULT_TORNADO_PARAMETERS`. Inputs whose base value is zero
        are skipped and listed in ``TornadoTable.skipped``.
    variation:
        Relative change, e.g. ``0.10`` for +/-10 %.
    npv_metric, lcoe_metric:
        Names from :data:`whpecon.model.METRICS`.

    Notes
    -----
    Values are clipped to their valid range (for example full-load hours
    cannot exceed 8760) and whole-year inputs are rounded; the table reports
    the values actually used. One-at-a-time analysis ignores interactions
    between inputs.
    """
    if not variation > 0:
        raise ValueError("variation must be positive")
    names = DEFAULT_TORNADO_PARAMETERS if parameters is None else tuple(parameters)
    base = evaluate(inputs)
    rows: list[TornadoRow] = []
    skipped: list[str] = []
    for name in names:
        base_value = inputs.get_parameter(name)
        if base_value is None or isinstance(base_value, (str, tuple)):
            raise ValueError(f"parameter {name!r} is not numeric")
        base_value = float(base_value)
        if base_value == 0.0:
            skipped.append(name)
            continue
        evaluated = []
        for factor in (1.0 - variation, 1.0 + variation):
            value = _clip(name, base_value * factor)
            try:
                case = inputs.with_parameter(name, value)
            except ValueError as exc:
                raise ValueError(
                    f"cannot set {name} = {value:g} for the sensitivity run: {exc}"
                ) from exc
            res = evaluate(case)
            evaluated.append(
                (
                    float(case.get_parameter(name)),
                    get_metric(res, npv_metric),
                    get_metric(res, lcoe_metric),
                )
            )
        (lo_v, lo_npv, lo_lcoe), (hi_v, hi_npv, hi_lcoe) = evaluated
        rows.append(
            TornadoRow(name, base_value, lo_v, hi_v, lo_npv, hi_npv, lo_lcoe, hi_lcoe)
        )
    rows.sort(key=lambda r: r.npv_swing, reverse=True)
    return TornadoTable(
        rows=tuple(rows),
        variation=variation,
        npv_metric=npv_metric,
        lcoe_metric=lcoe_metric,
        base_npv=get_metric(base, npv_metric),
        base_lcoe=get_metric(base, lcoe_metric),
        skipped=tuple(skipped),
    )


@dataclass(frozen=True)
class BreakEvenResult:
    """Outcome of :func:`break_even`.

    ``value`` is the input value at which ``metric == target``, or ``None``
    with an explanation in ``reason``. ``residual`` is ``metric - target`` at
    the returned value.
    """

    parameter: str
    metric: str
    target: float
    value: float | None
    residual: float | None = None
    reason: str = ""

    def __bool__(self) -> bool:
        return self.value is not None


_SEARCH_FACTORS = (
    0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0,
    1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0,
)


def break_even(
    inputs: ProjectInputs,
    parameter: str,
    metric: str = "npv_after_tax",
    target: float = 0.0,
    bounds: tuple[float, float] | None = None,
) -> BreakEvenResult:
    """Find the value of one input at which a metric hits a target.

    Solves ``metric(inputs with parameter = v) - target = 0`` for ``v`` with
    Brent's method. Typical uses: the electricity price or the capital cost
    at which NPV = 0.

    Parameters
    ----------
    inputs:
        Base case.
    parameter:
        Continuous input name accepted by
        :meth:`ProjectInputs.with_parameter` (whole-year inputs are not
        supported).
    metric:
        Name from :data:`whpecon.model.METRICS`.
    target:
        Target value of the metric.
    bounds:
        Optional ``(low, high)`` search interval. Without it the search scans
        multiples 0x to 100x of the base value and uses the sign change
        nearest the base value; that requires a non-zero base value.

    Returns
    -------
    BreakEvenResult
        ``value is None`` if no sign change was found in the search range.
    """
    base_value = inputs.get_parameter(parameter)
    if base_value is None or isinstance(base_value, (str, tuple, bool)):
        raise ValueError(f"parameter {parameter!r} is not numeric")
    if parameter in WHOLE_YEAR_FIELDS:
        raise ValueError(f"parameter {parameter!r} is a whole-year input")
    base_value = float(base_value)

    def f(v: float) -> float:
        return get_metric(evaluate(inputs.with_parameter(parameter, v)), metric) - target

    if bounds is not None:
        candidates = list(np.linspace(bounds[0], bounds[1], 41))
    else:
        if base_value == 0.0:
            raise ValueError(
                f"base value of {parameter!r} is zero; pass bounds=(low, high)"
            )
        candidates = sorted(base_value * k for k in _SEARCH_FACTORS)

    points: list[tuple[float, float]] = []
    for v in candidates:
        try:
            fv = f(v)
        except ValueError:
            continue  # outside the valid range of this input
        if np.isfinite(fv):
            points.append((v, fv))

    brackets = []
    for (v0, f0), (v1, f1) in zip(points[:-1], points[1:]):
        if f0 == 0.0:
            return BreakEvenResult(parameter, metric, target, v0, 0.0)
        if f0 * f1 < 0.0:
            brackets.append((v0, v1))
    if points and points[-1][1] == 0.0:
        return BreakEvenResult(parameter, metric, target, points[-1][0], 0.0)
    if not brackets:
        lo = min(candidates)
        hi = max(candidates)
        return BreakEvenResult(
            parameter, metric, target, None, None,
            f"{metric} - target does not change sign for {parameter} "
            f"between {lo:g} and {hi:g}",
        )
    # choose the bracket closest to the base value
    v0, v1 = min(
        brackets,
        key=lambda b: 0.0 if b[0] <= base_value <= b[1]
        else min(abs(b[0] - base_value), abs(b[1] - base_value)),
    )
    root = brentq(f, v0, v1, xtol=1e-12 * max(1.0, abs(v1)), rtol=1e-14, maxiter=200)
    return BreakEvenResult(parameter, metric, target, float(root), f(root))
