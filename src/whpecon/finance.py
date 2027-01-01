"""Time-value-of-money primitives.

All functions use end-of-period discrete compounding. A cash-flow vector
``cf`` is indexed by period ``t = 0, 1, ..., N`` with ``cf[0]`` occurring now
(undiscounted) and ``cf[t]`` occurring at the end of period ``t``.

Rates are decimal fractions per period (``0.08`` means 8 % per year).
Monetary values are in whatever currency unit the caller uses; the functions
are unit-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

__all__ = [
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
]


def capital_recovery_factor(rate: float, n_periods: float) -> float:
    """Capital recovery factor (CRF).

    Equation::

        CRF(i, n) = i (1 + i)^n / ((1 + i)^n - 1) = i / (1 - (1 + i)^-n)

    with the limit ``CRF(0, n) = 1 / n``.

    Parameters
    ----------
    rate:
        Interest or discount rate per period ``i`` (decimal fraction, > -1).
    n_periods:
        Number of periods ``n`` (> 0).

    Returns
    -------
    float
        CRF in 1/period. Multiplying a present amount by the CRF gives the
        level end-of-period payment that repays it over ``n`` periods.
    """
    if n_periods <= 0:
        raise ValueError("n_periods must be positive")
    if rate <= -1.0:
        raise ValueError("rate must be greater than -1")
    if rate == 0.0:
        return 1.0 / n_periods
    # i / (1 - (1+i)^-n), written with expm1/log1p so that it stays accurate
    # as i -> 0 (no cancellation in the denominator).
    return rate / -np.expm1(-n_periods * np.log1p(rate))


def present_worth_annuity_factor(rate: float, n_periods: float) -> float:
    """Uniform-series present-worth factor.

    Equation::

        PWF(i, n) = (1 - (1 + i)^-n) / i = 1 / CRF(i, n)

    The present value of ``n`` level end-of-period payments ``A`` is
    ``A * PWF(i, n)``.
    """
    return 1.0 / capital_recovery_factor(rate, n_periods)


def discount_factors(rate: float, n_periods: int) -> np.ndarray:
    """Discount factors ``(1 + i)^-t`` for ``t = 0 .. n_periods - 1``."""
    if rate <= -1.0:
        raise ValueError("rate must be greater than -1")
    return (1.0 + rate) ** -np.arange(n_periods, dtype=float)


def npv(rate: float, cash_flows: Sequence[float]) -> float:
    """Net present value.

    Equation::

        NPV = sum_{t=0..N} cf[t] / (1 + i)^t

    The first element is at ``t = 0`` and is not discounted. (This differs
    from the spreadsheet ``NPV()`` function, which discounts its first
    argument by one period.)
    """
    cf = np.asarray(cash_flows, dtype=float)
    return float(np.sum(cf * discount_factors(rate, cf.size)))


def real_rate(nominal_rate: float, inflation_rate: float) -> float:
    """Real rate from a nominal rate and inflation (Fisher relation).

    Equation::

        i_real = (1 + i_nominal) / (1 + g) - 1
    """
    if inflation_rate <= -1.0:
        raise ValueError("inflation_rate must be greater than -1")
    return (1.0 + nominal_rate) / (1.0 + inflation_rate) - 1.0


# --------------------------------------------------------------------------
# Internal rate of return
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class IRRResult:
    """Outcome of an IRR search.

    Attributes
    ----------
    value:
        The IRR as a decimal fraction per period, or ``None`` if no IRR
        exists or none was found in the search range.
    reason:
        Human-readable explanation; always filled in when ``value`` is
        ``None`` and also when several roots were found.
    roots:
        Every root found in the search range, ascending.
    """

    value: float | None
    reason: str = ""
    roots: tuple[float, ...] = ()

    @property
    def multiple_roots(self) -> bool:
        """True if more than one rate gives NPV = 0."""
        return len(self.roots) > 1

    def __bool__(self) -> bool:  # truthy when an IRR was found
        return self.value is not None


# The search is carried out in the discount-factor variable x = 1 / (1 + r),
# where NPV is the polynomial p(x) = sum cf[t] x^t. The grid spans
# x in [1e-6, 100], i.e. r from about +1e6 (100 000 000 %) down to -99 %.
_IRR_X_GRID = np.logspace(-6.0, 2.0, 801)
IRR_MIN_RATE = 1.0 / _IRR_X_GRID[-1] - 1.0
IRR_MAX_RATE = 1.0 / _IRR_X_GRID[0] - 1.0


def _scaled_npv(x: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """Return a positive multiple of NPV at discount factor ``x``.

    For ``x <= 1`` this is p(x) itself. For ``x > 1`` it is p(x) / x^N, which
    has the same sign and roots but cannot overflow for long cash-flow
    vectors. The two branches agree at ``x = 1``.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    low = x <= 1.0
    if np.any(low):
        out[low] = np.polyval(cf[::-1], x[low])
    if np.any(~low):
        out[~low] = np.polyval(cf, 1.0 / x[~low])
    return out


def irr(cash_flows: Sequence[float], guess: float = 0.10) -> IRRResult:
    """Internal rate of return by bracketing and Brent's method.

    The IRR is a rate ``r > -1`` such that::

        sum_{t=0..N} cf[t] / (1 + r)^t = 0

    Method: the NPV is evaluated on a fixed logarithmic grid of discount
    factors ``x = 1/(1+r)`` covering ``r`` from -99 % to about +1e6. Every
    sign change on the grid brackets a root, which is then refined with
    ``scipy.optimize.brentq``. No starting guess is needed for convergence.

    * If the cash flows never change sign there is no IRR and the result
      has ``value=None`` with a reason.
    * If the cash-flow signs change exactly once (the conventional
      investment pattern), Descartes' rule of signs guarantees at most one
      root, so the result is unique.
    * If the signs change more than once, several roots may exist. All roots
      found are returned in ``roots``; ``value`` is the root nearest
      ``guess`` and ``reason`` says that the IRR is not unique. Two roots
      lying between the same pair of adjacent grid points (about 2.3 % apart
      in ``1 + r``) would not be detected.

    Parameters
    ----------
    cash_flows:
        Cash flows ``cf[0..N]``, ``cf[0]`` at time zero.
    guess:
        Only used to choose among multiple roots.
    """
    cf = np.asarray(cash_flows, dtype=float)
    if cf.ndim != 1 or cf.size < 2:
        return IRRResult(None, "need at least two cash flows")
    if not np.all(np.isfinite(cf)):
        return IRRResult(None, "cash flows contain non-finite values")
    has_pos = bool(np.any(cf > 0.0))
    has_neg = bool(np.any(cf < 0.0))
    if not has_pos and not has_neg:
        return IRRResult(None, "all cash flows are zero")
    if not has_neg:
        return IRRResult(None, "no sign change: all cash flows are non-negative")
    if not has_pos:
        return IRRResult(None, "no sign change: all cash flows are non-positive")

    # Normalise so that tolerances are independent of the currency scale.
    cf = cf / np.max(np.abs(cf))
    g = _scaled_npv(_IRR_X_GRID, cf)

    ascending = cf.tolist()          # cf[0], cf[1], ..., cf[N]
    descending = ascending[::-1]     # cf[N], ..., cf[0]

    def f(x: float) -> float:
        # Scalar Horner evaluation of the same function as _scaled_npv.
        acc = 0.0
        if x <= 1.0:
            for coeff in descending:
                acc = acc * x + coeff
        else:
            y = 1.0 / x
            for coeff in ascending:
                acc = acc * y + coeff
        return acc

    sign = np.sign(g)
    # grid points that are exact roots, and cells whose ends differ in sign
    roots_x: list[float] = [float(x) for x in _IRR_X_GRID[sign == 0.0]]
    for j in np.flatnonzero(sign[:-1] * sign[1:] < 0.0):
        roots_x.append(
            brentq(f, _IRR_X_GRID[j], _IRR_X_GRID[j + 1],
                   xtol=1e-15, rtol=1e-14, maxiter=200)
        )
    if not roots_x:
        return IRRResult(
            None,
            "no rate between "
            f"{IRR_MIN_RATE:.0%} and {IRR_MAX_RATE:.3g} gives NPV = 0",
        )
    roots = tuple(sorted(1.0 / x - 1.0 for x in roots_x))
    if len(roots) == 1:
        return IRRResult(roots[0], "", roots)
    value = min(roots, key=lambda r: abs(r - guess))
    return IRRResult(
        value,
        f"IRR is not unique: {len(roots)} roots found; "
        f"returned the one nearest {guess:.1%}",
        roots,
    )


def mirr(
    cash_flows: Sequence[float], finance_rate: float, reinvest_rate: float
) -> float | None:
    """Modified internal rate of return.

    Equation::

        MIRR = ( FV(positive flows, reinvest_rate)
                 / -PV(negative flows, finance_rate) )^(1/N) - 1

    where ``FV = sum cf+[t] (1 + reinvest_rate)^(N - t)`` and
    ``PV = sum cf-[t] / (1 + finance_rate)^t``. Returns ``None`` when the
    cash flows do not contain both an outflow and an inflow.
    """
    cf = np.asarray(cash_flows, dtype=float)
    n = cf.size - 1
    if n < 1:
        return None
    t = np.arange(cf.size, dtype=float)
    pos = np.where(cf > 0.0, cf, 0.0)
    neg = np.where(cf < 0.0, cf, 0.0)
    fv_pos = float(np.sum(pos * (1.0 + reinvest_rate) ** (n - t)))
    pv_neg = float(np.sum(neg / (1.0 + finance_rate) ** t))
    if fv_pos <= 0.0 or pv_neg >= 0.0:
        return None
    return (fv_pos / -pv_neg) ** (1.0 / n) - 1.0


def simple_payback(cash_flows: Sequence[float]) -> float | None:
    """Simple (undiscounted) payback period in periods, measured from t = 0.

    The payback is the first time the cumulative cash flow reaches zero.
    Within the period in which that happens the cash flow is assumed to
    arrive uniformly, so::

        payback = (t - 1) + (-cum[t-1]) / cf[t]

    where ``t`` is the first period with ``cum[t] >= 0``.

    Returns ``0.0`` if there is no initial outflow, and ``None`` if the
    cumulative cash flow never becomes non-negative within the horizon.
    Later reversals (for example a decommissioning cost) are ignored.
    """
    cf = np.asarray(cash_flows, dtype=float)
    if cf.size == 0:
        return None
    cum = np.cumsum(cf)
    if cum[0] >= 0.0:
        return 0.0
    for t in range(1, cf.size):
        if cum[t] >= 0.0:
            return (t - 1) + (-cum[t - 1]) / cf[t]
    return None


def discounted_payback(rate: float, cash_flows: Sequence[float]) -> float | None:
    """Discounted payback period in periods, measured from t = 0.

    Same as :func:`simple_payback` applied to the discounted cash flows
    ``cf[t] / (1 + i)^t``.
    """
    cf = np.asarray(cash_flows, dtype=float)
    return simple_payback(cf * discount_factors(rate, cf.size))
