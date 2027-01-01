"""Seeded Monte Carlo uncertainty analysis.

Sampling is by inverse transform: independent uniforms ``u`` are drawn from
``numpy.random.default_rng(seed)`` (one column per uncertain input, in the
order the inputs are given) and mapped through each distribution's quantile
function. The same seed therefore always gives the same samples.

Optional rank correlation uses a Gaussian copula: the uniforms are mapped to
standard normals, correlated with the Cholesky factor of a matrix ``R`` and
mapped back to uniforms, which leaves every marginal distribution unchanged.
For a bivariate normal pair the Spearman rank correlation ``rho_s`` and the
Pearson correlation ``rho`` are related by::

    rho_s = (6 / pi) * asin(rho / 2)      <=>      rho = 2 sin(pi rho_s / 6)

so the requested Spearman correlations are converted with the second form
before the Cholesky factorisation. Rank correlation is invariant under the
monotone quantile transforms, so the sampled inputs have the requested
Spearman correlation (up to sampling error) whatever their marginals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr, ndtri

from .inputs import WHOLE_YEAR_FIELDS, ProjectInputs
from .model import ProjectResults, evaluate

__all__ = [
    "Distribution",
    "Triangular",
    "Normal",
    "Uniform",
    "Lognormal",
    "distribution_from_dict",
    "sample_inputs",
    "MonteCarloResult",
    "run_monte_carlo",
]


class Distribution:
    """Base class: a univariate distribution defined by its quantile function."""

    def ppf(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        """Quantile function (inverse CDF) evaluated at ``u`` in (0, 1)."""
        raise NotImplementedError

    def mean(self) -> float:  # pragma: no cover - abstract
        """Analytic mean of the distribution."""
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Distribution):
    """Uniform on ``[low, high]``.

    Quantile: ``x = low + u (high - low)``. Mean: ``(low + high) / 2``.
    """

    low: float
    high: float

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError("Uniform requires low <= high")

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return self.low + np.asarray(u, dtype=float) * (self.high - self.low)

    def mean(self) -> float:
        return 0.5 * (self.low + self.high)


@dataclass(frozen=True)
class Triangular(Distribution):
    """Triangular with minimum ``low``, most likely value ``mode``, maximum ``high``.

    Quantile, with ``Fc = (mode - low) / (high - low)``::

        x = low  + sqrt(u (high - low)(mode - low))          for u <  Fc
        x = high - sqrt((1 - u)(high - low)(high - mode))    for u >= Fc

    Mean: ``(low + mode + high) / 3``. ``low == mode == high`` is allowed and
    gives a constant.
    """

    low: float
    mode: float
    high: float

    def __post_init__(self) -> None:
        if not self.low <= self.mode <= self.high:
            raise ValueError("Triangular requires low <= mode <= high")

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        width = self.high - self.low
        if width == 0.0:
            return np.full_like(u, self.low)
        fc = (self.mode - self.low) / width
        left = self.low + np.sqrt(u * width * (self.mode - self.low))
        right = self.high - np.sqrt((1.0 - u) * width * (self.high - self.mode))
        return np.where(u < fc, left, right)

    def mean(self) -> float:
        return (self.low + self.mode + self.high) / 3.0


@dataclass(frozen=True)
class Normal(Distribution):
    """Normal with mean ``mean_`` and standard deviation ``sd``, optionally
    truncated to ``[low, high]``.

    Quantile::

        x = mean + sd * Phi^-1( Phi(a) + u (Phi(b) - Phi(a)) )

    with ``a = (low - mean) / sd`` and ``b = (high - mean) / sd`` (``Phi(a) =
    0`` and ``Phi(b) = 1`` without truncation). Truncation keeps samples in a
    physically valid range; asymmetric truncation shifts the mean, which
    :meth:`mean` accounts for:
    ``mean + sd (phi(a) - phi(b)) / (Phi(b) - Phi(a))``.
    """

    mean_: float
    sd: float
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if self.sd < 0:
            raise ValueError("Normal requires sd >= 0")
        if self.low is not None and self.high is not None and self.high < self.low:
            raise ValueError("Normal truncation requires low <= high")

    def _cdf_limits(self) -> tuple[float, float]:
        pa = 0.0 if self.low is None else float(ndtr((self.low - self.mean_) / self.sd))
        pb = 1.0 if self.high is None else float(ndtr((self.high - self.mean_) / self.sd))
        return pa, pb

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if self.sd == 0.0:
            return np.full_like(u, self._constant())
        pa, pb = self._cdf_limits()
        if pb - pa <= 0.0:
            raise ValueError("Normal truncation interval has zero probability")
        x = self.mean_ + self.sd * ndtri(pa + u * (pb - pa))
        if self.low is not None:
            x = np.maximum(x, self.low)
        if self.high is not None:
            x = np.minimum(x, self.high)
        return x

    def _constant(self) -> float:
        x = self.mean_
        if self.low is not None:
            x = max(x, self.low)
        if self.high is not None:
            x = min(x, self.high)
        return x

    def mean(self) -> float:
        if self.sd == 0.0:
            return self._constant()
        if self.low is None and self.high is None:
            return self.mean_
        pa, pb = self._cdf_limits()

        def pdf(limit: float | None) -> float:
            if limit is None:
                return 0.0
            z = (limit - self.mean_) / self.sd
            return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

        return self.mean_ + self.sd * (pdf(self.low) - pdf(self.high)) / (pb - pa)


@dataclass(frozen=True)
class Lognormal(Distribution):
    """Lognormal specified by the arithmetic mean ``mean_`` and standard
    deviation ``sd`` of the variable itself (not of its logarithm).

    Conversion to the parameters of ``ln X ~ N(mu, sigma^2)``::

        sigma^2 = ln(1 + sd^2 / mean^2),     mu = ln(mean) - sigma^2 / 2

    Quantile: ``x = exp(mu + sigma * Phi^-1(u))``.
    """

    mean_: float
    sd: float

    def __post_init__(self) -> None:
        if self.mean_ <= 0:
            raise ValueError("Lognormal requires mean > 0")
        if self.sd < 0:
            raise ValueError("Lognormal requires sd >= 0")

    @property
    def sigma(self) -> float:
        """Standard deviation of ``ln X``."""
        return math.sqrt(math.log1p((self.sd / self.mean_) ** 2))

    @property
    def mu(self) -> float:
        """Mean of ``ln X``."""
        return math.log(self.mean_) - 0.5 * self.sigma**2

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if self.sd == 0.0:
            return np.full_like(u, self.mean_)
        return np.exp(self.mu + self.sigma * ndtri(u))

    def mean(self) -> float:
        return self.mean_


def distribution_from_dict(spec: Mapping[str, Any]) -> Distribution:
    """Build a distribution from a JSON-style mapping.

    Accepted forms::

        {"dist": "triangular", "low": a, "mode": m, "high": b}
        {"dist": "uniform",    "low": a, "high": b}
        {"dist": "normal",     "mean": m, "sd": s, "low": a, "high": b}   (low/high optional)
        {"dist": "lognormal",  "mean": m, "sd": s}
    """
    spec = {k: v for k, v in spec.items() if not k.startswith("_")}
    kind = str(spec.pop("dist", "")).lower()
    try:
        if kind == "triangular":
            return Triangular(spec.pop("low"), spec.pop("mode"), spec.pop("high"), **spec)
        if kind == "uniform":
            return Uniform(spec.pop("low"), spec.pop("high"), **spec)
        if kind == "normal":
            return Normal(
                spec.pop("mean"), spec.pop("sd"),
                low=spec.pop("low", None), high=spec.pop("high", None), **spec,
            )
        if kind == "lognormal":
            return Lognormal(spec.pop("mean"), spec.pop("sd"), **spec)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"bad specification for {kind!r} distribution: {exc}") from exc
    raise ValueError(
        f"unknown distribution {kind!r}; use triangular, uniform, normal or lognormal"
    )


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------

_U_EPS = 1e-15


def _copula_cholesky(
    names: Sequence[str], correlations: Mapping[tuple[str, str], float]
) -> np.ndarray:
    """Cholesky factor of the Gaussian-copula correlation matrix that yields
    the requested Spearman rank correlations."""
    k = len(names)
    index = {name: j for j, name in enumerate(names)}
    rho = np.eye(k)
    for (a, b), rho_s in correlations.items():
        if a not in index or b not in index:
            raise ValueError(
                f"correlation given for ({a!r}, {b!r}) but both must be uncertain inputs"
            )
        if a == b:
            raise ValueError("cannot correlate an input with itself")
        if not -1.0 < rho_s < 1.0:
            raise ValueError("rank correlations must be strictly between -1 and 1")
        pearson = 2.0 * math.sin(math.pi * rho_s / 6.0)
        rho[index[a], index[b]] = rho[index[b], index[a]] = pearson
    try:
        return np.linalg.cholesky(rho)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "the requested rank correlations do not form a positive-definite matrix"
        ) from exc


def sample_inputs(
    distributions: Mapping[str, Distribution],
    n_samples: int,
    seed: int | None = None,
    correlations: Mapping[tuple[str, str], float] | None = None,
) -> dict[str, np.ndarray]:
    """Draw samples of the uncertain inputs.

    Parameters
    ----------
    distributions:
        Input name -> distribution. Column order follows the mapping order.
    n_samples:
        Number of samples.
    seed:
        Seed for ``numpy.random.default_rng``.
    correlations:
        Optional ``{(name_a, name_b): spearman_rho}``. See module docstring.

    Returns
    -------
    dict
        Input name -> array of ``n_samples`` values.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    names = list(distributions)
    rng = np.random.default_rng(seed)
    u = rng.random((n_samples, len(names)))
    u = np.clip(u, _U_EPS, 1.0 - _U_EPS)
    if correlations:
        chol = _copula_cholesky(names, correlations)
        z = ndtri(u) @ chol.T
        u = np.clip(ndtr(z), _U_EPS, 1.0 - _U_EPS)
    return {name: distributions[name].ppf(u[:, j]) for j, name in enumerate(names)}


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class MonteCarloResult:
    """Monte Carlo output.

    Arrays have one entry per sample. ``irr_after_tax`` is NaN where no IRR
    exists. Percentiles follow the cumulative convention: P10 is the value
    that 10 % of samples fall below (so P10 <= P50 <= P90 for every metric).
    """

    base: ProjectResults
    """Deterministic result at the base inputs."""
    samples: dict[str, np.ndarray]
    npv_after_tax: np.ndarray
    npv_equity: np.ndarray
    irr_after_tax: np.ndarray
    lcoe_nominal: np.ndarray
    lcoe_real: np.ndarray
    seed: int | None

    @property
    def n_samples(self) -> int:
        return int(self.npv_after_tax.size)

    @property
    def prob_npv_positive(self) -> float:
        """Fraction of samples with after-tax project NPV > 0."""
        return float(np.mean(self.npv_after_tax > 0.0))

    @property
    def prob_npv_positive_standard_error(self) -> float:
        """Binomial standard error ``sqrt(p (1 - p) / n)`` of that fraction."""
        p = self.prob_npv_positive
        return math.sqrt(p * (1.0 - p) / self.n_samples)

    @property
    def n_irr_undefined(self) -> int:
        """Number of samples for which no IRR exists."""
        return int(np.sum(np.isnan(self.irr_after_tax)))

    def percentiles(
        self, metric: str, q: Sequence[float] = (10.0, 50.0, 90.0)
    ) -> tuple[float, ...]:
        """Percentiles of a sampled metric (NaNs ignored).

        ``metric`` is one of ``npv_after_tax``, ``npv_equity``,
        ``irr_after_tax``, ``lcoe_nominal``, ``lcoe_real``.
        """
        data = getattr(self, metric)
        if np.all(np.isnan(data)):
            return tuple(float("nan") for _ in q)
        return tuple(float(v) for v in np.nanpercentile(data, q))

    def mean(self, metric: str) -> float:
        """Sample mean of a metric (NaNs ignored; NaN if no value is defined)."""
        data = getattr(self, metric)
        data = data[~np.isnan(data)]
        return float(np.mean(data)) if data.size else float("nan")

    def standard_error(self, metric: str) -> float:
        """Standard error of the sample mean, ``s / sqrt(n)``."""
        data = getattr(self, metric)
        data = data[~np.isnan(data)]
        if data.size < 2:
            return float("nan")
        return float(np.std(data, ddof=1) / math.sqrt(data.size))

    def format(self) -> str:
        """Text summary: P10 / P50 / P90 and probability of NPV > 0."""
        rows = [
            ("NPV after-tax, project", "npv_after_tax", "{:>14,.0f}"),
            ("NPV after-tax, equity", "npv_equity", "{:>14,.0f}"),
            ("IRR after-tax, project", "irr_after_tax", "{:>14.2%}"),
            ("LCOE nominal, per MWh", "lcoe_nominal", "{:>14,.2f}"),
            ("LCOE real, per MWh", "lcoe_real", "{:>14,.2f}"),
        ]
        lines = [
            f"Monte Carlo: {self.n_samples} samples, seed {self.seed}, "
            f"{len(self.samples)} uncertain input(s): " + ", ".join(self.samples),
            f"{'metric':<24}{'P10':>14}{'P50':>14}{'P90':>14}{'mean':>14}",
            "-" * 80,
        ]
        for label, metric, fmt in rows:
            p10, p50, p90 = self.percentiles(metric)
            lines.append(
                f"{label:<24}" + fmt.format(p10) + fmt.format(p50) + fmt.format(p90)
                + fmt.format(self.mean(metric))
            )
        lines.append(
            f"P(NPV after-tax > 0) = {self.prob_npv_positive:.1%} "
            f"(standard error {self.prob_npv_positive_standard_error:.1%})"
        )
        if self.n_irr_undefined:
            lines.append(
                f"IRR undefined in {self.n_irr_undefined} sample(s); "
                "IRR percentiles exclude them"
            )
        lines.append("P10 / P90 are the 10th / 90th percentiles of the sampled values.")
        return "\n".join(lines)


def run_monte_carlo(
    inputs: ProjectInputs,
    distributions: Mapping[str, Distribution],
    n_samples: int = 5000,
    seed: int | None = None,
    correlations: Mapping[tuple[str, str], float] | None = None,
) -> MonteCarloResult:
    """Propagate input uncertainty through the cash-flow model.

    Parameters
    ----------
    inputs:
        Base case. Inputs without a distribution stay at their base value.
    distributions:
        ``{input name: Distribution}`` for the uncertain inputs. Names are
        those accepted by :meth:`ProjectInputs.with_parameter`, including
        ``"capital_cost"`` and ``"full_load_hours"``. Whole-year inputs
        cannot be sampled.
    n_samples:
        Number of model evaluations.
    seed:
        Seed for ``numpy.random.default_rng``; a fixed integer makes the run
        reproducible.
    correlations:
        Optional Spearman rank correlations ``{(name_a, name_b): rho_s}``.

    Raises
    ------
    ValueError
        If a sampled value is outside the valid range of an input (for
        example a negative price from an untruncated normal). Truncate or
        change the distribution in that case.
    """
    for name in distributions:
        if name in WHOLE_YEAR_FIELDS:
            raise ValueError(f"{name!r} is a whole-year input and cannot be sampled")
        if name not in ProjectInputs.parameter_names():
            raise ValueError(f"unknown input {name!r}")
        value = inputs.get_parameter(name)
        if isinstance(value, (str, tuple)):
            raise ValueError(f"input {name!r} is not numeric")

    samples = sample_inputs(distributions, n_samples, seed, correlations)
    names = list(samples)

    npv_at = np.empty(n_samples)
    npv_eq = np.empty(n_samples)
    irr_at = np.empty(n_samples)
    lcoe_nom = np.empty(n_samples)
    lcoe_real = np.empty(n_samples)
    for s in range(n_samples):
        case = inputs
        try:
            for name in names:
                case = case.with_parameter(name, float(samples[name][s]))
        except ValueError as exc:
            raise ValueError(
                f"sample {s}: {name} = {samples[name][s]:g} is not a valid input "
                f"({exc}); truncate or change its distribution"
            ) from exc
        res = evaluate(case)
        npv_at[s] = res.npv_after_tax
        npv_eq[s] = res.npv_equity
        irr_at[s] = np.nan if res.irr_after_tax.value is None else res.irr_after_tax.value
        lcoe_nom[s] = res.lcoe_nominal
        lcoe_real[s] = res.lcoe_real

    return MonteCarloResult(
        base=evaluate(inputs),
        samples=samples,
        npv_after_tax=npv_at,
        npv_equity=npv_eq,
        irr_after_tax=irr_at,
        lcoe_nominal=lcoe_nom,
        lcoe_real=lcoe_real,
        seed=seed,
    )
