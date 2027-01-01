"""Monte Carlo sampling and propagation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from whpecon import (
    Lognormal,
    Normal,
    Triangular,
    Uniform,
    distribution_from_dict,
    evaluate,
    run_monte_carlo,
    sample_inputs,
)

U = np.array([0.001, 0.05, 0.2, 0.25, 0.5, 0.75, 0.9, 0.999])


# -------------------------------------------- quantile functions vs scipy

def test_triangular_ppf_matches_scipy():
    low, mode, high = 2.0, 3.0, 7.0
    ref = stats.triang(c=(mode - low) / (high - low), loc=low, scale=high - low)
    np.testing.assert_allclose(Triangular(low, mode, high).ppf(U), ref.ppf(U), rtol=1e-12)
    assert Triangular(low, mode, high).mean() == pytest.approx(ref.mean())
    # mode at either end
    np.testing.assert_allclose(Triangular(2.0, 2.0, 7.0).ppf(U),
                               stats.triang(c=0.0, loc=2.0, scale=5.0).ppf(U), rtol=1e-12)
    np.testing.assert_allclose(Triangular(2.0, 7.0, 7.0).ppf(U),
                               stats.triang(c=1.0, loc=2.0, scale=5.0).ppf(U), rtol=1e-12)


def test_uniform_ppf_matches_scipy():
    np.testing.assert_allclose(Uniform(-1.0, 4.0).ppf(U),
                               stats.uniform(loc=-1.0, scale=5.0).ppf(U), rtol=1e-13)
    assert Uniform(-1.0, 4.0).mean() == 1.5


def test_normal_ppf_matches_scipy():
    np.testing.assert_allclose(Normal(10.0, 2.5).ppf(U), stats.norm(10.0, 2.5).ppf(U), rtol=1e-12)
    a, b = (6.0 - 10.0) / 2.5, (11.0 - 10.0) / 2.5
    ref = stats.truncnorm(a, b, loc=10.0, scale=2.5)
    dist = Normal(10.0, 2.5, low=6.0, high=11.0)
    np.testing.assert_allclose(dist.ppf(U), ref.ppf(U), rtol=1e-10)
    assert dist.mean() == pytest.approx(ref.mean(), rel=1e-10)
    one_sided = Normal(10.0, 2.5, low=9.0)
    ref = stats.truncnorm((9.0 - 10.0) / 2.5, np.inf, loc=10.0, scale=2.5)
    np.testing.assert_allclose(one_sided.ppf(U), ref.ppf(U), rtol=1e-10)
    assert one_sided.mean() == pytest.approx(ref.mean(), rel=1e-10)


def test_lognormal_ppf_and_moments_match_scipy():
    mean, sd = 90.0, 20.0
    dist = Lognormal(mean, sd)
    ref = stats.lognorm(s=dist.sigma, scale=math.exp(dist.mu))
    np.testing.assert_allclose(dist.ppf(U), ref.ppf(U), rtol=1e-12)
    # the (mean, sd) parametrisation refers to the variable itself
    assert ref.mean() == pytest.approx(mean, rel=1e-12)
    assert ref.std() == pytest.approx(sd, rel=1e-12)


@pytest.mark.parametrize(
    "dist",
    [Triangular(40.0, 60.0, 110.0), Uniform(3.0, 9.0), Normal(5.0, 1.5),
     Normal(5.0, 1.5, low=4.0, high=9.0), Lognormal(90.0, 25.0)],
)
def test_sample_mean_within_standard_error_of_analytic_mean(dist):
    x = sample_inputs({"x": dist}, 40000, seed=11)["x"]
    se = np.std(x, ddof=1) / math.sqrt(x.size)
    assert abs(x.mean() - dist.mean()) < 3.5 * se


def test_distribution_from_dict():
    assert distribution_from_dict({"dist": "triangular", "low": 1, "mode": 2, "high": 4}) == \
        Triangular(1, 2, 4)
    assert distribution_from_dict({"dist": "Uniform", "low": 1, "high": 4}) == Uniform(1, 4)
    assert distribution_from_dict({"dist": "normal", "mean": 3, "sd": 1, "low": 0}) == \
        Normal(3, 1, low=0)
    assert distribution_from_dict({"dist": "lognormal", "mean": 3, "sd": 1, "_note": "x"}) == \
        Lognormal(3, 1)
    for bad in ({"dist": "beta", "a": 1}, {"dist": "uniform", "low": 1},
                {"dist": "uniform", "low": 1, "high": 2, "mode": 1.5}, {"low": 1, "high": 2}):
        with pytest.raises(ValueError):
            distribution_from_dict(bad)
    with pytest.raises(ValueError):
        Triangular(3.0, 2.0, 4.0)
    with pytest.raises(ValueError):
        Lognormal(-1.0, 1.0)


# --------------------------------------------------------- propagation

def test_reproducible_with_fixed_seed(full_project):
    dists = {
        "capital_cost": Triangular(3.2e6, 3.72e6, 4.8e6),
        "electricity_price_per_mwh": Normal(95.0, 10.0, low=40.0),
        "full_load_hours": Uniform(6500.0, 7800.0),
    }
    a = run_monte_carlo(full_project, dists, n_samples=300, seed=42)
    b = run_monte_carlo(full_project, dists, n_samples=300, seed=42)
    c = run_monte_carlo(full_project, dists, n_samples=300, seed=43)
    for metric in ("npv_after_tax", "npv_equity", "irr_after_tax", "lcoe_nominal", "lcoe_real"):
        np.testing.assert_array_equal(getattr(a, metric), getattr(b, metric))
    for name in dists:
        np.testing.assert_array_equal(a.samples[name], b.samples[name])
    assert not np.array_equal(a.npv_after_tax, c.npv_after_tax)
    assert a.percentiles("npv_after_tax") == b.percentiles("npv_after_tax")
    assert a.prob_npv_positive == b.prob_npv_positive
    # each sampled result equals a direct model evaluation
    for s in (0, 17, 299):
        case = full_project
        for name in dists:
            case = case.with_parameter(name, float(a.samples[name][s]))
        res = evaluate(case)
        assert a.npv_after_tax[s] == res.npv_after_tax
        assert a.lcoe_real[s] == res.lcoe_real
        assert a.irr_after_tax[s] == res.irr_after_tax.value


def test_linear_model_mean_npv_converges_to_npv_at_mean(full_project):
    """NPV is linear in the electricity price (tax losses offset), so
    E[NPV(p)] = NPV(E[p])."""
    dist = Triangular(60.0, 90.0, 150.0)
    mc = run_monte_carlo(full_project, {"electricity_price_per_mwh": dist}, n_samples=4000, seed=3)
    npv_at_mean = evaluate(
        full_project.with_parameter("electricity_price_per_mwh", dist.mean())).npv_after_tax
    se = mc.standard_error("npv_after_tax")
    assert se > 0
    assert abs(mc.mean("npv_after_tax") - npv_at_mean) < 3.0 * se
    # exact statement of linearity: mean of NPVs = NPV at the sample-mean price
    sample_mean_price = float(mc.samples["electricity_price_per_mwh"].mean())
    npv_at_sample_mean = evaluate(
        full_project.with_parameter("electricity_price_per_mwh", sample_mean_price)).npv_after_tax
    assert mc.mean("npv_after_tax") == pytest.approx(npv_at_sample_mean, rel=1e-10)
    # same for capital cost on the pre-tax LCOE, which is linear in C
    dist = Uniform(3.0e6, 4.5e6)
    mc = run_monte_carlo(full_project, {"capital_cost": dist}, n_samples=1000, seed=5)
    lcoe_at_mean = evaluate(full_project.with_parameter("capital_cost", dist.mean())).lcoe_nominal
    assert abs(mc.mean("lcoe_nominal") - lcoe_at_mean) < 3.0 * mc.standard_error("lcoe_nominal")


def test_degenerate_distributions_reproduce_deterministic_result(full_project):
    base = evaluate(full_project)
    dists = {
        "capital_cost": Triangular(full_project.capital_cost, full_project.capital_cost,
                                   full_project.capital_cost),
        "electricity_price_per_mwh": Normal(95.0, 0.0),
        "full_load_hours": Uniform(7200.0, 7200.0),
        "fixed_om_per_kw_year": Lognormal(55.0, 0.0),
    }
    mc = run_monte_carlo(full_project, dists, n_samples=50, seed=9)
    np.testing.assert_allclose(mc.npv_after_tax, base.npv_after_tax, rtol=1e-12)
    np.testing.assert_allclose(mc.npv_equity, base.npv_equity, rtol=1e-12)
    np.testing.assert_allclose(mc.irr_after_tax, base.irr_after_tax.value, rtol=1e-12)
    np.testing.assert_allclose(mc.lcoe_nominal, base.lcoe_nominal, rtol=1e-12)
    np.testing.assert_allclose(mc.lcoe_real, base.lcoe_real, rtol=1e-12)
    p10, p50, p90 = mc.percentiles("npv_after_tax")
    assert p10 == pytest.approx(p50, rel=1e-12) and p90 == pytest.approx(p50, rel=1e-12)
    assert mc.prob_npv_positive == 1.0
    assert mc.base.npv_after_tax == base.npv_after_tax


def test_percentiles_ordering_and_probability(full_project):
    dists = {
        "capital_cost": Triangular(3.0e6, 3.72e6, 6.0e6),
        "electricity_price_per_mwh": Lognormal(70.0, 25.0),
    }
    mc = run_monte_carlo(full_project, dists, n_samples=1500, seed=2)
    for metric in ("npv_after_tax", "npv_equity", "irr_after_tax", "lcoe_nominal", "lcoe_real"):
        p10, p50, p90 = mc.percentiles(metric)
        assert p10 < p50 < p90
    assert mc.prob_npv_positive == np.mean(mc.npv_after_tax > 0)
    assert 0.0 < mc.prob_npv_positive < 1.0
    p = mc.prob_npv_positive
    assert mc.prob_npv_positive_standard_error == pytest.approx(math.sqrt(p * (1 - p) / 1500))
    # NPV > 0 exactly when IRR > discount rate (conventional cash flows)
    defined = ~np.isnan(mc.irr_after_tax)
    np.testing.assert_array_equal(mc.npv_after_tax[defined] > 0,
                                  mc.irr_after_tax[defined] > full_project.discount_rate)
    text = mc.format()
    assert "P10" in text and "P(NPV after-tax > 0)" in text


def test_undefined_irr_is_counted(annuity_project):
    # a price this low gives no positive cash flow, hence no IRR
    mc = run_monte_carlo(annuity_project, {"electricity_price_per_mwh": Uniform(5.0, 9.0)},
                         n_samples=20, seed=0)
    assert mc.n_irr_undefined == 20
    assert all(math.isnan(v) for v in mc.percentiles("irr_after_tax"))
    assert mc.prob_npv_positive == 0.0
    assert "IRR undefined" in mc.format()


# ------------------------------------------------------ rank correlation

@pytest.mark.parametrize("rho_target", [-0.6, 0.3, 0.8])
def test_rank_correlation_is_reproduced(rho_target):
    dists = {"a": Triangular(0.0, 1.0, 10.0), "b": Lognormal(5.0, 4.0), "c": Uniform(0.0, 1.0)}
    n = 20000
    x = sample_inputs(dists, n, seed=123, correlations={("a", "b"): rho_target})
    rho_ab = stats.spearmanr(x["a"], x["b"]).statistic
    rho_ac = stats.spearmanr(x["a"], x["c"]).statistic
    # standard error of a Spearman coefficient is about 1/sqrt(n) = 0.007
    assert rho_ab == pytest.approx(rho_target, abs=0.02)
    assert rho_ac == pytest.approx(0.0, abs=0.025)
    # marginals are unchanged by the copula
    for name, dist in dists.items():
        se = np.std(x[name], ddof=1) / math.sqrt(n)
        assert abs(x[name].mean() - dist.mean()) < 3.5 * se
    ks = stats.kstest(x["b"], stats.lognorm(s=dists["b"].sigma, scale=math.exp(dists["b"].mu)).cdf)
    assert ks.pvalue > 0.001


def test_correlation_changes_output_spread(full_project):
    """Positively correlating two inputs that both raise NPV widens the NPV
    distribution; negative correlation narrows it."""
    dists = {
        "electricity_price_per_mwh": Uniform(70.0, 120.0),
        "full_load_hours": Uniform(6000.0, 8000.0),
    }
    key = ("electricity_price_per_mwh", "full_load_hours")
    pos = run_monte_carlo(full_project, dists, 1500, seed=4, correlations={key: 0.8})
    ind = run_monte_carlo(full_project, dists, 1500, seed=4)
    neg = run_monte_carlo(full_project, dists, 1500, seed=4, correlations={key: -0.8})
    assert np.std(pos.npv_after_tax) > np.std(ind.npv_after_tax) > np.std(neg.npv_after_tax)


def test_invalid_correlation_specifications():
    dists = {"a": Uniform(0, 1), "b": Uniform(0, 1), "c": Uniform(0, 1)}
    with pytest.raises(ValueError, match="uncertain inputs"):
        sample_inputs(dists, 10, seed=0, correlations={("a", "z"): 0.5})
    with pytest.raises(ValueError, match="between -1 and 1"):
        sample_inputs(dists, 10, seed=0, correlations={("a", "b"): 1.0})
    with pytest.raises(ValueError, match="positive-definite"):
        sample_inputs(dists, 10, seed=0, correlations={
            ("a", "b"): 0.95, ("b", "c"): 0.95, ("a", "c"): -0.95})


# ----------------------------------------------------------- input errors

def test_monte_carlo_input_errors(annuity_project):
    with pytest.raises(ValueError, match="whole-year"):
        run_monte_carlo(annuity_project, {"project_life_years": Uniform(10, 20)}, 10, seed=0)
    with pytest.raises(ValueError, match="unknown input"):
        run_monte_carlo(annuity_project, {"price": Uniform(10, 20)}, 10, seed=0)
    with pytest.raises(ValueError, match="not numeric"):
        run_monte_carlo(annuity_project, {"depreciation": Uniform(0, 1)}, 10, seed=0)
    with pytest.raises(ValueError, match="truncate"):
        run_monte_carlo(annuity_project, {"capacity_factor": Uniform(0.9, 1.3)}, 200, seed=0)
    with pytest.raises(ValueError):
        sample_inputs({"x": Uniform(0, 1)}, 0)
