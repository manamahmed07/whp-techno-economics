"""Closed-form checks of the time-value-of-money primitives."""

from __future__ import annotations

import math

import numpy as np
import pytest

from whpecon import finance


# ---------------------------------------------------------------- CRF ----

@pytest.mark.parametrize("rate", [0.001, 0.03, 0.08, 0.15, 0.5])
@pytest.mark.parametrize("n", [1, 5, 20, 40])
def test_crf_matches_textbook_formula(rate, n):
    expected = rate * (1 + rate) ** n / ((1 + rate) ** n - 1)
    assert finance.capital_recovery_factor(rate, n) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("n", [1, 7, 25])
def test_crf_zero_rate_limit(n):
    assert finance.capital_recovery_factor(0.0, n) == 1.0 / n
    # i -> 0: CRF = 1/n * (1 + (n + 1) i / 2 + O(i^2))
    for i in (1e-6, 1e-9, 1e-12):
        crf = finance.capital_recovery_factor(i, n)
        assert crf == pytest.approx((1.0 / n) * (1.0 + 0.5 * (n + 1) * i), rel=1e-9)
        assert abs(crf - 1.0 / n) <= (n + 1) * i / n


def test_crf_times_annuity_factor_is_one():
    assert finance.capital_recovery_factor(0.06, 12) * finance.present_worth_annuity_factor(
        0.06, 12
    ) == pytest.approx(1.0, rel=1e-14)


def test_crf_rejects_bad_arguments():
    with pytest.raises(ValueError):
        finance.capital_recovery_factor(0.05, 0)
    with pytest.raises(ValueError):
        finance.capital_recovery_factor(-1.0, 10)


# ---------------------------------------------------------------- NPV ----

def test_npv_first_flow_undiscounted():
    assert finance.npv(0.10, [-1000.0, 1100.0]) == pytest.approx(0.0, abs=1e-10)
    assert finance.npv(0.25, [123.0]) == 123.0


def test_npv_of_level_annuity():
    i, n, a, c = 0.09, 17, 321.0, 2500.0
    expected = -c + a * (1 - (1 + i) ** -n) / i
    assert finance.npv(i, [-c] + [a] * n) == pytest.approx(expected, rel=1e-12)


def test_real_rate_fisher():
    assert finance.real_rate(0.08, 0.02) == pytest.approx(1.08 / 1.02 - 1.0, rel=1e-15)
    assert finance.real_rate(0.05, 0.0) == pytest.approx(0.05)


# ---------------------------------------------------------------- IRR ----

def test_irr_two_flows_is_ten_percent():
    res = finance.irr([-1000.0, 1100.0])
    assert res.value == pytest.approx(0.10, abs=1e-12)
    assert res.roots == (res.value,)
    assert not res.multiple_roots
    assert bool(res)


def test_irr_level_annuity_satisfies_annuity_equation():
    c, a, n = 1000.0, 400.0, 3
    res = finance.irr([-c] + [a] * n)
    r = res.value
    assert r is not None
    # C = A * (1 - (1 + r)^-n) / r   <=>   CRF(r, n) = A / C
    assert a * (1 - (1 + r) ** -n) / r == pytest.approx(c, rel=1e-12)
    assert finance.capital_recovery_factor(r, n) == pytest.approx(a / c, rel=1e-12)


@pytest.mark.parametrize("target", [-0.5, -0.05, 0.0, 0.03, 0.12, 0.45, 3.0, 50.0])
def test_irr_recovers_rate_used_to_build_annuity(target):
    n, c = 12, 5.0e6
    a = c * finance.capital_recovery_factor(target, n)
    res = finance.irr([-c] + [a] * n)
    assert res.value == pytest.approx(target, abs=1e-10 * max(1.0, abs(target)))


def test_npv_at_irr_is_zero_for_irregular_flows():
    rng = np.random.default_rng(7)
    for _ in range(25):
        cf = np.concatenate(([-rng.uniform(500, 5000)], rng.uniform(0, 900, size=25)))
        res = finance.irr(cf)
        assert res.value is not None
        assert abs(finance.npv(res.value, cf)) < 1e-9 * np.sum(np.abs(cf))


def test_irr_independent_of_currency_scale():
    cf = np.array([-3.0, 0.4, 0.9, 1.4, 1.1, 0.8])
    assert finance.irr(cf).value == pytest.approx(finance.irr(cf * 1e9).value, rel=1e-12)


@pytest.mark.parametrize(
    "cf, word",
    [
        ([100.0, 50.0, 20.0], "non-negative"),
        ([-100.0, -50.0, 0.0], "non-positive"),
        ([0.0, 0.0, 0.0], "zero"),
        ([-100.0], "at least two"),
    ],
)
def test_irr_without_sign_change_returns_none_with_reason(cf, word):
    res = finance.irr(cf)
    assert res.value is None
    assert word in res.reason
    assert res.roots == ()
    assert not bool(res)


def test_irr_reports_multiple_roots():
    # -100 + 230 x - 132 x^2 = 0 at x = 1/1.1 and x = 1/1.2
    res = finance.irr([-100.0, 230.0, -132.0], guess=0.10)
    assert res.multiple_roots
    assert res.roots == pytest.approx((0.10, 0.20), abs=1e-10)
    assert res.value == pytest.approx(0.10, abs=1e-10)
    assert "not unique" in res.reason
    assert finance.irr([-100.0, 230.0, -132.0], guess=0.19).value == pytest.approx(0.20, abs=1e-10)


def test_irr_sign_change_but_no_root():
    # -100 + 100 x - 100 x^2 has no real root: NPV < 0 for every rate
    res = finance.irr([-100.0, 100.0, -100.0])
    assert res.value is None
    assert "NPV = 0" in res.reason


def test_irr_long_horizon_does_not_overflow():
    n = 400
    a = 1000.0 * finance.capital_recovery_factor(0.04, n)
    assert finance.irr([-1000.0] + [a] * n).value == pytest.approx(0.04, abs=1e-10)


# --------------------------------------------------------------- MIRR ----

def test_mirr_single_terminal_inflow():
    # one outflow C and one inflow F after n years: MIRR = (F/C)^(1/n) - 1
    cf = [-1000.0, 0.0, 0.0, 1728.0]
    assert finance.mirr(cf, 0.05, 0.09) == pytest.approx(0.20, rel=1e-12)


def test_mirr_equals_irr_when_both_rates_equal_irr():
    cf = [-1000.0, 300.0, 420.0, 680.0]
    r = finance.irr(cf).value
    assert finance.mirr(cf, r, r) == pytest.approx(r, rel=1e-10)


def test_mirr_definition():
    cf = np.array([-120.0, 39.0, 30.0, 21.0, 37.0, 46.0, -10.0])
    fr, rr, n = 0.10, 0.12, 6
    fv = sum(c * (1 + rr) ** (n - t) for t, c in enumerate(cf) if c > 0)
    pv = sum(c / (1 + fr) ** t for t, c in enumerate(cf) if c < 0)
    assert finance.mirr(cf, fr, rr) == pytest.approx((fv / -pv) ** (1 / n) - 1, rel=1e-13)


def test_mirr_none_without_both_signs():
    assert finance.mirr([100.0, 50.0], 0.1, 0.1) is None
    assert finance.mirr([-100.0, -50.0], 0.1, 0.1) is None


# ------------------------------------------------------------ payback ----

def test_simple_payback_interpolates_within_year():
    assert finance.simple_payback([-1000.0, 400.0, 400.0, 400.0]) == pytest.approx(2.5, rel=1e-12)


def test_simple_payback_exact_year_and_edge_cases():
    assert finance.simple_payback([-1000.0, 500.0, 500.0, 500.0]) == pytest.approx(2.0)
    assert finance.simple_payback([-1000.0, 100.0, 100.0]) is None
    assert finance.simple_payback([0.0, 100.0]) == 0.0
    assert finance.simple_payback([-300.0, -300.0, 400.0, 400.0]) == pytest.approx(2.5)


def test_simple_payback_level_annuity_is_cost_over_saving():
    assert finance.simple_payback([-7300.0] + [1234.0] * 10) == pytest.approx(7300.0 / 1234.0)


def test_discounted_payback_matches_closed_form():
    # Level annuity A, rate i: the unrecovered balance after m whole years is
    # C - A (1 - (1+i)^-m)/i; within year m+1 the discounted flow
    # A/(1+i)^(m+1) is interpolated linearly. Here the balance is still
    # positive after 3 years (5.26) and is recovered during year 4.
    c, a, i = 1000.0, 400.0, 0.10
    remaining_after_3 = c - a * (1 - (1 + i) ** -3) / i
    assert 0 < remaining_after_3 < a / (1 + i) ** 4
    expected = 3.0 + remaining_after_3 / (a / (1 + i) ** 4)
    assert finance.discounted_payback(i, [-c, a, a, a, a]) == pytest.approx(expected, rel=1e-13)
    # with zero discount rate the two paybacks coincide
    assert finance.discounted_payback(0.0, [-c, a, a, a]) == pytest.approx(2.5)
    # never recovered once discounted: 3 * 400 > 1000 but PV at 25 % is 780.8
    assert finance.simple_payback([-c, a, a, a]) is not None
    assert finance.discounted_payback(0.25, [-c, a, a, a]) is None


def test_discounted_payback_never_shorter_than_simple():
    cf = [-5000.0] + [900.0] * 15
    assert finance.discounted_payback(0.08, cf) > finance.simple_payback(cf)
    assert math.isclose(finance.simple_payback(cf), 5000.0 / 900.0)
