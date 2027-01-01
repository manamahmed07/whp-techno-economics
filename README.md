# whp-techno-economics

Investment appraisal for waste-heat-to-power (WHP) projects: organic Rankine
cycle, Kalina cycle and steam bottoming plants.

The package (`whpecon`) takes the result of a technical design (net
electric output in kW and the hours per year it runs) together with cost,
price, tax and financing inputs, and produces an annual cash-flow table,
NPV, IRR, MIRR, simple and discounted payback, levelised cost of
electricity (LCOE), benefit-cost ratio, a one-at-a-time sensitivity table, a
break-even solver and a seeded Monte Carlo analysis.

It is meant for the screening stage: an energy engineer at an industrial
site who has a heat-recovery concept and needs to decide whether it
justifies a detailed study. It does not model the thermodynamic cycle; net
power and operating hours are inputs.

The package contains no cost, price, tax or incentive data. Every such
number must be supplied by the user. All numbers in `examples/basic_appraisal.py`
and `examples/hypothetical_orc_project.json` are hypothetical placeholders.
The only inputs taken from published sources are those in the section
[Test with real data](#test-with-real-data).

## Install

Requires Python 3.10 or later, NumPy and SciPy.

```
git clone https://github.com/manamahmed07/whp-techno-economics.git
cd whp-techno-economics
pip install -e .            # library and the whp-econ command
pip install -e .[dev]       # adds pytest
pip install -e .[plot]      # adds matplotlib for the example figures
```

## Quick start

All input values below are hypothetical and chosen only to show the
interface.

```python
from whpecon import ProjectInputs, evaluate, break_even, run_monte_carlo, Triangular, Normal

# Hypothetical inputs for illustration only -- replace every value.
p = ProjectInputs(
    net_capacity_kw=1000.0,
    installed_cost_per_kw=3000.0,
    fixed_om_per_kw_year=60.0,
    variable_om_per_mwh=5.0,
    capacity_factor=0.85,
    project_life_years=20,
    electricity_price_per_mwh=90.0,
    discount_rate=0.08,
    income_tax_rate=0.25,
    depreciation="macrs5",
)
r = evaluate(p)
print(f"NPV after tax      {r.npv_after_tax:,.0f}")
print(f"IRR after tax      {r.irr_after_tax.value:.2%}")
print(f"Simple payback     {r.simple_payback_years:.2f} yr")
print(f"Discounted payback {r.discounted_payback_years:.2f} yr")
print(f"LCOE (pre-tax)     {r.lcoe_nominal:.2f} per MWh")
print(f"LCOE (after-tax)   {r.lcoe_after_tax_nominal:.2f} per MWh")

be = break_even(p, "electricity_price_per_mwh")
print(f"Break-even price   {be.value:.2f} per MWh")

mc = run_monte_carlo(
    p,
    {"capital_cost": Triangular(2.6e6, 3.0e6, 3.9e6),
     "electricity_price_per_mwh": Normal(90.0, 12.0, low=40.0)},
    n_samples=5000, seed=1,
)
p10, p50, p90 = mc.percentiles("npv_after_tax")
print(f"NPV P10/P50/P90    {p10:,.0f} / {p50:,.0f} / {p90:,.0f}")
print(f"P(NPV > 0)         {mc.prob_npv_positive:.1%}")
```

Output of that script:

```
NPV after tax      1,827,180
IRR after tax      16.38%
Simple payback     5.31 yr
Discounted payback 7.67 yr
LCOE (pre-tax)     54.09 per MWh
LCOE (after-tax)   56.68 per MWh
Break-even price   56.68 per MWh
NPV P10/P50/P90    805,152 / 1,715,688 / 2,606,699
P(NPV > 0)         99.3%
```

### Command line

```
whp-econ examples/hypothetical_orc_project.json --monte-carlo 5000 --seed 1 --no-formula
```

(`python -m whpecon ...` is equivalent.) Output, from the hypothetical
example file:

```
HYPOTHETICAL EXAMPLE - 1 MW organic Rankine cycle on an industrial exhaust stream. Every cost, price, rate, tax and incentive value in this file is an illustrative placeholder, not a market or statutory value. Replace all of them with site-specific data before drawing any conclusion.

Project: Hypothetical 1 MW ORC (illustrative inputs)
Inputs
  Net capacity                                1,000.0 kW
  Equivalent full-load hours                  7,446 h/yr (capacity factor 0.850)
  First-year net energy                       7,446.0 MWh
  Capital cost                                3,000,000 (3,000 per kW)
  Construction / operating life               1 yr / 20 yr
  Discount rate nominal / real                8.00% / 5.88%
  Income tax rate                             25.0% (losses: offset)
  Depreciation                                macrs5, basis 2,850,000
  Investment incentive                        10.0% of capital cost
  Debt                                        50% of capital cost at 6.00% over 10 yr, payment 203,802/yr
Results
  NPV pre-tax, project                        3,671,804
  NPV after-tax, project                      2,651,367
  NPV after-tax, equity                       2,883,194
  IRR pre-tax, project                        22.16%
  IRR after-tax, project (nominal)            19.79%
  IRR after-tax, project (real)               17.44%
  IRR after-tax, equity                       31.07%
  MIRR after-tax, project                     11.47%
  Simple payback (after-tax, from t = 0)      4.58 yr
  Discounted payback (after-tax, from t = 0)  6.18 yr
  LCOE pre-tax, nominal                       53.82 per MWh
  LCOE pre-tax, real                          45.77 per MWh
  LCOE after-tax, nominal                     55.76 per MWh
  LCOE after-tax, real                        47.42 per MWh
  Benefit-cost ratio (pre-tax)                1.893
  Capital recovery factor nominal / real      0.10185 / 0.08635 per yr

Monte Carlo: 5000 samples, seed 1, 5 uncertain input(s): capital_cost, electricity_price_per_mwh, capacity_factor, fixed_om_per_kw_year, electricity_price_escalation
metric                             P10           P50           P90          mean
--------------------------------------------------------------------------------
NPV after-tax, project       1,262,367     2,302,967     3,456,132     2,337,237
NPV after-tax, equity        1,508,271     2,547,631     3,689,119     2,581,790
IRR after-tax, project          13.74%        17.99%        22.25%        18.03%
LCOE nominal, per MWh            52.46         58.09         64.90         58.47
LCOE real, per MWh               44.61         49.40         55.19         49.72
P(NPV after-tax > 0) = 99.8% (standard error 0.1%)
P10 / P90 are the 10th / 90th percentiles of the sampled values.
```

Other options: `--tornado PCT` (sensitivity table), `--break-even INPUT`
(repeatable), `--cash-flow` (annual table), `--csv PATH` (full table to
CSV). Without `--no-formula` the LCOE definitions are printed under the
summary.

The project file has a `project` object with the `ProjectInputs` fields, an
optional `uncertainty` object (`{"dist": "triangular" | "uniform" | "normal"
| "lognormal", ...}` per input) and an optional `correlations` list of
`[input_a, input_b, spearman_rho]`. Keys starting with `_` are ignored and
can hold comments.

### Examples

| Script | Content |
|---|---|
| `examples/basic_appraisal.py` | Hypothetical project: summary, cash-flow table, tornado table, three break-even values, Monte Carlo; writes three figures to `examples/output/` if matplotlib is installed |
| `examples/real_case.py` | Published U.S. cost and price data; see [Test with real data](#test-with-real-data) |

## Conventions

* Annual time step, index `t = 0, 1, ..., c+n-1`. Cash flows occur at year
  end and `t = 0` is not discounted.
* Construction takes `c` whole years (`construction_years >= 1`). Capital is
  paid at `t = 0 .. c-1` in equal instalments or according to
  `capex_schedule`. Operating years `k = 1 .. n` fall at `t = c .. c+n-1`.
  With `c = 1` the capital is paid at `t = 0` and the first operating cash
  flow arrives at `t = 1`.
* Prices and O&M costs are entered in base-year (`t = 0`) money and are
  escalated as `base * (1 + escalation)^t`. Escalation rates are nominal.
  The capital cost is the as-spent total and is not escalated.
* The discount rate is nominal. Inflation is used only to convert nominal
  to real quantities.
* Energy is in MWh, capacity in kW, prices in currency per MWh. Any
  currency can be used as long as it is used consistently.
* Rates are decimal fractions per year.

## Formulas

Symbols: `C` capital cost, `P` net capacity [kW], `h` equivalent full-load
hours per year (`8760 * capacity factor`), `d` degradation rate, `i` nominal
discount rate, `g` inflation, `T` income tax rate, `n` operating life, `c`
construction years, `k = t - c + 1` operating year.

### Time value of money (`whpecon.finance`)

```
Capital recovery factor   CRF(i, n) = i (1 + i)^n / ((1 + i)^n - 1),   CRF(0, n) = 1/n
Present-worth factor      PWF(i, n) = (1 - (1 + i)^-n) / i = 1 / CRF(i, n)
Net present value         NPV = sum_{t=0..N} CF_t / (1 + i)^t
Real rate                 i_r = (1 + i) / (1 + g) - 1
Internal rate of return   r such that sum_t CF_t / (1 + r)^t = 0
Modified IRR              MIRR = ( sum_t CF+_t (1 + i)^(N - t) / -sum_t CF-_t / (1 + i)^t )^(1/N) - 1
Simple payback            (t - 1) + (-cum_{t-1}) / CF_t,  t = first year with cum_t >= 0,  cum_t = sum_{s<=t} CF_s
Discounted payback        the same, applied to CF_t / (1 + i)^t
```

`CF+` and `CF-` are the positive and negative cash flows; in the MIRR both
the finance rate and the reinvestment rate are the discount rate.

IRR method: NPV is evaluated on a logarithmic grid of discount factors
`x = 1/(1 + r)` covering `r` from -99 % to about 1e6; each sign change is
refined with Brent's method (`scipy.optimize.brentq`). If the cash flows
never change sign the result is `None` with a reason. If several roots exist
all are reported, the one nearest the discount rate is returned and the
result is flagged as not unique.

Payback is measured from `t = 0` and uses after-tax project cash flows.
`ProjectResults.simple_payback_from_start_of_operation` subtracts `c - 1`.

### Cash flows (`whpecon.model`)

```
Energy [MWh]        E_t = P h / 1000 * (1 - d)^(k - 1)                        (0 during construction)
Revenue             R_t = (1 - x) E_t p_el (1 + e_el)^t                       avoided purchases
                        + x E_t p_ex (1 + e_ex)^t                             export, x = export fraction
                        + E_t EF p_CO2 (1 + e_CO2)^t                          avoided emissions (optional)
O&M                 OM_t = (f_om P + v_om E_t) (1 + e_om)^t
Salvage             S = salvage_fraction * C  in the last year
Incentive           I = incentive_fraction * C  at t = c, or pro rata with the capital instalments
Pre-tax cash flow   CF_pre_t = -Capex_t + I_t + R_t - OM_t + S_t

Depreciable basis   B = C (1 - b * incentive_fraction)
Depreciation        Dep_t = B * fraction_k        straight line: 1/m for m years;
                                                  "macrs5": 0.20, 0.32, 0.192, 0.1152, 0.1152, 0.0576;
                                                  or a user list summing to 1
Disposal gain       G = S - (B - sum_t Dep_t)     in the last year
Taxable income      TI_t = R_t - OM_t - Dep_t + G_t
Income tax          Tax_t = T * TI_t              ("offset": a loss reduces tax on other income)
                    or losses carried forward against later project income ("carryforward")
After-tax cash flow CF_at_t = CF_pre_t - Tax_t
```

The incentive is a cash inflow that is not itself taxed. If the depreciation
schedule is longer than the operating life, the undepreciated balance is
deducted through the disposal gain, so total deductions always equal the
basis.

### Debt and equity

```
Principal           D = debt_fraction * C, drawn pro rata with the capital instalments
During construction interest only: Int_t = r_d * Balance_{t-1}
Level payment       PMT = D * CRF(r_d, term), paid at t = c .. c + term - 1
                    Int_t = r_d * Balance_{t-1},  Principal_t = PMT - Int_t,  Balance_t = Balance_{t-1} - Principal_t
Equity, pre-tax     EQ_pre_t = CF_pre_t + Draw_t - Int_t - Principal_t
Equity, after-tax   EQ_at_t = EQ_pre_t - Tax(TI_t - Int_t)
Reconciliation      EQ_pre_t + Lender_t = CF_pre_t,           Lender_t = -Draw_t + Int_t + Principal_t
                    EQ_at_t + Lender_t - T * Int_t = CF_at_t  (offset treatment)
```

Project NPV and IRR use the unlevered cash flows `CF_pre` and `CF_at` and
the discount rate `i`. Equity NPV uses `EQ_at` and `equity_discount_rate`
(default `i`). Because the interest tax shield is not in the unlevered cash
flow, a weighted average cost of capital used as `i` should be the after-tax
one.

### Levelised cost and benefit-cost ratio

```
LCOE_nominal = PV_i[Capex - I + OM - S] / sum_t E_t / (1 + i)^t
LCOE_real    = PV_i[Capex - I + OM - S] / sum_t E_t / (1 + i_r)^t

LCOE_after_tax = -NPV_i[ -Capex + I - OM + S - T (-OM - Dep + G) ] / ( (1 - T) sum_t E_t / (1 + d)^t )
                 d = i for the nominal value, d = i_r for the real value

BCR = PV_i[R + I + max(S, 0)] / PV_i[Capex + OM + max(-S, 0)]
```

`PV_i` is present value at the nominal discount rate. `LCOE_nominal` is the
price, constant in money of the day, at which discounted revenue equals
discounted cost. `LCOE_real` is the corresponding price that is constant in
base-year money, i.e. rises with inflation; dividing by energy discounted at
the real rate is what makes it so. The after-tax LCOE is the price at which
after-tax NPV is zero when losses are used in the year they arise (Short,
Packey and Holt 1995). Carbon revenue is not netted off any LCOE.

For a project with no tax, escalation, degradation, salvage or incentive and
`c = 1`, these reduce to

```
NPV  = -C + A * PWF(i, n),          A = E (p_el - v_om) - f_om P
LCOE = (C * CRF(i, n) + f_om P) / E + v_om
```

### Sensitivity and break-even (`whpecon.sensitivity`)

`tornado(inputs, parameters, variation)` sets each selected input in turn to
`v (1 - x)` and `v (1 + x)` with all others at base, re-runs the model and
tabulates NPV and LCOE, sorted by NPV swing. The change is relative to the
input's own value (a rate of 8 % varied by 10 % becomes 7.2 % and 8.8 %).
Values are clipped to their valid range, whole-year inputs are rounded, and
the table shows the values actually used. Inputs whose base value is zero
are skipped and listed.

`break_even(inputs, parameter, metric="npv_after_tax", target=0)` solves
`metric(parameter = v) = target` with Brent's method. Without explicit
bounds it scans 0 to 100 times the base value for a sign change. It returns
`value=None` and a reason if there is none.

### Monte Carlo (`whpecon.montecarlo`)

Inputs are sampled by inverse transform from `numpy.random.default_rng(seed)`:

```
Uniform(a, b)          x = a + u (b - a)
Triangular(a, m, b)    x = a + sqrt(u (b - a)(m - a))            if u < (m - a)/(b - a)
                       x = b - sqrt((1 - u)(b - a)(b - m))       otherwise
Normal(mu, sd)         x = mu + sd * Phi^-1(u)
 truncated to [lo, hi] x = mu + sd * Phi^-1( Phi(a) + u (Phi(b) - Phi(a)) ),  a = (lo - mu)/sd, b = (hi - mu)/sd
Lognormal(mean, sd)    x = exp(m + s * Phi^-1(u)),  s^2 = ln(1 + sd^2/mean^2),  m = ln(mean) - s^2/2
```

`mean` and `sd` of the lognormal are those of the variable itself.

Rank correlation is optional and uses a Gaussian copula: the uniforms are
mapped to standard normals, multiplied by the Cholesky factor of a
correlation matrix and mapped back to uniforms, which leaves each marginal
distribution unchanged. A requested Spearman coefficient `rho_s` is
converted to the copula's Pearson coefficient with
`rho = 2 sin(pi rho_s / 6)`, the exact relation for a bivariate normal
(Kruskal 1958). A set of correlations that is not positive definite is
rejected.

Each sample is a full run of the deterministic model. Reported: P10, P50,
P90 and mean of after-tax project NPV, equity NPV, after-tax IRR and
nominal and real LCOE, and the fraction of samples with NPV > 0 with its
binomial standard error `sqrt(p (1 - p) / N)`. P10 is the 10th percentile of
the sampled values (10 % of samples are lower), not an exceedance
probability. Samples with no IRR are counted and excluded from the IRR
percentiles.

## Inputs

`ProjectInputs` is a frozen, keyword-only dataclass. Three inputs are
required and have no default: `net_capacity_kw`, `electricity_price_per_mwh`,
`discount_rate`; in addition exactly one of `installed_cost_per_kw` /
`total_installed_cost` and exactly one of `capacity_factor` /
`operating_hours`. Everything else defaults to a neutral value.

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `net_capacity_kw` | kW | required | Net electric capacity |
| `installed_cost_per_kw` or `total_installed_cost` | currency/kW or currency | one required | Capital cost |
| `fixed_om_per_kw_year` | currency/kW-yr | 0 | Fixed O&M, base-year money |
| `variable_om_per_mwh` | currency/MWh | 0 | Variable O&M, base-year money |
| `capacity_factor` or `operating_hours` | - or h/yr | one required | Annual utilisation |
| `degradation_rate` | 1/yr | 0 | Loss of output per operating year |
| `construction_years`, `capex_schedule` | yr, fractions | 1, equal instalments | Construction period and spending profile |
| `project_life_years` | yr | 20 | Operating life |
| `electricity_price_per_mwh` | currency/MWh | required | Price of displaced purchases |
| `electricity_price_escalation`, `om_escalation` | 1/yr | 0 | Nominal escalation |
| `export_fraction`, `export_price_per_mwh`, `export_price_escalation` | -, currency/MWh, 1/yr | 0, none, same as purchase price | Exported share and its price |
| `discount_rate`, `equity_discount_rate` | 1/yr | required, same as `discount_rate` | Nominal discount rates |
| `inflation_rate` | 1/yr | 0 | General inflation |
| `income_tax_rate`, `tax_loss_treatment` | -, text | 0, `"offset"` | Tax rate and loss treatment |
| `depreciation`, `depreciation_years` | text or list, yr | `"straight_line"`, project life | Depreciation schedule |
| `incentive_fraction`, `incentive_basis_reduction`, `incentive_timing` | -, -, text | 0, 0, `"first_operating_year"` | Investment incentive |
| `debt_fraction`, `debt_interest_rate`, `debt_term_years` | -, 1/yr, yr | 0, 0, 0 | Debt |
| `salvage_fraction` | - | 0 | Salvage (negative: decommissioning cost) |
| `carbon_price_per_tonne`, `carbon_price_escalation`, `emission_factor_t_per_mwh` | currency/tCO2, 1/yr, tCO2/MWh | 0 | Value of avoided emissions |

`"macrs5"` is the 5-year, half-year-convention table of IRS Publication 946.
It is shipped as a named schedule, not as a statement about which schedule,
tax rate or incentive applies to a given project; that depends on the
jurisdiction, the year and the taxpayer.

## Validation

`python -m pytest` runs 172 tests (20 to 30 s on the development machine). The closed forms and the
tests that check them:

| Closed form or property | Test | Tolerance |
|---|---|---|
| `CRF = i(1+i)^n / ((1+i)^n - 1)`; `CRF -> 1/n` as `i -> 0` with first-order term `(n+1) i / (2n)` | `test_finance.py::test_crf_matches_textbook_formula`, `test_crf_zero_rate_limit` | 1e-12, 1e-9 relative |
| Constant annuity, no tax: `NPV = -C + A (1 - (1+i)^-n)/i` | `test_model.py::test_annuity_npv_closed_form` | 1e-9 relative |
| Constant annuity, no tax: `LCOE = (C CRF + fixed O&M)/E + variable O&M` | `test_model.py::test_annuity_lcoe_closed_form` | 1e-9 relative |
| IRR of `[-1000, 1100]` is 10 % | `test_finance.py::test_irr_two_flows_is_ten_percent` | 1e-12 absolute |
| Level annuity: `C = A (1 - (1+r)^-n)/r` at the returned IRR; rates from -50 % to 5000 % recovered | `test_irr_level_annuity_satisfies_annuity_equation`, `test_irr_recovers_rate_used_to_build_annuity` | 1e-12, 1e-10 |
| NPV at the returned IRR is zero (25 random cash-flow vectors) | `test_npv_at_irr_is_zero_for_irregular_flows` | 1e-9 of the sum of absolute cash flows |
| No sign change, all-zero and no-real-root cases return `None` with a reason; two-root case `[-100, 230, -132]` returns 10 % and 20 % | `test_irr_without_sign_change_returns_none_with_reason`, `test_irr_sign_change_but_no_root`, `test_irr_reports_multiple_roots` | exact, 1e-10 |
| MIRR of `[-C, 0, 0, F]` is `(F/C)^(1/3) - 1`; MIRR equals IRR when both rates equal the IRR | `test_mirr_single_terminal_inflow`, `test_mirr_equals_irr_when_both_rates_equal_irr` | 1e-12, 1e-10 |
| Payback of -1000 followed by 400 per year is 2.5 years; discounted payback against the annuity closed form | `test_simple_payback_interpolates_within_year`, `test_discounted_payback_matches_closed_form` | 1e-12 |
| Escalating, degrading flows equal the geometric-series sums | `test_model.py::test_escalation_and_degradation_geometric_series` | 1e-9 relative |
| A nominal analysis with everything escalating at inflation equals a constant-money analysis at the real rate (NPV, real LCOE, real IRR) | `test_real_and_nominal_analyses_agree` | 1e-9 relative |
| MACRS 5-year fractions sum to 1; total depreciation equals the depreciable basis for every schedule type | `test_macrs_fractions_sum_to_one`, `test_total_depreciation_equals_basis` | 1e-12 |
| Zero tax: after-tax cash flows, NPV, IRR and LCOE equal the pre-tax ones | `test_zero_tax_after_tax_equals_pretax` | exact, 1e-12 |
| Straight-line after-tax NPV `-C + (1-T) A PWF(i,n) + T (C/m) PWF(i,m)` and after-tax LCOE `[C - T PV(Dep) + (1-T) PV(OM)] / ((1-T) PV(E))` | `test_after_tax_npv_closed_form_straight_line` | 1e-9 relative |
| After-tax NPV is zero at a price equal to the after-tax LCOE (nominal with a flat price, real with a price escalating at inflation) | `test_after_tax_lcoe_is_the_zero_npv_price` | 1e-9 of capital cost |
| Loss carry-forward: same total tax as the offset treatment, paid later | `test_loss_carryforward` | 1e-12 |
| Incentive, basis reduction and salvage change NPV by their closed-form present values | `test_incentive_and_salvage_closed_form` | 1e-9 relative |
| Two-year construction: capital at `t = 0, 1`, annuity delayed one year | `test_construction_delay_closed_form` | 1e-9 relative |
| Level debt payment equals `principal * CRF(rate, term)`; balance reaches zero at term; balance follows `D(1+r)^k - PMT((1+r)^k - 1)/r` | `test_debt_level_payment_is_principal_times_crf`, `test_debt_amortisation_closed_form_balance` | 1e-12, 1e-9 |
| Equity plus lender cash flows equal project cash flows (pre-tax exactly; after-tax less the interest tax shield); lender IRR equals the loan rate | `test_equity_plus_debt_reconciles_to_project` | 1e-12 of capital cost, 1e-10 |
| With no tax and a loan rate equal to the discount rate, equity NPV equals project NPV | `test_equity_npv_equals_project_npv_when_debt_costs_the_discount_rate` | 1e-9 relative |
| Break-even value gives NPV = 0 for six different inputs; break-even price equals the LCOE; break-even capital cost equals `A PWF`; break-even discount rate equals the IRR | `test_sensitivity.py::test_break_even_*` | 1e-8 of capital cost, 1e-9 relative |
| Tornado rows equal direct re-evaluation; a linear input gives symmetric deviations `+/- x p E PWF` | `test_tornado_rows_match_direct_evaluation`, `test_tornado_linear_input_is_symmetric` | 1e-12, 1e-9 |
| Quantile functions equal `scipy.stats` (`triang`, `uniform`, `norm`, `truncnorm`, `lognorm`) | `test_montecarlo.py::test_*_ppf_matches_scipy` | 1e-10 or tighter |
| Monte Carlo is reproducible with a fixed seed and each sample equals a direct model run | `test_reproducible_with_fixed_seed` | exact |
| Model linear in one uncertain input: sample mean NPV is within 3 standard errors of NPV at the input mean, and equals NPV at the sample-mean input | `test_linear_model_mean_npv_converges_to_npv_at_mean` | 3 SE; 1e-10 relative |
| Zero-width distributions reproduce the deterministic result | `test_degenerate_distributions_reproduce_deterministic_result` | 1e-12 relative |
| Requested Spearman correlation (-0.6, 0.3, 0.8) is reproduced with 20,000 samples and the marginals are unchanged | `test_rank_correlation_is_reproduced` | 0.02 absolute (standard error about 0.007) |

`tests/test_real_data.py` is described in the next section.

## Test with real data

`examples/real_case.py` and `tests/test_real_data.py` run the model on
figures published by U.S. government agencies. The values were retrieved on
2026-12-31, transcribed into `data/*.csv`, and are cited number by number in
[`data/SOURCES.md`](data/SOURCES.md). The test and the example read only the
committed files and need no network access.

Sources:

* U.S. EPA Combined Heat and Power Partnership, *Waste Heat to Power
  Systems*, editions of April 2022 and May 2012: Table 1 (installed cost,
  amortized capital, O&M and total power cost ranges) and the stated basis
  of the cost of power: capital amortized over 10 years at a 15 % cost of
  capital and 7,500 operating hours per year.
* U.S. DOE, *Combined Heat and Power Technology Fact Sheet Series: Waste
  Heat to Power*, DOE/EE-2347, April 2021: Table 4 (installed cost and O&M
  cost for steam and organic Rankine cycles in five size classes).
* U.S. EIA, *Electric Power Annual* with data for 2025, Table 2.10: average
  industrial retail electricity price by state, 2025.

The input files `examples/real_inputs_*.json` contain only values from these
sources, each annotated under `_sources`, plus the plant capacity, which is
marked as an assumption under `_assumptions`. All other inputs (tax,
incentive, escalation, inflation, degradation, debt, salvage, fixed O&M) are
left at zero. No source was retrieved for them, and leaving them at zero
makes the case a pre-tax, constant-money calculation on the same basis as
the EPA estimate.

### Reproducing the EPA cost of power

EPA describes Table 1 as a first-cut estimate of the cost of producing power
and states its basis. On that basis the cost of power is
`installed cost * CRF(15 %, 10 yr) / 7,500 h + O&M`, with
`CRF = 0.199252`. Output of `python examples/real_case.py`, part 1:

```
1. EPA 'Waste Heat to Power Systems', Table 1: published vs recomputed ($/kWh)
   recomputed = installed cost x CRF(cost of capital, years) / hours [+ O&M]
   edition  column end     $/kW    O&M          amortized capital           total power cost
                                          publ.    model     diff    publ.    model     diff
   2012-05  all    low    2,000  0.005    0.055   0.0531    -3.4%    0.060   0.0581    -3.1%
   2012-05  all    high   4,000  0.020    0.125   0.1063   -15.0%    0.125   0.1263    +1.0%
   2022-04  ORC    low    1,900  0.009    0.055   0.0505    -8.2%    0.060   0.0595    -0.9%
   2022-04  ORC    high   4,500  0.018    0.125   0.1196    -4.4%    0.125   0.1376   +10.0%
   CRF(15 %, 10 yr) = 0.199252 per year
```

What agrees and what does not:

* 2012 edition, total power cost: the model gives 0.058 to 0.126 $/kWh
  against the published 0.060 to 0.125 $/kWh, a difference of -3.1 % and
  +1.0 %. That is within what rounding the published figures to half a cent
  would produce.
* 2012 edition, amortized capital: the low end agrees to -3.4 %. The high
  end does not: $4,000/kW on the stated basis is 0.106 $/kWh, not
  0.125 $/kWh. The published table is not additive at its upper end (0.125
  amortized capital plus 0.020 O&M is more than the 0.125 total), and
  0.125 $/kWh of amortized capital would correspond to about $4,700/kW on
  the stated basis, outside the published cost range. The model reproduces
  the published total but not the published amortized-capital upper bound,
  and the source does not contain enough information to say why.
* 2022 edition: the installed-cost and O&M ranges were changed to the DOE
  2021 values ($1,900 to $4,500/kW and 0.009 to 0.018 $/kWh for ORC), but
  the amortized-capital and total-power-cost rows are the same numbers as in
  the 2012 edition. On the 2022 inputs and the stated basis the model gives
  a total of 0.060 to 0.138 $/kWh. The low end agrees with the published
  figure (-0.9 %); the high end is 10 % above it. The published 2022 upper
  bound is therefore not what the stated basis gives for the published 2022
  inputs.
* An amortization convention with more frequent payments does not explain
  the differences: monthly payments at 15 %/12 over 120 months give an
  annual factor of 0.1936, which lowers the amortized capital further.

No input was changed to improve the agreement. The test
`test_epa_table1_cost_of_power` checks that the model equals the hand
formula to 1e-12 and records the eight differences above to 0.1 percentage
point; `test_epa_2022_edition_reprints_the_2012_cost_of_power` checks the
observation about the two editions; and
`test_two_sources_agree_on_cost_ranges` checks that the EPA 2022 ranges are
exactly the extremes of the DOE 2021 size classes.

### Levelised cost by size class

DOE Table 4 costs on the EPA basis (part 2 of the example output). DOE does
not publish a cost of power, so there is nothing to compare these with.

```
2. DOE 2021 Table 4 costs on the EPA basis (10 yr, 15 %, 7,500 h/yr)
   technology size class     $/kW  O&M $/kWh  capital $/kWh  LCOE $/kWh
   SRC        50-500 kW     3,000      0.013         0.0797      0.0927
   SRC        500-1000 kW   2,500      0.009         0.0664      0.0754
   SRC        1-5 MW        1,800      0.008         0.0478      0.0558
   SRC        5-20 MW       1,500      0.006         0.0399      0.0459
   SRC        >20 MW        1,200      0.005         0.0319      0.0369
   ORC        50-500 kW     4,500      0.018         0.1196      0.1376
   ORC        500-1000 kW   4,000      0.014         0.1063      0.1203
   ORC        1-5 MW        3,000      0.012         0.0797      0.0917
   ORC        5-20 MW       2,500      0.011         0.0664      0.0774
   ORC        >20 MW        1,900      0.009         0.0505      0.0595
```

### Appraisal against 2025 industrial electricity prices

The 1-5 MW ORC class ($3,000/kW, 0.012 $/kWh) with a 2,000 kW plant
(assumed; only NPV depends on it), 7,500 h/yr, a 10-year horizon and a 15 %
discount rate, against the EIA average industrial price for 2025 (part 3 of
the example output):

```
   LCOE = 91.70 $/MWh for every row (it does not depend on the price)
   area           price $/MWh        NPV $     IRR payback yr disc. payback break-even $/kW
   U.S. Total            85.1     -496,920   12.8%       5.47       > 10 yr           2,752
   California           209.6    8,875,630   48.4%       2.02          2.61           7,438
   Indiana               86.6     -383,998   13.3%       5.36       > 10 yr           2,808
   Louisiana             61.8   -2,250,980    4.2%       8.03       > 10 yr           1,875
   Ohio                  83.9     -587,258   12.4%       5.56       > 10 yr           2,706
   Pennsylvania          93.4      127,916   15.6%       4.91          9.58           3,064
   Texas                 63.5   -2,123,001    4.9%       7.77       > 10 yr           1,938
   Break-even electricity price (NPV = 0): 91.70 $/MWh
```

"Break-even $/kW" is the installed cost at which NPV is zero at that price.

Reading of the result: with these published costs and EPA's 15 %, 10-year
basis, the levelised cost (91.7 $/MWh) is above the 2025 U.S. average
industrial price (85.1 $/MWh). The project returns 12.8 % over ten years and
pays back in 5.5 years undiscounted, but does not meet a 15 % hurdle. It
does in the two areas of the seven where the average industrial price
exceeds 91.7 $/MWh. This is in line with the qualitative statement in the
EPA fact sheet that "ORC systems can be economical in areas with high
electricity prices or WHP incentives". The sources give no payback or rate
of return, so those results cannot be compared with a published value.

Limits of this case, all of which matter for a real decision:

* The EIA figure is average revenue per kWh sold to industrial customers. It
  includes demand and fixed charges and is not the marginal rate that
  on-site generation displaces at a given plant, which can be lower or
  higher.
* Costs are as published in 2021 and prices are for 2025. Nothing was
  adjusted for inflation, and the DOE fact sheet does not state a dollar
  year.
* The DOE costs are typical values by size class that DOE says may vary
  significantly with site conditions. They are not a quotation.
* The 10-year horizon is EPA's amortization period, not an equipment life.
  A longer operating life raises NPV and IRR.
* Tax, depreciation, incentives, escalation, degradation and debt are all
  zero here because no sourced values were retrieved for them. The EPA fact
  sheet mentions a federal investment tax credit for WHP; it is not applied,
  and this package makes no statement about which incentives are in force.
* This is a generic screening case. It is not an appraisal of any actual
  site or project.

## Limitations

* No thermodynamic or equipment model. Net capacity, operating hours and
  degradation are inputs; their uncertainty must be supplied by the user.
* Annual time step with year-end cash flows. No seasonal or time-of-use
  prices, no demand charges, no standby tariffs. One price for displaced
  purchases and one for export, with constant escalation.
* Construction is a whole number of years. Interest during construction is
  paid by equity as it accrues; it is not capitalised into the loan or the
  depreciable basis.
* Tax is a single rate on project taxable income. There is no loss
  carry-back, no limit or expiry on carried-forward losses, no alternative
  minimum tax, no property or sales tax, and no bonus depreciation option
  other than supplying a custom schedule. The incentive is a non-taxable
  cash amount proportional to capital cost; production-based incentives are
  not modelled. Depreciation starts in the first operating year.
* Debt is a single tranche with level payments. No fees, grace periods,
  sculpting, reserve accounts or coverage-ratio sizing.
* No working capital, no scheduled major overhauls (they can be approximated
  through O&M), no insurance or land costs unless included in O&M.
* The after-tax LCOE assumes tax losses are used in the year they arise,
  whatever `tax_loss_treatment` is set to.
* The IRR search cannot separate two roots that lie between the same pair of
  grid points (about 2.3 % apart in `1 + r`). With conventional cash flows
  (one sign change) the root is unique and this does not arise.
* Sensitivity is one input at a time and ignores interactions.
* Monte Carlo uses simple random sampling (no Latin hypercube). A sampled
  input takes one value for the whole project life; year-to-year price
  volatility is not simulated. Whole-year inputs cannot be sampled.
  Dependence is limited to a Gaussian copula. Results are only as good as
  the input distributions, which are the user's judgement.
* The discount rate is an input; the package does not estimate a cost of
  capital.
* The output is a screening calculation, not financial, tax or investment
  advice.

## References

* Short, W., Packey, D. J., and Holt, T. (1995). *A Manual for the Economic
  Evaluation of Energy Efficiency and Renewable Energy Technologies*.
  NREL/TP-462-5173. National Renewable Energy Laboratory.
* Brealey, R. A., Myers, S. C., and Allen, F. *Principles of Corporate
  Finance*. McGraw-Hill.
* Internal Revenue Service. *Publication 946, How To Depreciate Property*
  (Appendix A, Table A-1: 5-year property, half-year convention).
* Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*.
  Prentice-Hall.
* Kruskal, W. H. (1958). Ordinal measures of association. *Journal of the
  American Statistical Association*, 53(284), 814-861.
* Quoilin, S., Van Den Broek, M., Declaye, S., Dewallef, P., and Lemort, V.
  (2013). Techno-economic survey of Organic Rankine Cycle (ORC) systems.
  *Renewable and Sustainable Energy Reviews*, 22, 168-186.
* U.S. Environmental Protection Agency, Combined Heat and Power Partnership.
  *Waste Heat to Power Systems* (editions last updated May 30, 2012 and
  April 2022).
* U.S. Department of Energy (2021). *Combined Heat and Power Technology Fact
  Sheet Series: Waste Heat to Power*. DOE/EE-2347.
* U.S. Energy Information Administration (2026). *Electric Power Annual*,
  with data for 2025, Table 2.10.

URLs and retrieval dates for the last three are in `data/SOURCES.md`.

## Repository layout

```
pyproject.toml
src/whpecon/        finance.py  inputs.py  model.py  sensitivity.py  montecarlo.py  report.py  cli.py
tests/              test_finance.py  test_model.py  test_sensitivity.py  test_montecarlo.py  test_cli.py  test_real_data.py
examples/           basic_appraisal.py  hypothetical_orc_project.json  real_case.py  real_inputs_*.json
data/               transcribed source tables and SOURCES.md
```

## License and citation

MIT License, see `LICENSE`. Citation metadata is in `CITATION.cff`.
