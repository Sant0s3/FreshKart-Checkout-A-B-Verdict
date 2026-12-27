# FreshKart Checkout A/B Test
## Experiment Analysis and Business Report

**Prepared by:** Abdelrahman Mohamed  
**Project:** AMIT Course 2 – Independent Project (C2-T6-IP4)  
**Data:** Simulated experiment

> All findings are based on simulated data. They are not results from a real business.

**Labels:** PRE-PLANNED marks analyses of the metrics and design set in `AB_PLAN.md`. EXPLORATORY marks analyses that were not planned and do not drive the decision.

## 1. Executive Summary

**Recommendation: Do not launch Version B in its current form.**

The single-page checkout (B) raised conversion from 9.93% to 10.85%, a difference of 0.92 percentage points (95% CI 0.23 to 1.61, p = 0.0093). It also loaded 0.110 seconds more slowly (p = 1.58 × 10⁻¹⁴), which breaches the latency guardrail applied in this analysis.

Keep the existing checkout, reduce the loading delay in B and test it again.

## 2. Objectives and Design

The experiment asks whether a single-page checkout (B) leads more customers to complete a purchase than the three-step checkout (A), without harming refunds or page-load time. The Head of Growth chooses to launch, not launch or extend.

### 2.1 Configuration (PRE-PLANNED)

| Parameter | Configuration |
|---|---|
| Null hypothesis | H0: p_B = p_A |
| Alternative hypothesis | H1: p_B ≠ p_A |
| Primary metric | Purchase conversion rate |
| Secondary metric | Average order value |
| Guardrails | Refund rate and page-load time |
| Randomization unit | User |
| Significance level | 0.05 |
| Power target | 0.80 |
| Minimum detectable effect | 1 percentage point |
| Baseline conversion | 10% |
| Required sample | 14,752 users per group |

*Source: `AB_PLAN.md`; `analysis.py` stage 6.*

The sample-size formula gives 14,751.97 users per group, rounded up to 14,752. At 2,142.9 users a day, 29,504 users take about 13.8 days, which matches the 14-day test window.

### 2.2 Decision Rule

The rule uses the day-14 results and is applied in this order:

1. **Do not launch** if a guardrail is significantly worse at 0.0167.
2. **Launch** if conversion is significant at 0.05 and its whole confidence interval is above zero.
3. **Do not launch** if conversion is significant and the whole interval is below zero.
4. **Do not launch** if conversion is not significant and the upper limit is below 1 percentage point.
5. Otherwise, **extend** the test.

Order value, refunds and latency are tested at a Bonferroni threshold of 0.05 / 3 = 0.0167.

*Source: `analysis.py` stage 9.*

### 2.3 Changes After Seeing Data

- The five-step decision rule was not recorded in the plan before the results were seen.
- The data generator was corrected to use seed 42, duplicate seed 1 and two separate latency draws, as the brief requires. An earlier version used different seeds and a single draw.

## 3. Data Validation

`generate_data.py` creates 30,000 users and adds 150 duplicated rows, giving 30,150 rows and eight columns.

### 3.1 Data Quality

| Check | Finding | Action |
|---|---|---|
| Missing values | None | None |
| Duplicate rows | 150 | Removed, first copy kept |
| Orders without conversion | None | None |
| Refunds without conversion | None | None |
| Negative load times | None | None |

Keeping duplicates would count some users twice. The clean dataset has 30,000 unique users.

*Source: `analysis.py` stage 1.*

### 3.2 Sample Ratio and Balance

A received 14,954 users and B received 15,046. The sample ratio test against 50/50 gives chi-square = 0.282, p = 0.5953, so there is no evidence of allocation imbalance.

Mobile users make up 64.71% of A and 64.34% of B (chi-square = 0.430, p = 0.5119), so device mix shows no significant imbalance.

*Source: `analysis.py` stage 2.*

## 4. Primary Metric: Conversion (PRE-PLANNED)

| Group | Users | Purchases | Conversion |
|---|---:|---:|---:|
| A – three-step | 14,954 | 1,485 | 9.93% |
| B – single-page | 15,046 | 1,632 | 10.85% |

| Method | Result | p-value | Outcome |
|---|---:|---:|---|
| Pooled two-proportion z-test | z = 2.6006 | 0.0093 | Reject H0 |
| Chi-square, no correction | 6.7631 | 0.0093 | Reject H0 |
| Permutation, 10,000 shuffles | Difference = 0.00916 | 0.0088 | Reject H0 |

The difference is **+0.92 percentage points** (95% CI 0.23 to 1.61). The relative lift is 9.23% (approximate 95% CI 2.27% to 16.18%, treating A's rate as fixed).

All three methods agree. The interval excludes zero but includes values both well below and above the 1-point minimum detectable effect, so the size of the gain is uncertain.

![Conversion by variant](figures/variant_conversion_ci.png)

*Source: `analysis.py` stage 4; `variant_conversion_ci.png`.*

## 5. Secondary Metric: Average Order Value (PRE-PLANNED)

| Among buyers | A | B |
|---|---:|---:|
| Buyers | 1,485 | 1,632 |
| Mean (EGP) | 424.01 | 409.99 |
| Median (EGP) | 372.45 | 358.04 |
| Median 95% CI, bootstrap (EGP) | 360.82 to 386.39 | 346.73 to 371.41 |
| Standard deviation | 225.21 | 224.92 |
| Skewness | 1.54 | 1.78 |

Welch's t-test gives t = -1.736, p = 0.0826 and a difference of -14.01 EGP (95% CI -29.84 to 1.81). This is not significant at 0.0167, so a change in order value is not established. Both distributions are right-skewed.

![Order value distribution](figures/order_value_distributions.png)

*Source: `analysis.py` stages 3 and 5; `order_value_distributions.png`.*

## 6. Guardrails (PRE-PLANNED)

### 6.1 Refund Rate

| Measure | A | B |
|---|---:|---:|
| Refunded orders | 86 | 96 |
| Buyers | 1,485 | 1,632 |
| Refund rate | 5.79% | 5.88% |

z = 0.108, p = 0.9137, difference +0.09 points (95% CI -1.56 to 1.74).

There is no evidence that B increased refunds, but this does not show the rates are equal.

**Status: not breached.**

*Source: `analysis.py` stage 5.*

### 6.2 Page-Load Time

| Group | Mean load time |
|---|---:|
| A | 2.405 s |
| B | 2.515 s |

Welch's t-test gives t = 7.685, p = 1.58 × 10⁻¹⁴ and a delay of 0.110 s (95% CI 0.082 to 0.138), about 4.6% slower.

**Status: breached.**

![Page-load times](figures/latency_profiles.png)

*Source: `analysis.py` stage 5; `latency_profiles.png`.*

## 7. Power and Monitoring

### 7.1 Power (PRE-PLANNED)

In 4,000 simulations with 14,752 users per group, a true change from 10% to 11% was detected in **79.5%** of runs, close to the 80% target. In 4,000 A/A runs the false-positive rate was 4.8%.

This means a real 1-point gain would be missed about one time in five. A non-significant result at this sample size would therefore not prove that B has no effect. The confidence interval would show which effects remain plausible.

*Source: `analysis.py` stage 6.*

### 7.2 Repeated Testing (EXPLORATORY)

The cumulative p-value was below 0.05 on days 3, 5, 7 and 9 to 14. On day 3 it was 0.0193 with 6,436 users, then rose above 0.05 on day 4.

In 1,000 A/A simulations with 14 daily looks, stopping at the first p below 0.05 gave a false-positive rate of **18.8%**, far above 5%. The decision therefore uses day 14 only.

![Cumulative p-value by day](figures/cumulative_pvalue_curve.png)

*Source: `analysis.py` stage 7; `cumulative_pvalue_curve.png`.*

## 8. Device Segments (EXPLORATORY)

| Device | A users | A conversion | B users | B conversion | Difference (95% CI), points |
|---|---:|---:|---:|---:|---|
| Mobile | 9,676 | 8.72% | 9,680 | 10.01% | +1.29 (0.47 to 2.11) |
| Desktop | 5,278 | 12.14% | 5,366 | 12.36% | +0.21 (-1.03 to 1.46) |

EXPLORATORY: on mobile, the interval excludes zero, which suggests B converts better there.

EXPLORATORY: on desktop, the interval includes zero, so an improvement is not established.

EXPLORATORY: the gap between mobile and desktop was not tested directly, so it should not be read as a confirmed difference. A new experiment that plans this comparison in advance is needed.

![Conversion by device](figures/device_split_conversion.png)

*Source: `analysis.py` stage 8; `device_split_conversion.png`.*

## 9. AI-Assisted Verification

An AI assistant was given aggregated results only. Its ten claims were checked against the analysis, and the details are in `ai_verification_log.md`.

- **Accepted (6):** the conversion rates, lift, test result and interval, the refund rates, and the size of the latency delay.
- **Corrected (2):** "refunds are unaffected", because non-significance does not show equivalence; and "about 9% more revenue", because revenue per visitor was 5.6% higher and only descriptive.
- **Rejected (2):** that the delay is negligible, and that B should be launched.

*Source: `analysis.py` stage 11.*

## 10. Business Recommendation

**Do not launch Version B in its current form.** Conversion improved, but the latency guardrail is breached.

### 10.1 Expected Conversion Impact

The measured difference corresponds to about **916 more orders per 100,000 visitors** (95% CI 226 to 1,607). This is a projection from simulated data and assumes the gain would survive a fix to the loading time.

### 10.2 Revenue (EXPLORATORY)

Revenue per visitor was about 2.37 EGP higher in B, roughly 236,508 EGP per 100,000 visitors. It was not a planned metric and was not tested.

*Source: `analysis.py` stage 9.*

### 10.3 Open Questions

The results do not show whether the 0.110 s delay affects customer satisfaction, whether the conversion gain lasts, or whether it remains after the delay is fixed.

## 11. Limitations

1. The data are simulated.
2. The 14-day window has no calendar information, so seasonality, campaigns and novelty effects were not studied.
3. Repeat purchasing and retention were not measured.
4. Revenue per visitor is descriptive only.
5. No acceptable loading delay was defined, so any significant slowdown counts as a breach.
6. The relative-lift interval ignores uncertainty in A's rate.
7. Device segmentation was not planned.

## 12. Next Steps

1. Find and fix the cause of the delay, then measure B in a staging environment.
2. Record a new plan before collecting data, including the decision rule and an acceptable loading delay.
3. If mobile performance matters, plan the device comparison in advance.
4. If revenue matters, make revenue per visitor an official metric.

## 13. Reproducing the Analysis

| Package | Version |
|---|---|
| Python | 3.13 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
```

Data generation uses seed 42, with `random_state=1` for the duplicated rows. The analysis also uses seed 42. Five figures are saved in `figures/`.
