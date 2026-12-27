# FreshKart – Checkout A/B Experiment

## Project Overview

FreshKart is a fictional grocery-delivery platform used to study how checkout design affects purchasing.

This project compares two checkouts in an A/B experiment:

- **Control (A):** the existing three-step checkout.
- **Treatment (B):** a redesigned single-page checkout.

The objective is to find out whether the single page increases purchase conversion while keeping refunds and page-load time within acceptable limits.

**Data disclaimer:** the dataset is entirely synthetic and was created for educational purposes. FreshKart is not a real business, and the findings apply only to this simulated experiment.

## Results at a Glance

**Release decision: Do not launch B**

| Evaluation metric | Finding |
|---|---|
| Conversion, A and B | 9.93% and 10.85% |
| Conversion difference (B − A) | +0.92 percentage points |
| Conversion 95% CI | 0.23 to 1.61 percentage points |
| Conversion p-value | 0.0093 (threshold 0.05) |
| Additional page-load time | 0.110 seconds |
| Page-load p-value | 1.58e-14 (threshold 0.0167) |

B improved conversion, but it loaded significantly more slowly, which breaches the latency guardrail applied in this analysis. The next step is to reduce the delay and test again.

For the full evidence and interpretation, see [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md).

## Project Files

| Component | Purpose |
|---|---|
| `AB_PLAN.md` | Experiment objectives, hypotheses, allocation, sample size, duration, decision rule and changes made after seeing data. |
| `generate_data.py` | Creates the synthetic dataset with fixed seeds. |
| `checkout_ab_test.csv` | 30,150 rows and eight columns, including 150 duplicate rows. |
| `analysis.py` | Data checks, statistical tests, simulations, AI claim check and figures. |
| `EXPERIMENT_REPORT.md` | Full analysis and business decision. |
| `ai_verification_log.md` | AI prompt, original answer and assessment of each claim. |
| `requirements.txt` | Required Python packages. |
| `figures/` | The five charts written by `analysis.py`. |

## Figures

1. `variant_conversion_ci.png` – conversion by variant, with 95% confidence intervals.
2. `order_value_distributions.png` – order values of completed purchases.
3. `latency_profiles.png` – page-load times for the latency guardrail.
4. `cumulative_pvalue_curve.png` – cumulative p-value by day, showing the risk of repeated testing.
5. `device_split_conversion.png` – EXPLORATORY: conversion on mobile and desktop.

## Installation and Execution

**Python version:** 3.13

From the project directory:

```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
```

Use `python3` if that is how Python is invoked on your system.

`generate_data.py` writes the CSV. `analysis.py` then checks and de-duplicates the records, runs the tests and simulations, checks the AI's claims and saves the figures to `figures/`.

## Reproducibility

- Data generation uses NumPy's `default_rng(42)`.
- The 150 duplicate rows are sampled with `random_state=1`.
- The analysis uses seed `42` for permutations, bootstrap resampling and simulations.

## Technical Environment

| Technology | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

## Development Effort

| Activity | Estimated (min) | Actual (min) |
|---|---:|---:|
| Experiment specification | 35 | 29 |
| Synthetic data creation and inspection | 40 | 34 |
| Data quality and exploratory investigation | 35 | 29 |
| Conversion analysis | 50 | 42 |
| Secondary metrics and performance checks | 35 | 29 |
| Statistical power and repeated-testing assessment | 35 | 29 |
| Device segmentation and AI output validation | 30 | 25 |
| Reporting and final decision | 40 | 33 |
| **Overall effort** | **300** | **250** |

## Final Assessment

A significant gain in the primary metric does not automatically justify a release. The single-page checkout raised conversion but also slowed page loading, so the decision is **Do not launch** until the delay is addressed and the revised version is tested.
