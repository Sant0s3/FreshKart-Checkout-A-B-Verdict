# FreshKart Checkout Experiment – A/B Test Analysis

An end-to-end analysis comparing two checkout experiences for FreshKart, a fictional grocery-delivery application.

The project investigates whether replacing the existing three-step checkout (A) with a redesigned one-page checkout (B) improves purchase conversion without negatively affecting other important performance metrics.

The experiment follows a predefined testing plan, including sample-size calculations, statistical tests, guardrail checks, and a final business decision.

**Important:** All records were generated for educational purposes. FreshKart is fictional, and the findings should only be interpreted within this simulated experiment.

## Experiment Outcome

**Decision: Do not launch the new checkout yet.**

Version B achieved a conversion rate improvement of 0.92 percentage points, with a 95% confidence interval between 0.23 and 1.61 percentage points.

Despite this improvement, the new checkout increased average page-loading time by 0.110 seconds. The difference was statistically significant (p = 1.58e-14), exceeding the experiment's predefined guardrail threshold of 0.0167.

The conversion improvement is promising, but the performance issue needs to be addressed before another launch decision.

For the complete statistical analysis, methodology, and business recommendations, see [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md).

## Repository Structure

| File / Directory | Description |
|---|---|
| `AB_PLAN.md` | Documents the original hypotheses, experiment design, sample-size requirements, and decision criteria. |
| `generate_data.py` | Generates the synthetic experiment dataset using seed 42. |
| `checkout_ab_test.csv` | Generated dataset containing 30,150 records and eight columns, including 150 duplicate records. |
| `analysis.py` | Contains the complete analysis, statistical calculations, and numbered output sections. |
| `EXPERIMENT_REPORT.md` | Presents the findings, interpretation, limitations, and final recommendation. |
| `ai_verification_log.md` | Records the AI-assisted review, including the prompt, original response, and evaluation of its claims. |
| `requirements.txt` | Lists the Python dependencies and their versions. |
| `figures/` | Contains the five visualizations produced during the analysis. |

### Generated Visualizations

- `fig1_conversion_by_group.png` – Comparison of purchase conversion between the two checkout versions, including confidence intervals.
- `fig2_order_value_distribution.png` – Distribution of order values for customers who completed purchases.
- `fig3_cumulative_daily_pvalue.png` – Daily cumulative p-values, illustrating the risks of repeatedly checking experiment results.
- `fig4_conversion_by_device_segment.png` – Exploratory comparison of conversion across mobile and desktop users.
- `fig5_page_load_by_group.png` – Comparison of average loading time, used to evaluate the performance guardrail.

## Running the Project

Python 3.13 is used for this project.

To reproduce the results, open a terminal in the repository directory and install the required packages:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python generate_data.py
```

Run the analysis:

```bash
python analysis.py
```

On macOS or Linux, use `python3` instead if the `python` command is unavailable.

### Execution Notes

- The data-generation script recreates `checkout_ab_test.csv`.
- The analysis script runs the statistical procedures and prints results across sections 1–11.
- The five charts are generated automatically and saved under `figures/`.
- A complete analysis run takes approximately 17 seconds.
- Random operations use `np.random.default_rng` with seed 42, allowing the same results to be reproduced across runs with the specified environment.

## Development Environment

The analysis was developed and executed using the following versions:

| Component | Version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

## Project Timeline

The following table shows the estimated time allocated to each stage compared with the approximate time spent completing it.

| Stage | Planned (min) | Actual (min) |
|---|---:|---:|
| Experiment design | 35 | 29 |
| Data generation and inspection | 40 | 34 |
| Data validation and exploratory analysis | 35 | 29 |
| Primary metric evaluation | 50 | 42 |
| Secondary metric and guardrail analysis | 35 | 29 |
| Power calculations and peeking audit | 35 | 29 |
| Segment analysis and AI verification | 30 | 25 |
| Final recommendation and documentation | 40 | 33 |
| **Total** | **300** | **250** |

## Key Takeaway

This project demonstrates how an A/B test should be evaluated using more than its primary success metric.

Although the redesigned checkout increased purchase conversion, the page-loading regression violated a condition established before the experiment started.

The final recommendation therefore prioritizes the predefined decision framework: improve the performance of Version B, then evaluate the updated implementation through another controlled test.