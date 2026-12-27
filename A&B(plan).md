# Pre-Experiment Protocol: FreshKart Single-Page Checkout

*Saved before synthetic data generation or statistical evaluation. Per pre-registration rules, only typographical fixes belong above; any post-hoc adjustments are logged under "Changes after seeing data".*

## Objective & Target Decision

Determine whether consolidating FreshKart's three-step checkout (**Variant A**) into a single-screen flow (**Variant B**) increases completed orders without worsening post-purchase refunds or page latency.

Next week, the Head of Growth will choose one of three actions:
- **Ship Variant B** to all traffic,
- **Hold on Variant A** (do not launch), or
- **Extend testing** to gather more observations.

## Hypotheses (Primary Metric)

- **Null ($H_0$):** Conversion parity between variants ($p_B - p_A = 0$).
- **Alternative ($H_1$):** Conversion differs between variants ($p_B - p_A \neq 0$, two-sided, so regressions are caught alongside gains).

## Metric Definitions & Tests

| Tier | Metric | Formula / Scope | Evaluation Method |
| :--- | :--- | :--- | :--- |
| Primary | Purchase conversion | `converted == 1` / group users | Pooled two-proportion $z$-test, cross-checked via $2 \times 2$ $\chi^2$ (`correction=False`) and 10,000-draw permutation test |
| Secondary | Average order value (EGP) | Mean `order_value_egp` among buyers | Welch's $t$-test (`equal_var=False`) + 95% percentile bootstrap CIs for medians |
| Guardrail 1 | Refund rate | Refunded orders / buyers | Two-proportion $z$-test on converters |
| Guardrail 2 | Page-load time (s) | Mean `page_load_seconds` per user | Welch's $t$-test |

- **Effect metrics:** Absolute difference (percentage points) and relative lift of B over A, each with an unpooled 95% confidence interval.
- **Family-wise error control:** Secondary and guardrail tests are evaluated as a family of three at a Bonferroni cutoff of $0.05 / 3 = 0.0167$.
- **Breach rule:** Only statistically significant degradation at $\alpha = 0.0167$ counts as a breach (higher refund rate or slower load time); non-significant drops are logged as warnings.

## Design Parameters

| Parameter | Value |
| :--- | :--- |
| Randomization unit | User (one-time assignment to A or B) |
| Primary $\alpha$ | 0.05 (two-sided) |
| Target power | 0.80 |
| Baseline conversion | 0.10 |
| Minimum detectable effect (MDE) | 0.01 absolute (0.10 to 0.11) |
| Adjusted $\alpha$ (secondary & guardrails) | $0.05 / 3 = 0.0167$ |

## Sample Size Sizing

Using the standard two-arm proportion formula (normal quantiles for $1 - \alpha/2$ and power, pooled midpoint variance, divided by squared effect, rounded up):

```python
import math
from scipy.stats import norm


def compute_arm_sample_size(p_base: float, p_variant: float, alpha: float = 0.05, power: float = 0.80) -> int:
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_power = norm.ppf(power)
    p_mid = 0.5 * (p_base + p_variant)
    n = (z_alpha + z_power) ** 2 * 2.0 * p_mid * (1.0 - p_mid) / (p_variant - p_base) ** 2
    return math.ceil(n)


compute_arm_sample_size(0.10, 0.11)    # 14,752 (14,751.97 unrounded)
compute_arm_sample_size(0.10, 0.105)   # 57,764 (~3.9x for half the MDE)