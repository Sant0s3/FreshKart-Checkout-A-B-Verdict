# FreshKart Checkout A/B Test
## Experiment Analysis and Business Report

**Prepared by:** Abdelrahman Mohamed  
**Project:** AMIT Course 2 – Independent Project (C2-T6-IP4)  
**Data:** Simulated experiment

> All findings in this report are based on simulated data. They should not be interpreted as results from a real business.

## 1. Executive Summary

The analysis does not support releasing the new one-page checkout in its current state.

The new design (B) achieved a higher purchase conversion rate than the existing three-step checkout (A). Conversion increased from 9.93% to 10.85%, representing an improvement of 0.92 percentage points. The 95% confidence interval ranges from 0.23 to 1.61 percentage points, indicating a statistically significant difference.

However, the new checkout also increased average page-loading time by 0.110 seconds. This difference is statistically significant and violates the page-speed condition established in the experiment plan.

Based on the agreed decision criteria, the conversion improvement is not sufficient to justify launching a version that fails a predefined performance requirement.

**Final recommendation:** Keep the existing checkout for now. Investigate the additional loading time, improve the new version, and evaluate it through another controlled experiment.

## 2. Experiment Background and Objectives

The purpose of this experiment was to evaluate whether replacing the current three-step checkout with a single-page experience would encourage more customers to complete their purchases.

Two versions were compared:

- **Version A:** The existing checkout, which requires users to complete three steps.
- **Version B:** A redesigned checkout that combines the process into one page.

The main business objective was to improve purchase conversion without introducing problems with refunds or website performance.

The Head of Growth is responsible for choosing one of three outcomes: launch the new design, reject it, or continue testing.

### 2.1 Experiment Configuration

The experiment was designed before the results were available. The original plan, stored in `AB_PLAN.md`, was followed without changing its decision criteria after examining the data.

| Parameter | Configuration |
|---|---|
| Null hypothesis | H0: p_B = p_A |
| Alternative hypothesis | H1: p_B ≠ p_A |
| Test direction | Two-sided |
| Primary metric | Purchase conversion rate |
| Secondary metric | Average order value |
| Guardrail metrics | Refund rate and page-loading time |
| Randomization unit | Individual user |
| Significance level | 0.05 |
| Statistical power target | 0.80 |
| Minimum detectable effect | 1 percentage point |
| Baseline conversion | 10% |
| Required sample | 14,752 users per group |
| Planned duration | 14 days |

The sample-size calculation produced approximately 14,751.97 users for each group. This was rounded up to 14,752.

With 29,504 users in total and an estimated daily allocation of 2,142.9 users, the experiment required approximately 13.8 days. The planned duration was therefore set to 14 days.

### 2.2 Decision Criteria

The experiment used a fixed sample size and a single final evaluation on day 14.

The decision process followed these rules:

1. Reject the new design if either guardrail shows a statistically significant deterioration at the adjusted significance level of 0.0167.
2. Approve the new design if the primary metric is significant at 0.05, its confidence interval is entirely above zero, and neither guardrail is violated.
3. Reject the new design if the conversion difference is significant but the confidence interval is entirely below zero.
4. Reject the new design if the conversion result is not significant and the upper confidence limit is below the 1-percentage-point minimum detectable effect.
5. Otherwise, extend the experiment.

The secondary metric and two guardrails were treated as three separate statistical comparisons. A Bonferroni adjustment was therefore applied:

\[
\alpha = \frac{0.05}{3} = 0.0167
\]

This adjustment reduces the risk of obtaining misleading positive results when evaluating several metrics.

## 3. Dataset Preparation and Validation

The dataset was generated using `generate_data.py`, following the specifications in the project brief.

The initial dataset contained 30,000 generated users. An additional 150 copied records were introduced, resulting in 30,150 rows and eight columns.

### 3.1 Data Quality Checks

Several validation steps were performed before calculating the experiment results.

| Validation | Finding | Action |
|---|---|---|
| Missing values | No missing values | No changes required |
| Duplicate records | 150 duplicated user records | Removed duplicated copies |
| Orders from non-converters | None found | No correction required |
| Refunds from non-converters | None found | No correction required |
| Negative loading times | None found | No correction required |

The duplicate records were particularly important. Each duplicated row represented a user who had already appeared in the dataset. Keeping both copies would have caused some users to be counted more than once, which could affect the independence of the observations.

After removing the duplicated records, the final dataset contained 30,000 unique users.

### 3.2 Sample Ratio Check

The experiment was intended to allocate users equally between the two checkout versions.

The observed allocation was:

| Group | Assigned Users |
|---|---:|
| A | 14,954 |
| B | 15,046 |
| Total | 30,000 |

A chi-square goodness-of-fit test was used to compare the observed allocation against the expected 50/50 distribution.

- Chi-square statistic: 0.282
- p-value: 0.5953

Since the p-value is considerably higher than 0.05, there is no evidence of an allocation imbalance.

The sample distribution is consistent with the intended randomization procedure.

### 3.3 Device Distribution

Device type was also checked to make sure that one checkout version did not receive a noticeably different mix of mobile and desktop users.

| Measurement | Version A | Version B |
|---|---:|---:|
| Mobile users | 64.71% | 64.34% |

The chi-square test returned a statistic of 0.430 and a p-value of 0.5119.

The difference is not statistically significant. Therefore, the device distribution does not indicate an imbalance between the two groups.

## 4. Primary Metric: Purchase Conversion

Purchase conversion was selected as the main measure of success.

It represents the proportion of assigned users who completed a purchase.

\[
Conversion\ Rate = \frac{Purchases}{Total\ Users} \times 100
\]

### 4.1 Observed Results

| Group | Users | Purchases | Conversion Rate |
|---|---:|---:|---:|
| A – Three-step checkout | 14,954 | 1,485 | 9.93% |
| B – One-page checkout | 15,046 | 1,632 | 10.85% |

The one-page checkout recorded a higher conversion rate. The absolute difference between the two versions was approximately 0.92 percentage points.

### 4.2 Statistical Testing

Three statistical approaches were used to examine whether the observed improvement could reasonably be attributed to random variation.

| Method | Test Result | p-value | Outcome |
|---|---:|---:|---|
| Pooled two-proportion z-test | z = 2.6006 | 0.0093 | Reject H0 |
| Chi-square test (2×2) | 6.7631 | 0.0093 | Reject H0 |
| Permutation test (10,000 shuffles) | Difference = 0.00916 | 0.0088 | Reject H0 |

All three approaches produced consistent conclusions.

The p-values are below the predefined significance threshold of 0.05, providing evidence that the conversion rates differ between the two checkout experiences.

### 4.3 Measuring the Improvement

The absolute conversion difference was:

**+0.92 percentage points**

The corresponding 95% confidence interval was:

**0.23 to 1.61 percentage points**

The relative improvement compared with the original checkout was approximately 9.23%, with a 95% confidence interval of 2.27% to 16.18%.

Both confidence intervals exclude zero, supporting the conclusion that Version B achieved a positive conversion result.

However, the interval also shows that the actual improvement is uncertain. The observed gain is approximately 0.92 percentage points, but the underlying improvement could be smaller or larger.

The relative-lift interval was calculated by dividing the absolute confidence limits by Version A's conversion rate, treating that baseline rate as fixed.

![Conversion rate comparison](figures/fig1_conversion_by_group.png)

## 5. Secondary Metric: Average Order Value

In addition to increasing the number of purchases, the experiment examined whether the checkout redesign affected how much customers spent per order.

Average order value was calculated using customers who completed a purchase.

### 5.1 Results

| Measurement | Version A | Version B |
|---|---:|---:|
| Number of converters | 1,485 | 1,632 |
| Mean order value | 424.01 EGP | 409.99 EGP |
| Median order value | 372.45 EGP | 358.04 EGP |
| Standard deviation | 225.21 | 224.92 |
| Skewness | 1.54 | 1.78 |

The median confidence intervals, calculated through bootstrap sampling, were:

- Version A: 360.77 to 386.49 EGP.
- Version B: 346.51 to 371.69 EGP.

The distribution is positively skewed in both groups, which means that a smaller number of relatively expensive purchases influence the average.

### 5.2 Statistical Comparison

Welch's independent two-sample t-test was used to compare the average order values.

| Measurement | Result |
|---|---:|
| t-statistic | -1.736 |
| p-value | 0.0826 |
| Difference (B - A) | -14.01 EGP |
| 95% confidence interval | -29.84 to 1.81 EGP |

The p-value is higher than the adjusted significance threshold of 0.0167.

Consequently, the experiment does not provide sufficient evidence to conclude that the checkout redesign changed average order value.

Although Version B recorded a lower average, this difference should not be interpreted as a confirmed negative effect.

![Order value distribution](figures/fig2_order_value_distribution.png)

## 6. Guardrail Evaluation

Guardrails were included to make sure that an improvement in conversion would not come at the expense of other important aspects of the customer experience.

Both guardrails were evaluated using the adjusted significance level of 0.0167.

### 6.1 Refund Rate

The refund rate was calculated among users who completed purchases.

| Measurement | Version A | Version B |
|---|---:|---:|
| Refunded orders | 86 | 96 |
| Completed purchases | 1,485 | 1,632 |
| Refund rate | 5.79% | 5.88% |

The statistical comparison produced:

- z-statistic: 0.108
- p-value: 0.9137
- Difference: +0.09 percentage points
- 95% confidence interval: -1.56 to 1.74 percentage points

The result is not statistically significant.

There is therefore no evidence that Version B increased the refund rate. However, this does not prove that the two versions have identical refund performance.

**Guardrail status: Not breached.**

### 6.2 Page-Loading Time

Website performance was the second guardrail.

The average loading times were:

| Group | Average Loading Time |
|---|---:|
| Version A | 2.405 seconds |
| Version B | 2.515 seconds |

Welch's t-test returned the following results:

- t-statistic: 7.685
- p-value: 1.58 × 10⁻¹⁴
- Difference: +0.110 seconds
- 95% confidence interval: 0.082 to 0.138 seconds

Version B was approximately 4.6% slower than Version A.

Unlike the refund comparison, this result is statistically significant at the adjusted threshold of 0.0167.

The increase in loading time therefore represents a confirmed deterioration in the measured performance metric.

**Guardrail status: Breached.**

![Page-loading time comparison](figures/fig5_page_load_by_group.png)

## 7. Statistical Power and Experiment Monitoring

### 7.1 Power Analysis

The planned sample size was evaluated through simulation to check whether the experiment could detect the expected conversion improvement.

A total of 4,000 simulated experiments were performed using the planned sample size of 14,752 users per group.

For a conversion change from 10% to 11%, the estimated statistical power was:

**0.820 (82.0%)**

This is slightly above the original target of 80%.

An additional simulation was performed under an A/A scenario, where both groups had the same 10% conversion rate.

Across 4,000 simulated runs, the false-positive rate was:

**0.054 (5.4%)**

This is close to the intended significance level of 5%.

These simulations suggest that the selected sample size and testing approach were reasonably aligned with the experiment requirements.

### 7.2 Monitoring and Repeated Testing

Another important part of the analysis was checking what would happen if the results were examined repeatedly before the planned end date.

The cumulative daily p-values were below 0.05 on days 3, 5, 7, and every day from day 9 through day 14.

On day 3, the p-value reached 0.0193 with only 6,436 users assigned.

If the team had stopped the experiment at that point, it could have declared Version B the winner prematurely.

However, the p-value subsequently increased above 0.05 on days 4, 6, and 8.

This illustrates why repeatedly checking significance without an appropriate sequential testing method can lead to unreliable decisions.

A separate simulation examined 14 daily statistical checks across 1,000 A/A experiments. Stopping at the first p-value below 0.05 produced a false-positive rate of 22.3%.

That is substantially higher than the nominal 5% significance level.

For this reason, the final decision was based exclusively on the planned day-14 results.

![Daily cumulative p-values](figures/fig3_cumulative_daily_pvalue.png)

## 8. Exploratory Analysis by Device

Device type was examined to identify whether the checkout redesign behaved differently for mobile and desktop users.

It is important to distinguish these findings from the primary experiment results: device-level analysis was not included in the original plan.

### 8.1 Mobile Users

| Group | Users | Conversion |
|---|---:|---:|
| A | 9,676 | 8.72% |
| B | 9,680 | 10.01% |

The observed improvement was 1.29 percentage points, with a 95% confidence interval ranging from 0.47 to 2.11 percentage points.

The interval excludes zero, suggesting a positive difference in this exploratory comparison.

### 8.2 Desktop Users

| Group | Users | Conversion |
|---|---:|---:|
| A | 5,278 | 12.14% |
| B | 5,366 | 12.36% |

The difference was approximately 0.21 percentage points.

The 95% confidence interval ranged from -1.03 to 1.46 percentage points, which includes zero.

There is not enough evidence to establish a conversion improvement among desktop users.

### 8.3 Interpretation

The results suggest that the new checkout may have a stronger conversion effect on mobile devices than on desktop devices.

Nevertheless, this should be treated as a potential research direction rather than a confirmed finding.

The device analysis was exploratory, and the smaller segment samples increase uncertainty. A separate experiment with device type defined in advance would be needed to investigate this difference properly.

![Conversion by device](figures/fig4_conversion_by_device_segment.png)

## 9. AI-Assisted Result Verification

An AI assistant was given aggregated experiment results and asked to independently review the conclusions.

The interaction and evaluation criteria were documented in `ai_verification_log.md`.

The verification process produced three categories of observations.

### 9.1 Claims Accepted

Six claims were accepted because they agreed with the calculated results.

These included:

- The approximate z-statistic of 2.60.
- The conversion p-value of approximately 0.009.
- The confidence interval of 0.23 to 1.61 percentage points.
- Other numerical findings from the experiment.

### 9.2 Claims Requiring Correction

Two statements required more precise interpretation.

First, the statement that refunds were unchanged was revised. The correct interpretation is that the statistical test failed to reject the null hypothesis, with a confidence interval extending up to a possible increase of 1.74 percentage points.

Second, the suggestion that revenue increased by approximately 9% was corrected.

Revenue was not included as a predefined experiment metric. Although descriptive calculations indicated that revenue per visitor increased by 5.6%, this was not a statistically tested business outcome.

### 9.3 Claims Rejected

Two recommendations were rejected:

- Describing the additional page-loading time as negligible.
- Recommending the immediate launch of Version B.

Both statements conflict with the predefined guardrail and the experiment's decision rules.

The AI review was used as an additional verification step, not as a replacement for the statistical analysis.

## 10. Business Recommendation

After reviewing the primary metric, secondary metric, and both guardrails, the recommended decision is:

**Do not launch Version B in its current form.**

The reason is not a lack of conversion improvement. In fact, the new checkout produced a statistically significant increase in purchases.

The issue is that the new version also caused a significant increase in page-loading time, violating a condition established before the experiment began.

### 10.1 Expected Conversion Impact

If the performance issue can be resolved without removing the conversion improvement, the potential business impact could be meaningful.

Based on the measured conversion difference, the estimated improvement is approximately:

**916 additional orders for every 100,000 visitors.**

The corresponding 95% confidence interval is approximately 226 to 1,607 additional orders.

These figures represent a projection based on the simulated experiment, not an observed result from a real business.

### 10.2 Revenue Considerations

Average order value was not higher under Version B.

The observed difference was -14.01 EGP, and the statistical test did not establish a significant change.

The descriptive estimate of revenue per visitor was approximately 2.37 EGP higher for Version B, equivalent to around 236,508 EGP per 100,000 visitors.

However, this is an observational calculation rather than a predefined, statistically tested outcome.

Any future experiment should include revenue per visitor if management wants to use it as part of the launch decision.

### 10.3 Remaining Questions

The available results cannot establish:

- Whether the additional 0.110 seconds causes customer dissatisfaction beyond what was measured.
- Whether the conversion improvement would remain consistent over a longer period.
- Whether Version B would retain its conversion advantage after the loading-time issue is resolved.

These questions require further investigation.

## 11. Limitations

Several limitations should be considered before interpreting the results.

1. **Simulated data:** The dataset was generated for this project and does not represent actual FreshKart customers or transactions.

2. **Experiment duration:** The test covered 14 days without calendar information. Seasonal changes, marketing campaigns, and novelty effects were not considered.

3. **User-level observations:** Each user was counted once after removing duplicates. The analysis therefore does not cover repeat purchasing behavior or customer retention.

4. **Revenue measurement:** Revenue per visitor was not a predefined metric. Its calculated value is descriptive and should not be treated as a confirmed experiment result.

5. **Page-speed tolerance:** The original plan did not define a practical acceptable increase in loading time. As a result, any statistically significant slowdown was treated as a guardrail violation.

6. **Relative lift calculation:** The confidence interval for relative improvement treats the baseline conversion rate as fixed, which makes the interval slightly narrower than an approach that accounts for uncertainty in both rates.

7. **Device segmentation:** Device type was examined after the primary analysis and was not part of the original experiment plan.

## 12. Recommended Next Steps

The following actions are recommended before considering another release.

**1. Investigate the performance difference**

Review the one-page checkout implementation to identify what caused the additional 0.110 seconds of loading time. Measure the updated version in a staging environment before running another experiment.

**2. Conduct another controlled experiment**

Once the performance issue has been addressed, repeat the A/B test using a newly documented plan. Keep the original decision framework, and establish a clearly defined acceptable page-loading tolerance.

**3. Investigate the mobile results**

If the product team is interested in the apparent mobile improvement, design a separate experiment that identifies device type as a predefined analysis dimension.

**4. Include revenue in the next measurement plan**

If revenue is important to the final business decision, define revenue per visitor as an official metric before collecting the next dataset.

## 13. Reproducing the Analysis

The project can be executed locally using the following environment:

| Package | Version |
|---|---|
| Python | 3.13 |
| NumPy | 2.2.6 |
| Pandas | 2.2.3 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |

Install the required dependencies from `requirements.txt`.

Run the following commands from the project directory:

```bash
python generate_data.py
python analysis.py
```

### Execution Details

- `generate_data.py` creates the simulated checkout dataset.
- `analysis.py` performs the statistical calculations and generates the figures.
- The generated dataset contains 30,150 rows and eight columns before duplicate removal.
- Five figures are saved in the `figures/` directory.
- All random operations use NumPy's `default_rng` with seed 42.
- The complete analysis takes approximately 17 seconds to execute.

Running both scripts reproduces the dataset and the numerical results presented in this report.

---

**Final Conclusion**

The one-page checkout demonstrated a measurable improvement in purchase conversion, but its performance cost prevented it from meeting the experiment's predefined requirements.

The appropriate business decision is to retain the current checkout, investigate the loading-time regression, and test an optimized version before making a launch decision.