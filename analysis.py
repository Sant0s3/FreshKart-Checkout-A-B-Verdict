# Imports
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats

# Settings
# Paths are resolved from the script's own folder
ROOT_DIR = Path(__file__).resolve().parent
INPUT_CSV = ROOT_DIR / "checkout_ab_test.csv"
CHART_DIR = ROOT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

# A fixed seed makes every random step repeatable
RANDOM_STATE = 42
generator = np.random.default_rng(RANDOM_STATE)

# Thresholds and planning values from the test plan
SIG_LEVEL = 0.05
CORRECTED_LEVEL = SIG_LEVEL / 3     # Bonferroni across order value, refunds and load time
SMALLEST_GAIN = 0.01
BASE_RATE = 0.10
SHUFFLE_COUNT = 10_000
SIMULATION_COUNT = 4_000            # used for the power and A/A simulations
PEEK_RUN_COUNT = 1_000              # A/A simulations that check results every day
TEST_LENGTH = 14

# Chart and table styling
PALETTE = {"A": "#9aa5b1", "B": "#257de0"}
INK = "#333333"

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
plt.rcParams["text.parse_math"] = False
percent_axis = FuncFormatter(lambda value, _: f"{value:.0%}")


# Helpers: output
def print_header(heading):
    # Banner that separates the parts of the printed report
    print(f"\n{'=' * 70}\n{heading}\n{'=' * 70}")


def export_chart(figure, filename):
    # Write the figure to disk and free its memory
    figure.savefig(CHART_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("saved charts/" + filename)


def describe_significance(p_value, level):
    return f"significant at {level:.4f}" if p_value < level else f"fail to reject at {level:.4f}"


# Helpers: statistics
def required_users_per_arm(rate_one, rate_two, alpha=SIG_LEVEL, power=0.80):
    # Standard two-proportion sample size, rounded up to whole users
    z_for_alpha = stats.norm.ppf(1 - alpha / 2)
    z_for_power = stats.norm.ppf(power)
    mean_rate = (rate_one + rate_two) / 2
    size = (z_for_alpha + z_for_power) ** 2 * 2 * mean_rate * (1 - mean_rate) / (rate_two - rate_one) ** 2
    return int(np.ceil(size))


def pooled_ztest(hits_a, total_a, hits_b, total_b):
    # Under H0 both groups share one rate, so the standard error is pooled
    rate_a, rate_b = hits_a / total_a, hits_b / total_b
    combined = (hits_a + hits_b) / (total_a + total_b)
    std_err = np.sqrt(combined * (1 - combined) * (1 / total_a + 1 / total_b))
    score = (rate_b - rate_a) / std_err
    return score, 2 * stats.norm.sf(abs(score))


def gap_with_interval(hits_a, total_a, hits_b, total_b):
    # Returns B minus A with its 95% limits; each group keeps its own variance here
    rate_a, rate_b = hits_a / total_a, hits_b / total_b
    std_err = np.sqrt(rate_a * (1 - rate_a) / total_a + rate_b * (1 - rate_b) / total_b)
    margin = stats.norm.ppf(0.975) * std_err
    return rate_b - rate_a, rate_b - rate_a - margin, rate_b - rate_a + margin


def chisquare_pvalue(hits_a, total_a, hits_b, total_b):
    grid = [[hits_a, total_a - hits_a], [hits_b, total_b - hits_b]]
    return stats.chi2_contingency(grid, correction=False)[1]


# 1. Data quality
def load_and_clean():
    print_header("1. DATA QUALITY")
    original = pd.read_csv(INPUT_CSV)

    # First look at structure and gaps
    print("Shape:", original.shape)
    print("\nDtypes:")
    print(original.dtypes.to_string())
    print("\nMissing values per column:")
    print(original.isna().sum().to_string())
    copies = original.duplicated().sum()
    print("\nDuplicated rows:", copies)
    print("Rows sharing a user_id:", original["user_id"].duplicated().sum())

    # Combinations that should never occur in valid data
    no_purchase = original["converted"] == 0
    bad_counts = {
        "order value on a non-converted user": (no_purchase & (original["order_value_egp"] != 0)).sum(),
        "refund on a non-converted user": (no_purchase & (original["refunded"] == 1)).sum(),
        "negative page-load time": (original["page_load_seconds"] < 0).sum(),
        "converted user with no order value": ((original["converted"] == 1) & (original["order_value_egp"] <= 0)).sum(),
    }
    print("\nImpossible values:")
    for description, total in bad_counts.items():
        print(f"  {description}: {total}")

    # Keep the first copy of each repeated row
    cleaned = original.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"\nDecision: drop the {copies} duplicated rows and keep one copy of each user.")
    print("Reason: the copies are a logging error; the same user counted twice is not an independent observation.")
    print("Decision: no impossible values were found, so no other row is changed.")
    print("Shape after de-duplication:", cleaned.shape, "| unique user_id:", cleaned["user_id"].nunique())
    assert len(cleaned) == 30_000 and cleaned["user_id"].is_unique
    return cleaned


# 2. Trust checks: sample ratio and device balance
def check_assignment(data):
    print_header("2. SAMPLE RATIO MISMATCH AND DEVICE BALANCE")

    # Is the split close enough to 50/50?
    arm_sizes = data["group"].value_counts().sort_index()
    ratio_test = stats.chisquare(arm_sizes.to_numpy())
    print("Users per group:", arm_sizes.to_dict())
    print(f"SRM chi-square = {ratio_test.statistic:.3f}, p = {ratio_test.pvalue:.4f}")
    print("Interpretation: the split is consistent with the planned 50/50 assignment, so the assignment looks trustworthy."
          if ratio_test.pvalue >= 0.01 else
          "Interpretation: the split differs from 50/50; the analysis should stop until the cause is found.")

    # Do both groups have a similar mix of devices?
    device_share = pd.crosstab(data["group"], data["device"], normalize="index")
    device_table = pd.crosstab(data["group"], data["device"])
    mix_test = stats.chi2_contingency(device_table)
    print("\nDevice mix by group (share of users):")
    print(device_share.round(4).to_string())
    print(f"Balance chi-square = {mix_test.statistic:.3f}, dof = {mix_test.dof}, p = {mix_test.pvalue:.4f}")
    print("Interpretation: A and B have the same device mix within chance, so device does not bias the comparison."
          if mix_test.pvalue >= SIG_LEVEL else
          "Interpretation: the device mix differs between A and B, so device could bias the comparison.")


# 3. Descriptive summary
def describe_groups(data):
    print_header("3. DESCRIPTIVE SUMMARY")
    buyers = data[data["converted"] == 1]     # order and refund metrics only apply to purchasers
    overview = data.groupby("group").agg(users=("user_id", "count"), conversions=("converted", "sum"))
    overview["conversion_rate"] = (overview["conversions"] / overview["users"]).round(4)
    basket_stats = buyers.groupby("group")["order_value_egp"].agg(["mean", "median", "std", "skew"]).round(2)
    print(overview.join(basket_stats.add_prefix("order_")).to_string())
    print("\nPage-load time (seconds) by group:")
    print(data.groupby("group")["page_load_seconds"].describe().round(3).to_string())

    # Headline counts that later sections reuse
    bought = overview["conversions"]
    visitors = overview["users"]
    totals = SimpleNamespace(hits_a=bought["A"], size_a=visitors["A"],
                             hits_b=bought["B"], size_b=visitors["B"])
    totals.rate_a = totals.hits_a / totals.size_a
    totals.rate_b = totals.hits_b / totals.size_b
    return buyers, basket_stats, totals


def plot_conversion(totals):
    # Bar chart of purchase rate with 95% error bars
    figure, axis = plt.subplots(figsize=(8, 5))
    rates = [totals.rate_a, totals.rate_b]
    limits = [gap_with_interval(0, 1, hits, size)[1:]     # a zero baseline gives one group's interval
              for hits, size in [(totals.hits_a, totals.size_a), (totals.hits_b, totals.size_b)]]
    whiskers = np.array([[rate - low, high - rate] for rate, (low, high) in zip(rates, limits)]).T
    columns = axis.bar(["A: three-step", "B: one-page"], rates, yerr=whiskers, capsize=8,
                       color=[PALETTE["A"], PALETTE["B"]], width=0.55)
    axis.bar_label(columns, labels=[f"{totals.rate_a:.2%}\n(n = {totals.size_a:,})",
                                    f"{totals.rate_b:.2%}\n(n = {totals.size_b:,})"], padding=14)
    axis.set_ylim(0, 0.16)
    axis.yaxis.set_major_formatter(percent_axis)
    axis.set_xlabel("Checkout version")
    axis.set_ylabel("Purchase conversion (% of users)")
    axis.set_title(f"B converts {(totals.rate_b - totals.rate_a) * 100:.2f} percentage points more than A\n"
                   "(95% confidence intervals, day 14, PRE-PLANNED)")
    export_chart(figure, "chart1_purchase_rate_per_group.png")


def plot_order_values(buyers, basket_stats):
    # Side-by-side histograms; the extreme top tail is left off for readability
    figure, panels = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    edges = np.linspace(0, buyers["order_value_egp"].quantile(0.995), 50)
    for axis, arm in zip(panels, ["A", "B"]):
        amounts = buyers.loc[buyers["group"] == arm, "order_value_egp"]
        axis.hist(amounts, bins=edges, color=PALETTE[arm])
        axis.axvline(amounts.median(), color=INK, linestyle="--",
                     label=f"median {basket_stats.loc[arm, 'median']:.2f} EGP")
        axis.set_title(f"Group {arm} (n = {len(amounts):,} converters)")
        axis.set_xlabel("Order value (EGP)")
        axis.legend(frameon=False)
    panels[0].set_ylabel("Number of orders")
    figure.suptitle("Order values are right-skewed with a similar shape in A and B "
                    f"(top 0.5% beyond {edges[-1]:,.0f} EGP not drawn)", fontsize=13)
    figure.tight_layout()
    export_chart(figure, "chart2_basket_value_spread.png")


# 4. Primary metric: conversion, three methods
def analyse_conversion(data, totals):
    print_header("4. PRIMARY METRIC: CONVERSION")
    hits_a, size_a, hits_b, size_b = totals.hits_a, totals.size_a, totals.hits_b, totals.size_b
    print(f"A: {hits_a} / {size_a} = {totals.rate_a:.4%} | B: {hits_b} / {size_b} = {totals.rate_b:.4%}")

    # Method 1: z-test worked out by hand
    combined = (hits_a + hits_b) / (size_a + size_b)
    combined_err = np.sqrt(combined * (1 - combined) * (1 / size_a + 1 / size_b))
    z_score, z_pvalue = pooled_ztest(hits_a, size_a, hits_b, size_b)
    print(f"Pooled proportion {combined:.5f} | pooled SE {combined_err:.5f} | z = {z_score:.4f} | two-sided p = {z_pvalue:.4f}")

    # Method 2: chi-square, which should equal z squared
    grid = [[hits_a, size_a - hits_a], [hits_b, size_b - hits_b]]
    chi_value, chi_pvalue, _, _ = stats.chi2_contingency(grid, correction=False)
    print(f"Chi-square (correction=False) = {chi_value:.4f} | z squared = {z_score ** 2:.4f} | p = {chi_pvalue:.4f}")
    assert np.isclose(chi_value, z_score ** 2)

    # Method 3: permutation test
    flags = data["converted"].to_numpy()
    in_new = (data["group"] == "B").to_numpy()
    actual_gap = flags[in_new].mean() - flags[~in_new].mean()
    fake_gaps = np.empty(SHUFFLE_COUNT)
    for step in range(SHUFFLE_COUNT):
        mixed = generator.permutation(flags)      # reassign outcomes at random; arm sizes stay fixed
        fake_gaps[step] = mixed[in_new].mean() - mixed[~in_new].mean()
    shuffle_pvalue = np.mean(np.abs(fake_gaps) >= abs(actual_gap))
    print(f"Permutation test: {SHUFFLE_COUNT} shuffles, observed difference {actual_gap:.5f}, p = {shuffle_pvalue:.4f}")

    # All three results side by side
    comparison = pd.DataFrame({
        "method": ["hand-built z-test", "chi-square 2x2 (correction=False)", f"permutation ({SHUFFLE_COUNT} shuffles)"],
        "statistic": [round(z_score, 4), round(chi_value, 4), round(actual_gap, 5)],
        "p_value": [round(z_pvalue, 4), round(chi_pvalue, 4), round(shuffle_pvalue, 4)],
    })
    comparison["decision_at_0.05"] = np.where(comparison["p_value"] < SIG_LEVEL, "reject H0", "fail to reject H0")
    print("\n" + comparison.to_string(index=False))

    # Effect size, absolute and relative
    gap, low, high = gap_with_interval(hits_a, size_a, hits_b, size_b)
    uplift, uplift_low, uplift_high = gap / totals.rate_a, low / totals.rate_a, high / totals.rate_a
    print(f"\nAbsolute difference B - A: {gap * 100:.2f} pp, 95% CI [{low * 100:.2f}, {high * 100:.2f}] pp "
          f"| includes zero: {low <= 0 <= high}")
    print(f"Relative lift of B over A: {uplift:.2%}, 95% CI [{uplift_low:.2%}, {uplift_high:.2%}] "
          f"| includes zero: {uplift_low <= 0 <= uplift_high}")
    print(f"In words: the true gain could be as small as {low * 100:.2f} pp or as large as {high * 100:.2f} pp; "
          f"the planned MDE of {SMALLEST_GAIN * 100:.0f} pp is {'inside' if low <= SMALLEST_GAIN <= high else 'outside'} the interval.")

    return SimpleNamespace(z=z_score, z_p=z_pvalue, chi_p=chi_pvalue, shuffle_p=shuffle_pvalue,
                           gap=gap, low=low, high=high, uplift=uplift)


# 5. Secondary metric and guardrails (Bonferroni family)
def analyse_secondary(data, buyers, basket_stats):
    print_header(f"5. SECONDARY METRIC AND GUARDRAILS (family alpha = {SIG_LEVEL} / 3 = {CORRECTED_LEVEL:.4f})")

    # Average order value among purchasers
    basket_a = buyers.loc[buyers["group"] == "A", "order_value_egp"].to_numpy()
    basket_b = buyers.loc[buyers["group"] == "B", "order_value_egp"].to_numpy()
    basket_test = stats.ttest_ind(basket_b, basket_a, equal_var=False)
    basket_ci = basket_test.confidence_interval(confidence_level=0.95)
    print(f"Average order value: A {basket_a.mean():.2f} EGP (n = {len(basket_a)}) | B {basket_b.mean():.2f} EGP "
          f"(n = {len(basket_b)})")
    print(f"  Welch t = {basket_test.statistic:.3f}, p = {basket_test.pvalue:.4f}, difference B - A = "
          f"{basket_b.mean() - basket_a.mean():.2f} EGP, 95% CI [{basket_ci.low:.2f}, {basket_ci.high:.2f}] | "
          f"{describe_significance(basket_test.pvalue, CORRECTED_LEVEL)}")

    # Bootstrap intervals for the medians
    for arm, amounts in [("A", basket_a), ("B", basket_b)]:
        resampled = stats.bootstrap((amounts,), np.median, n_resamples=10_000, confidence_level=0.95,
                                    method="percentile", rng=np.random.default_rng(RANDOM_STATE))
        print(f"  median order value {arm}: {basket_stats.loc[arm, 'median']:.2f} EGP, 95% bootstrap CI "
              f"[{resampled.confidence_interval.low:.2f}, {resampled.confidence_interval.high:.2f}]")

    # Guardrail 1: refunds
    returns_a, returns_b = buyers.groupby("group")["refunded"].sum()[["A", "B"]]
    orders_a, orders_b = len(basket_a), len(basket_b)
    return_z, return_p = pooled_ztest(returns_a, orders_a, returns_b, orders_b)
    return_gap, return_low, return_high = gap_with_interval(returns_a, orders_a, returns_b, orders_b)
    returns_failed = return_p < CORRECTED_LEVEL and return_gap > 0     # only a worse result counts
    print(f"\nRefund rate among converters: A {returns_a}/{orders_a} = {returns_a / orders_a:.2%} | "
          f"B {returns_b}/{orders_b} = {returns_b / orders_b:.2%}")
    print(f"  z = {return_z:.3f}, p = {return_p:.4f}, difference B - A = {return_gap * 100:.2f} pp, 95% CI "
          f"[{return_low * 100:.2f}, {return_high * 100:.2f}] pp | {describe_significance(return_p, CORRECTED_LEVEL)} | breached: {returns_failed}")

    # Guardrail 2: page speed
    speed_a = data.loc[data["group"] == "A", "page_load_seconds"].to_numpy()
    speed_b = data.loc[data["group"] == "B", "page_load_seconds"].to_numpy()
    speed_test = stats.ttest_ind(speed_b, speed_a, equal_var=False)
    speed_ci = speed_test.confidence_interval(confidence_level=0.95)
    speed_gap = speed_b.mean() - speed_a.mean()
    speed_failed = speed_test.pvalue < CORRECTED_LEVEL and speed_gap > 0
    print(f"\nPage-load time: A {speed_a.mean():.3f} s (n = {len(speed_a)}) | B {speed_b.mean():.3f} s (n = {len(speed_b)})")
    print(f"  Welch t = {speed_test.statistic:.3f}, p = {speed_test.pvalue:.3g}, difference B - A = {speed_gap:.3f} s, "
          f"95% CI [{speed_ci.low:.3f}, {speed_ci.high:.3f}] s ({speed_gap / speed_a.mean():.1%} slower) | "
          f"{describe_significance(speed_test.pvalue, CORRECTED_LEVEL)} | breached: {speed_failed}")

    return SimpleNamespace(basket_a=basket_a, basket_b=basket_b, basket_test=basket_test,
                           returns_a=returns_a, returns_b=returns_b, orders_a=orders_a, orders_b=orders_b,
                           return_z=return_z, return_p=return_p, return_low=return_low, return_high=return_high,
                           returns_failed=returns_failed, speed_a=speed_a, speed_b=speed_b,
                           speed_test=speed_test, speed_gap=speed_gap, speed_failed=speed_failed)


def plot_page_speed(guard):
    # Outline histograms so the two groups can overlap
    figure, axis = plt.subplots(figsize=(9, 4.8))
    edges = np.linspace(0, np.quantile(np.concatenate([guard.speed_a, guard.speed_b]), 0.995), 60)
    for arm, seconds in [("A", guard.speed_a), ("B", guard.speed_b)]:
        axis.hist(seconds, bins=edges, histtype="step", linewidth=2, color=PALETTE[arm],
                  label=f"{arm}: mean {seconds.mean():.3f} s (n = {len(seconds):,})")
    axis.set_xlabel("Page-load time (seconds)")
    axis.set_ylabel("Number of users")
    axis.set_title(f"B loads {guard.speed_gap:.3f} s slower on average: the page-load guardrail is "
                   f"{'breached' if guard.speed_failed else 'not breached'} (alpha {CORRECTED_LEVEL:.4f})")
    axis.legend(frameon=False)
    export_chart(figure, "chart5_load_time_per_group.png")


# 6. Power and false positive audit
def simulate_reject_rate(true_a, true_b, size, repeats):
    # Share of simulated experiments that come out significant
    wins = 0
    for _ in range(repeats):
        hits_a, hits_b = generator.binomial(size, true_a), generator.binomial(size, true_b)
        wins += chisquare_pvalue(hits_a, size, hits_b, size) < SIG_LEVEL
    return wins / repeats


def audit_power(data, totals):
    print_header("6. POWER AND FALSE POSITIVE AUDIT")
    planned_size = required_users_per_arm(BASE_RATE, BASE_RATE + SMALLEST_GAIN)

    # Show the unrounded sample size and the run length
    z_total = stats.norm.ppf(1 - SIG_LEVEL / 2) + stats.norm.ppf(0.80)
    middle_rate = BASE_RATE + SMALLEST_GAIN / 2
    print(f"Sample size before rounding up: {z_total ** 2 * 2 * middle_rate * (1 - middle_rate) / SMALLEST_GAIN ** 2:.2f}")
    daily_traffic = len(data) / TEST_LENGTH
    required_days = 2 * planned_size / daily_traffic
    print(f"Duration: {2 * planned_size} users / {daily_traffic:.1f} per day = {required_days:.1f} days -> "
          f"{int(np.ceil(required_days / 7))} weeks ({int(np.ceil(required_days / 7)) * 7} days)")
    print(f"Planned users per group: {planned_size} | check: halving the MDE needs "
          f"{required_users_per_arm(BASE_RATE, BASE_RATE + SMALLEST_GAIN / 2)} ({required_users_per_arm(BASE_RATE, BASE_RATE + SMALLEST_GAIN / 2) / planned_size:.2f} times)")

    # Simulate with and without a real effect
    hit_rate = simulate_reject_rate(BASE_RATE, BASE_RATE + SMALLEST_GAIN, planned_size, SIMULATION_COUNT)
    false_alarm = simulate_reject_rate(BASE_RATE, BASE_RATE, planned_size, SIMULATION_COUNT)
    print(f"Simulated power ({SIMULATION_COUNT} runs, 10% vs 11%, n = {planned_size} per group): {hit_rate:.3f} (target 0.80)")
    print(f"Simulated A/A false positive rate ({SIMULATION_COUNT} runs, 10% vs 10%): {false_alarm:.3f} (target 0.05)")
    print(f"In words: power {hit_rate:.3f} is close to the planned 0.80 and the A/A rate {false_alarm:.3f} is close to 0.05, "
          "so the test and its code behave as planned. With about "
          f"{min(totals.size_a, totals.size_b):,} users per group the real experiment has close to 80% power for a 1 pp gain, so a "
          "non-significant result would still leave a one-in-five chance of missing a real gain of that size.")


# 7. Peeking audit
def audit_peeking(data):
    print_header("7. PEEKING AUDIT")

    # P-value as it would have looked at the end of each day
    records = []
    for day in range(1, TEST_LENGTH + 1):
        so_far = data[data["visit_day"] <= day]
        tally = so_far.groupby("group")["converted"].agg(["sum", "count"])
        records.append({"day": day, "users": len(so_far),
                        "p_value": chisquare_pvalue(tally.loc["A", "sum"], tally.loc["A", "count"],
                                                    tally.loc["B", "sum"], tally.loc["B", "count"])})
    timeline = pd.DataFrame(records)
    print(timeline.round(4).to_string(index=False))
    dip_days = timeline.loc[timeline["p_value"] < SIG_LEVEL, "day"].tolist()
    print("Days with p below 0.05:", dip_days or "none")

    # Plot the running p-value
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(timeline["day"], timeline["p_value"], marker="o", color=PALETTE["B"], linewidth=2)
    axis.axhline(SIG_LEVEL, color="#c0392b", linestyle="--", label="alpha = 0.05")
    for day in dip_days:
        axis.annotate(f"day {day}", (day, timeline.loc[timeline["day"] == day, "p_value"].iloc[0]),
                      textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    axis.set_xticks(range(1, TEST_LENGTH + 1))
    axis.set_ylim(0, min(1, timeline["p_value"].max() + 0.1))
    axis.set_xlabel("Day of the test (users who visited up to that day)")
    axis.set_ylabel("Cumulative chi-square p-value")
    headline = f"p fell below 0.05 as early as day {dip_days[0]}" if dip_days else "p never fell below 0.05"
    axis.set_title(f"{headline}, but only the planned day-14 look counts (p = {timeline['p_value'].iloc[-1]:.4f})")
    axis.legend(frameon=False)
    export_chart(figure, "chart3_running_pvalue.png")

    # How often does daily checking declare a winner when there is none?
    per_arm_daily = len(data) // TEST_LENGTH // 2       # close to the real traffic per group
    wrong_calls = 0
    for _ in range(PEEK_RUN_COUNT):
        hits_a = np.cumsum(generator.binomial(per_arm_daily, BASE_RATE, TEST_LENGTH))
        hits_b = np.cumsum(generator.binomial(per_arm_daily, BASE_RATE, TEST_LENGTH))
        sizes = per_arm_daily * np.arange(1, TEST_LENGTH + 1)
        wrong_calls += any(chisquare_pvalue(hits_a[i], sizes[i], hits_b[i], sizes[i]) < SIG_LEVEL
                           for i in range(TEST_LENGTH))
    wrong_rate = wrong_calls / PEEK_RUN_COUNT
    print(f"\nA/A with 14 daily looks ({PEEK_RUN_COUNT} runs, {per_arm_daily} users per group per day, stop at the first "
          f"p < 0.05): false positive rate {wrong_rate:.3f}, against 0.05 with one look on day 14")


# 8. Exploratory segments: device
def explore_devices(data):
    print_header("8. EXPLORATORY SEGMENTS: DEVICE")
    records = []
    for device in ["mobile", "desktop"]:
        subset = data[data["device"] == device]
        tally = subset.groupby("group")["converted"].agg(["sum", "count"])
        gap, low, high = gap_with_interval(tally.loc["A", "sum"], tally.loc["A", "count"],
                                           tally.loc["B", "sum"], tally.loc["B", "count"])
        records.append({"device": device, "users_A": tally.loc["A", "count"], "users_B": tally.loc["B", "count"],
                        "conv_A": tally.loc["A", "sum"] / tally.loc["A", "count"],
                        "conv_B": tally.loc["B", "sum"] / tally.loc["B", "count"],
                        "diff_pp": gap * 100, "ci_low_pp": low * 100, "ci_high_pp": high * 100})
    by_device = pd.DataFrame(records)
    print(by_device.round(4).to_string(index=False))
    for item in by_device.itertuples():
        print(f"EXPLORATORY: on {item.device}, B converts {item.conv_B:.2%} (n = {item.users_B}) vs A {item.conv_A:.2%} "
              f"(n = {item.users_A}), a difference of {item.diff_pp:.2f} pp with 95% CI [{item.ci_low_pp:.2f}, {item.ci_high_pp:.2f}] pp "
              f"({'includes' if item.ci_low_pp <= 0 <= item.ci_high_pp else 'excludes'} zero).")
    print("EXPLORATORY: device was not in the plan, so these results cannot change the launch decision.")

    # Grouped bars per device
    figure, axis = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(by_device))
    for shift, arm in [(-0.2, "A"), (0.2, "B")]:
        rates = by_device[f"conv_{arm}"].to_numpy()
        sizes = by_device[f"users_{arm}"].to_numpy()
        margin = 1.96 * np.sqrt(rates * (1 - rates) / sizes)
        columns = axis.bar(positions + shift, rates, width=0.38, yerr=margin, capsize=6,
                           color=PALETTE[arm], label=f"Group {arm}")
        axis.bar_label(columns, labels=[f"{r:.1%}\nn = {k:,}" for r, k in zip(rates, sizes)], padding=10, fontsize=9)
    axis.set_xticks(positions, by_device["device"].str.capitalize())
    axis.set_ylim(0, 0.18)
    axis.yaxis.set_major_formatter(percent_axis)
    axis.set_xlabel("Device")
    axis.set_ylabel("Purchase conversion (% of users)")
    indexed = by_device.set_index("device")
    phone, computer = indexed.loc["mobile"], indexed.loc["desktop"]
    axis.set_title(f"EXPLORATORY: B's gain is clearer on mobile ({phone['diff_pp']:+.2f} pp) than on desktop "
                   f"({computer['diff_pp']:+.2f} pp)\nnot planned, not used for the decision")
    axis.legend(frameon=False)
    export_chart(figure, "chart4_rate_by_device.png")


# 9. Decision rule and business translation
def apply_decision(totals, main, guard):
    print_header("9. DECISION RULE (from AB_PLAN.md) AND BUSINESS TRANSLATION")
    clear_result = main.z_p < SIG_LEVEL and not (main.low <= 0 <= main.high)
    failed = [name for name, flag in [("refund rate", guard.returns_failed),
                                      ("page-load time", guard.speed_failed)] if flag]

    # Rules are checked in the planned order; the first match wins
    if failed:
        verdict, reason = "Do not launch", f"rule 1: guardrail breached ({', '.join(failed)})"
    elif clear_result and main.low > 0:
        verdict, reason = "Launch", "rule 2: significant gain, CI above 0, no guardrail breached"
    elif clear_result and main.high < 0:
        verdict, reason = "Do not launch", "rule 3: B converts significantly worse"
    elif main.high < SMALLEST_GAIN:
        verdict, reason = "Do not launch", "rule 4: not significant and the CI rules out the MDE"
    else:
        verdict, reason = "Extend the test", "rule 5: not significant, a gain of the MDE is still possible"
    print("Primary: p =", round(main.z_p, 4), "| CI [", round(main.low * 100, 2), ",", round(main.high * 100, 2), "] pp")
    print("Guardrails breached:", failed or "none")
    print("DECISION:", verdict, "|", reason)

    # Translate the effect into orders and revenue
    traffic = 100_000
    added_orders = main.gap * traffic
    print(f"\nExtra orders per {traffic:,} visitors: {added_orders:.0f} "
          f"(95% CI {main.low * traffic:.0f} to {main.high * traffic:.0f})")
    value_a = totals.rate_a * guard.basket_a.mean()
    value_b = totals.rate_b * guard.basket_b.mean()
    print(f"Revenue per visitor (descriptive): A {value_a:.2f} EGP | B {value_b:.2f} EGP | "
          f"difference {value_b - value_a:.2f} EGP ({value_b / value_a - 1:.1%}), about "
          f"{(value_b - value_a) * traffic:,.0f} EGP per {traffic:,} visitors")
    print(f"Average order value difference B - A: {guard.basket_b.mean() - guard.basket_a.mean():.2f} EGP "
          f"({describe_significance(guard.basket_test.pvalue, CORRECTED_LEVEL)}), so the revenue picture follows the extra orders, not bigger baskets.")

    return SimpleNamespace(verdict=verdict, reason=reason, value_a=value_a, value_b=value_b)


# 10. AI verification: prompt with aggregated numbers only
def show_ai_prompt(totals, guard):
    print_header("10. AI PROMPT (aggregated numbers only, no rows)")
    speed_a, speed_b = guard.speed_a, guard.speed_b
    message = (
        "We ran a 14-day A/B test of a grocery app checkout. Users were randomly assigned.\n"
        f"Group A (current three-step checkout): {totals.size_a:,} users, {totals.hits_a:,} purchases.\n"
        f"Group B (new one-page checkout): {totals.size_b:,} users, {totals.hits_b:,} purchases.\n"
        f"Refunds among purchasers: A {guard.returns_a} of {guard.orders_a:,}, B {guard.returns_b} of {guard.orders_b:,}.\n"
        f"Page-load time in seconds: A mean {speed_a.mean():.3f}, standard deviation {speed_a.std(ddof=1):.3f}, "
        f"n = {len(speed_a):,}; B mean {speed_b.mean():.3f}, standard deviation {speed_b.std(ddof=1):.3f}, n = {len(speed_b):,}.\n"
        "What is your conclusion about this test? Show the tests and the Python code you would use, "
        "and tell us whether we should launch B."
    )
    print(message)


# 11. AI verification: recompute every claim in the answer
def verify_ai_claims(totals, main, guard, outcome):
    print_header("11. AI CLAIMS CHECKED AGAINST OUR OWN RECOMPUTATION")
    speed_a, speed_b = guard.speed_a, guard.speed_b
    from_summary = stats.ttest_ind_from_stats(speed_b.mean(), speed_b.std(ddof=1), len(speed_b),
                                              speed_a.mean(), speed_a.std(ddof=1), len(speed_a), equal_var=False)
    revenue_shift = outcome.value_b / outcome.value_a - 1

    ledger = pd.DataFrame([
        {"claim": "Conversion A 9.93%, B 10.85%", "recomputed": f"A {totals.rate_a:.2%}, B {totals.rate_b:.2%}",
         "method": "conversions / users (section 4)", "verdict": "Accepted"},
        {"claim": "+0.92 pp, relative lift about 9.2%", "recomputed": f"{main.gap * 100:.2f} pp, lift {main.uplift:.2%}",
         "method": "difference and difference / rate A (section 4)", "verdict": "Accepted"},
        {"claim": "z about 2.60, p about 0.009, significant at 5%",
         "recomputed": f"z = {main.z:.4f}, p = {main.z_p:.4f}; chi-square p = {main.chi_p:.4f}; permutation p = {main.shuffle_p:.4f}",
         "method": "hand z-test, chi-square, 10,000-shuffle permutation (section 4)", "verdict": "Accepted"},
        {"claim": "95% CI about 0.23 to 1.61 pp", "recomputed": f"[{main.low * 100:.2f}, {main.high * 100:.2f}] pp",
         "method": "unpooled standard error (section 4)", "verdict": "Accepted"},
        {"claim": "Refunds 5.79% vs 5.88%, z about 0.11, p about 0.91",
         "recomputed": f"{guard.returns_a / guard.orders_a:.2%} vs {guard.returns_b / guard.orders_b:.2%}, z = {guard.return_z:.3f}, p = {guard.return_p:.4f}",
         "method": "two-proportion z-test among converters (section 5)", "verdict": "Accepted"},
        {"claim": "Refunds are not affected / unchanged",
         "recomputed": f"fail to reject at {CORRECTED_LEVEL:.4f}; 95% CI [{guard.return_low * 100:.2f}, {guard.return_high * 100:.2f}] pp",
         "method": "difference CI (section 5)", "verdict": "Corrected"},
        {"claim": "B 0.11 s (4.6%) slower, t about 7.7, p < 0.001",
         "recomputed": f"{guard.speed_gap:.3f} s ({guard.speed_gap / speed_a.mean():.1%}), t = {guard.speed_test.statistic:.3f}, "
                       f"p = {guard.speed_test.pvalue:.3g}; from summary stats t = {from_summary.statistic:.3f}",
         "method": "Welch t-test on raw data and from summary statistics (section 5)", "verdict": "Accepted"},
        {"claim": "The slower page load is negligible and unlikely to matter",
         "recomputed": f"significant at the family alpha {CORRECTED_LEVEL:.4f}: guardrail breached = {guard.speed_failed}",
         "method": "pre-written guardrail rule (AB_PLAN.md)", "verdict": "Rejected"},
        {"claim": "Launch the one-page checkout", "recomputed": f"{outcome.verdict} ({outcome.reason})",
         "method": "pre-written decision rule (section 9)", "verdict": "Rejected"},
        {"claim": "Roughly 9% more revenue if order value stays the same",
         "recomputed": f"order value B - A = {guard.basket_b.mean() - guard.basket_a.mean():.2f} EGP (p = {guard.basket_test.pvalue:.4f}); "
                       f"revenue per visitor {revenue_shift:+.1%} (descriptive)",
         "method": "Welch t-test on order value and revenue per visitor (sections 5 and 9)", "verdict": "Corrected"},
    ])
    assert ledger["verdict"].isin(["Accepted", "Corrected", "Rejected"]).all()
    with pd.option_context("display.max_colwidth", 120):
        print(ledger.to_string(index=False))
    print("\nVerdicts:", ledger["verdict"].value_counts().to_dict())
    print("Check of the inputs: every number in the prompt matches sections 3 to 5 above.")
    print(f"Wording: the answer tests both guardrails at 0.05; with the planned family alpha {CORRECTED_LEVEL:.4f} "
          f"refunds still fail to reject (p = {guard.return_p:.4f}) and page load is still significant (p = {guard.speed_test.pvalue:.3g}).")


# Run every step in report order
def main():
    data = load_and_clean()
    check_assignment(data)
    buyers, basket_stats, totals = describe_groups(data)
    plot_conversion(totals)
    plot_order_values(buyers, basket_stats)
    primary = analyse_conversion(data, totals)
    guard = analyse_secondary(data, buyers, basket_stats)
    plot_page_speed(guard)
    audit_power(data, totals)
    audit_peeking(data)
    explore_devices(data)
    outcome = apply_decision(totals, primary, guard)
    show_ai_prompt(totals, guard)
    verify_ai_claims(totals, primary, guard, outcome)


if __name__ == "__main__":
    main()