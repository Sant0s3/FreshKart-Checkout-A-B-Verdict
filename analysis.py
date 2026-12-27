"""Checkout experiment evaluator: integrity checks, inference, peeking audit, and AI claim ledger."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats

# Constants and styling
BASE_FOLDER = Path(__file__).resolve().parent
DATA_FILE = BASE_FOLDER / "checkout_ab_test.csv"
PLOT_FOLDER = BASE_FOLDER / "figures"

RNG_SEED = 42
ALPHA = 0.05
BONFERRONI_CUTOFF = ALPHA / 3.0  # order value, refunds, latency
MIN_LIFT = 0.01
REF_CONV = 0.10
PERM_ITERS = 10_000
MC_RUNS = 4_000
PEEK_RUNS = 1_000
WINDOW_DAYS = 14

# Figures stated in the AI assistant's answer. These must match the verbatim answer in the AI log.
AI_CLAIMS = {
    "rate_a": 0.0993, "rate_b": 0.1085,
    "gap_pp": 0.92, "lift": 0.092,
    "z": 2.60, "p": 0.009,
    "ci_low_pp": 0.23, "ci_high_pp": 1.61,
    "refund_a": 0.0579, "refund_b": 0.0588, "refund_z": 0.11, "refund_p": 0.91,
    "delay_s": 0.11, "delay_rel": 0.046, "delay_t": 7.7, "delay_p_max": 0.001,
    "revenue_gain": 0.09,
}

ARM_COLORS = {"A": "#7f8c8d", "B": "#1f6feb"}
AXIS_PCT = FuncFormatter(lambda v, _: f"{v:.0%}")
FIGURE_FILES = {
    "conversion": "variant_conversion_ci.png",
    "orders": "order_value_distributions.png",
    "latency": "latency_profiles.png",
    "pvalue": "cumulative_pvalue_curve.png",
    "devices": "device_split_conversion.png",
}

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
plt.rcParams["text.parse_math"] = False


@dataclass(frozen=True)
class IOConfig:
    dataset_path: Path
    output_dir: Path


# Output helpers
def section_banner(title: str) -> None:
    line = "-" * 70
    print(f"\n{line}\n{title}\n{line}")


def write_png(fig: plt.Figure, out_dir: Path, key: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / FIGURE_FILES[key], dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{FIGURE_FILES[key]}")


def format_decision(p_val: float, cutoff: float) -> str:
    return f"reject H0 at {cutoff:.4f}" if p_val < cutoff else f"retain H0 at {cutoff:.4f}"


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)


# Statistical formulas
def estimate_arm_size(p_base: float, p_variant: float, alpha: float = ALPHA, power: float = 0.80) -> int:
    z_sum = stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(power)
    p_avg = 0.5 * (p_base + p_variant)
    return int(np.ceil(z_sum**2 * 2.0 * p_avg * (1.0 - p_avg) / (p_variant - p_base) ** 2))


def pooled_prop_z(c_a: int, n_a: int, c_b: int, n_b: int) -> tuple[float, float]:
    p_bar = (c_a + c_b) / (n_a + n_b)
    se = np.sqrt(p_bar * (1.0 - p_bar) * (1.0 / n_a + 1.0 / n_b))
    z = (c_b / n_b - c_a / n_a) / se
    return float(z), float(2.0 * stats.norm.sf(abs(z)))


def unpooled_diff_ci(c_a: int, n_a: int, c_b: int, n_b: int) -> tuple[float, float, float]:
    r_a, r_b = c_a / n_a, c_b / n_b
    pad = stats.norm.ppf(0.975) * np.sqrt(r_a * (1.0 - r_a) / n_a + r_b * (1.0 - r_b) / n_b)
    diff = r_b - r_a
    return float(diff), float(diff - pad), float(diff + pad)


def contingency_p(c_a: int, n_a: int, c_b: int, n_b: int) -> float:
    table = [[c_a, n_a - c_a], [c_b, n_b - c_b]]
    return float(stats.chi2_contingency(table, correction=False)[1])


# Figures
def draw_conversion_plot(counts, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    rates = np.array([counts.rate_a, counts.rate_b])
    sizes = np.array([counts.size_a, counts.size_b])
    err = stats.norm.ppf(0.975) * np.sqrt(rates * (1 - rates) / sizes)
    bars = ax.bar(["A: multi-step", "B: single-page"], rates, yerr=err, capsize=8,
                  color=[ARM_COLORS["A"], ARM_COLORS["B"]], width=0.55)
    ax.bar_label(bars, labels=[f"{r:.2%}\n(n = {n:,})" for r, n in zip(rates, sizes)], padding=14)
    ax.set_ylim(0, 0.16)
    ax.yaxis.set_major_formatter(AXIS_PCT)
    ax.set_xlabel("Checkout variant")
    ax.set_ylabel("Conversion share")
    ax.set_title(f"B lift over A: {(rates[1] - rates[0]) * 100:.2f} pp\n(95% Wald intervals, day 14)")
    style_axes(ax)
    write_png(fig, out_dir, "conversion")


def draw_order_histograms(buyers: pd.DataFrame, order_tbl: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    bins = np.linspace(0, buyers["order_value_egp"].quantile(0.995), 50)
    for ax, arm in zip(axes, ["A", "B"]):
        vals = buyers.loc[buyers["group"] == arm, "order_value_egp"]
        ax.hist(vals, bins=bins, color=ARM_COLORS[arm], alpha=0.9)
        ax.axvline(vals.median(), color="#222222", linestyle="--",
                   label=f"median {order_tbl.loc[arm, 'median']:.2f} EGP")
        ax.set_title(f"Arm {arm} (n = {len(vals):,} buyers)")
        ax.set_xlabel("Basket value (EGP)")
        ax.legend(frameon=False)
        style_axes(ax)
    axes[0].set_ylabel("Order count")
    fig.suptitle(f"Basket skew across variants (truncated above {bins[-1]:,.0f} EGP)", fontsize=13)
    fig.tight_layout()
    write_png(fig, out_dir, "orders")


def draw_latency_histograms(guard, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    upper = np.quantile(np.concatenate([guard.speed_a, guard.speed_b]), 0.995)
    bins = np.linspace(0, upper, 60)
    for arm, vals in [("A", guard.speed_a), ("B", guard.speed_b)]:
        ax.hist(vals, bins=bins, histtype="step", linewidth=2, color=ARM_COLORS[arm],
                label=f"{arm}: mean {vals.mean():.3f} s (n = {len(vals):,})")
    ax.set_xlabel("Load duration (s)")
    ax.set_ylabel("Sessions")
    status = "breached" if guard.speed_failed else "within limit"
    ax.set_title(f"Latency delta B - A: {guard.speed_gap:.3f} s ({status}, alpha={BONFERRONI_CUTOFF:.4f})")
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, "latency")


def draw_pvalue_trajectory(timeline: pd.DataFrame, hits: list[int], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(timeline["day"], timeline["p_value"], marker="o", color=ARM_COLORS["B"], linewidth=2)
    ax.axhline(ALPHA, color="#c0392b", linestyle="--", label="alpha = 0.05")
    for day in hits:
        y_val = timeline.loc[timeline["day"] == day, "p_value"].iloc[0]
        ax.annotate(f"d{day}", (day, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(1, WINDOW_DAYS + 1))
    ax.set_ylim(0, min(1.0, float(timeline["p_value"].max()) + 0.1))
    ax.set_xlabel("Elapsed day")
    ax.set_ylabel("Cumulative chi-square p")
    prefix = f"First p < 0.05 at day {hits[0]}" if hits else "No day with p < 0.05"
    ax.set_title(f"{prefix} | Day-14 p = {timeline['p_value'].iloc[-1]:.4f}")
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, "pvalue")


def draw_device_bars(seg: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    pos = np.arange(len(seg))
    for offset, arm in [(-0.2, "A"), (0.2, "B")]:
        rates = seg[f"conv_{arm}"].to_numpy()
        sizes = seg[f"users_{arm}"].to_numpy()
        ci = stats.norm.ppf(0.975) * np.sqrt(rates * (1.0 - rates) / sizes)
        bars = ax.bar(pos + offset, rates, width=0.38, yerr=ci, capsize=6, color=ARM_COLORS[arm], label=f"Arm {arm}")
        ax.bar_label(bars, labels=[f"{r:.1%}\nn = {n:,}" for r, n in zip(rates, sizes)], padding=10, fontsize=9)
    ax.set_xticks(pos, seg["device"].str.capitalize())
    ax.set_ylim(0, 0.18)
    ax.yaxis.set_major_formatter(AXIS_PCT)
    ax.set_xlabel("Client platform")
    ax.set_ylabel("Conversion share")
    diffs = seg.set_index("device")["diff_pp"]
    ax.set_title(f"EXPLORATORY: mobile {diffs['mobile']:+.2f} pp vs desktop {diffs['desktop']:+.2f} pp\n"
                 "Non-confirmatory breakdown; excluded from launch gate")
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, "devices")


# Analysis stages
def audit_records(csv_path: Path) -> pd.DataFrame:
    section_banner("STAGE 1: DATA INTEGRITY")
    src = pd.read_csv(csv_path)
    print("Dimensions:", src.shape)
    print(f"\nTypes:\n{src.dtypes.to_string()}")
    print(f"\nNull counts:\n{src.isna().sum().to_string()}")
    dups = int(src.duplicated().sum())
    print("\nExact duplicate rows:", dups)
    print("Repeated user_id rows:", int(src["user_id"].duplicated().sum()))

    unconverted = src["converted"] == 0
    anomalies = {
        "order amount without conversion": int((unconverted & (src["order_value_egp"] != 0)).sum()),
        "refund without conversion": int((unconverted & (src["refunded"] == 1)).sum()),
        "negative load time": int((src["page_load_seconds"] < 0).sum()),
        "converted row with non-positive order": int(((src["converted"] == 1) & (src["order_value_egp"] <= 0)).sum()),
    }
    print("\nInvariant checks:")
    for label, count in anomalies.items():
        print(f"  {label}: {count}")

    clean = src.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"\nAction: removed {dups} duplicate log rows (first occurrence retained).")
    print(f"Rows with invariant violations: {sum(anomalies.values())}")
    print("Post-clean shape:", clean.shape, "| distinct users:", int(clean["user_id"].nunique()))
    assert len(clean) == len(src) - dups and clean["user_id"].is_unique
    return clean


def audit_randomization(df: pd.DataFrame) -> None:
    section_banner("STAGE 2: SRM & COVARIATE BALANCE")
    arm_counts = df["group"].value_counts().sort_index()
    srm = stats.chisquare(arm_counts.to_numpy())
    print("Arm sizes:", arm_counts.to_dict())
    print(f"SRM chi2={srm.statistic:.3f}, p={srm.pvalue:.4f}")
    print("Status: 50/50 split holds." if srm.pvalue >= 0.01 else "Status: SRM alert; halt verdict.")

    balance = stats.chi2_contingency(pd.crosstab(df["group"], df["device"]))
    shares = pd.crosstab(df["group"], df["device"], normalize="index")
    print(f"\nDevice proportions:\n{shares.round(4).to_string()}")
    print(f"Balance chi2={balance.statistic:.3f}, dof={balance.dof}, p={balance.pvalue:.4f}")
    print("Status: balanced across arms." if balance.pvalue >= ALPHA else "Status: imbalance detected.")


def compute_summaries(df: pd.DataFrame):
    section_banner("STAGE 3: DESCRIPTIVE METRICS")
    buyers = df[df["converted"] == 1]
    tbl = df.groupby("group").agg(users=("user_id", "count"), conversions=("converted", "sum"))
    tbl["conversion_rate"] = (tbl["conversions"] / tbl["users"]).round(4)
    orders = buyers.groupby("group")["order_value_egp"].agg(["mean", "median", "std", "skew"]).round(2)
    print(tbl.join(orders.add_prefix("order_")).to_string())
    print(f"\nLatency summary (s):\n{df.groupby('group')['page_load_seconds'].describe().round(3).to_string()}")

    counts = SimpleNamespace(
        hits_a=int(tbl.loc["A", "conversions"]), size_a=int(tbl.loc["A", "users"]),
        hits_b=int(tbl.loc["B", "conversions"]), size_b=int(tbl.loc["B", "users"]),
    )
    counts.rate_a = counts.hits_a / counts.size_a
    counts.rate_b = counts.hits_b / counts.size_b
    return buyers, orders, counts


def evaluate_conversion(df: pd.DataFrame, counts, rng: np.random.Generator):
    section_banner("STAGE 4: PRIMARY CONVERSION TESTS")
    ka, na, kb, nb = counts.hits_a, counts.size_a, counts.hits_b, counts.size_b
    print(f"A: {ka}/{na} ({counts.rate_a:.4%}) | B: {kb}/{nb} ({counts.rate_b:.4%})")

    z_stat, z_p = pooled_prop_z(ka, na, kb, nb)
    p_pool = (ka + kb) / (na + nb)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / na + 1.0 / nb))
    print(f"Pooled p={p_pool:.5f} | SE={se_pool:.5f} | z={z_stat:.4f} | p={z_p:.4f}")
    chi2_val, chi2_p, _, _ = stats.chi2_contingency([[ka, na - ka], [kb, nb - kb]], correction=False)
    assert np.isclose(chi2_val, z_stat**2)

    conv = df["converted"].to_numpy()
    flag_b = (df["group"] == "B").to_numpy()
    observed = conv[flag_b].mean() - conv[~flag_b].mean()
    null_gaps = np.empty(PERM_ITERS)
    for i in range(PERM_ITERS):
        perm = rng.permutation(conv)
        null_gaps[i] = perm[flag_b].mean() - perm[~flag_b].mean()
    perm_p = float(np.mean(np.abs(null_gaps) >= abs(observed)))

    table = pd.DataFrame({
        "estimator": ["pooled z", "pearson chi2", f"permutation ({PERM_ITERS})"],
        "stat": [round(z_stat, 4), round(chi2_val, 4), round(observed, 5)],
        "p_value": [round(z_p, 4), round(chi2_p, 4), round(perm_p, 4)],
    })
    table["verdict_0.05"] = np.where(table["p_value"] < ALPHA, "reject H0", "retain H0")
    print(f"\n{table.to_string(index=False)}")

    gap, low, high = unpooled_diff_ci(ka, na, kb, nb)
    uplift = gap / counts.rate_a
    print(f"\nDelta B - A: {gap * 100:.2f} pp, 95% CI [{low * 100:.2f}, {high * 100:.2f}] pp")
    print(f"Relative lift: {uplift:.2%}, approx. 95% CI [{low / counts.rate_a:.2%}, {high / counts.rate_a:.2%}]")
    print(f"MDE ({MIN_LIFT * 100:.0f} pp) within CI: {low <= MIN_LIFT <= high}")
    return SimpleNamespace(z=z_stat, z_p=z_p, chi_p=chi2_p, shuffle_p=perm_p, gap=gap, low=low, high=high, uplift=uplift)


def evaluate_secondary_and_guardrails(df, buyers, order_tbl, rng: np.random.Generator):
    section_banner(f"STAGE 5: SECONDARY & GUARDRAILS (Bonferroni alpha={BONFERRONI_CUTOFF:.4f})")

    ord_a = buyers.loc[buyers["group"] == "A", "order_value_egp"].to_numpy()
    ord_b = buyers.loc[buyers["group"] == "B", "order_value_egp"].to_numpy()
    ord_t = stats.ttest_ind(ord_b, ord_a, equal_var=False)
    ord_ci = ord_t.confidence_interval(confidence_level=0.95)
    print(f"AOV: A={ord_a.mean():.2f} EGP (n={len(ord_a)}) | B={ord_b.mean():.2f} EGP (n={len(ord_b)})")
    print(f"  Welch t={ord_t.statistic:.3f}, p={ord_t.pvalue:.4f}, delta={ord_b.mean() - ord_a.mean():.2f} EGP "
          f"[{ord_ci.low:.2f}, {ord_ci.high:.2f}] | {format_decision(ord_t.pvalue, BONFERRONI_CUTOFF)}")

    for arm, values in [("A", ord_a), ("B", ord_b)]:
        seed = int(rng.integers(0, 2**31 - 1))
        boot = stats.bootstrap((values,), np.median, n_resamples=10_000, confidence_level=0.95,
                               method="percentile", rng=np.random.default_rng(seed))
        ci = boot.confidence_interval
        print(f"  median EGP {arm}: {order_tbl.loc[arm, 'median']:.2f} [{ci.low:.2f}, {ci.high:.2f}]")

    refunds = buyers.groupby("group")["refunded"].sum()
    ra, rb = int(refunds["A"]), int(refunds["B"])
    na, nb = len(ord_a), len(ord_b)
    rz, rp = pooled_prop_z(ra, na, rb, nb)
    rgap, rlo, rhi = unpooled_diff_ci(ra, na, rb, nb)
    r_fail = bool(rp < BONFERRONI_CUTOFF and rgap > 0)
    print(f"\nRefunds: A={ra}/{na} ({ra / na:.2%}) | B={rb}/{nb} ({rb / nb:.2%})")
    print(f"  z={rz:.3f}, p={rp:.4f}, delta={rgap * 100:.2f} pp [{rlo * 100:.2f}, {rhi * 100:.2f}] pp "
          f"| {format_decision(rp, BONFERRONI_CUTOFF)} | breached={r_fail}")

    lat_a = df.loc[df["group"] == "A", "page_load_seconds"].to_numpy()
    lat_b = df.loc[df["group"] == "B", "page_load_seconds"].to_numpy()
    lat_t = stats.ttest_ind(lat_b, lat_a, equal_var=False)
    lat_ci = lat_t.confidence_interval(confidence_level=0.95)
    lgap = float(lat_b.mean() - lat_a.mean())
    l_fail = bool(lat_t.pvalue < BONFERRONI_CUTOFF and lgap > 0)
    print(f"\nLatency: A={lat_a.mean():.3f} s (n={len(lat_a)}) | B={lat_b.mean():.3f} s (n={len(lat_b)})")
    print(f"  Welch t={lat_t.statistic:.3f}, p={lat_t.pvalue:.3g}, delta={lgap:.3f} s "
          f"[{lat_ci.low:.3f}, {lat_ci.high:.3f}] s ({lgap / lat_a.mean():.1%}) "
          f"| {format_decision(lat_t.pvalue, BONFERRONI_CUTOFF)} | breached={l_fail}")

    return SimpleNamespace(
        basket_a=ord_a, basket_b=ord_b, basket_test=ord_t,
        returns_a=ra, returns_b=rb, orders_a=na, orders_b=nb,
        return_z=rz, return_p=rp, return_low=rlo, return_high=rhi, returns_failed=r_fail,
        speed_a=lat_a, speed_b=lat_b, speed_test=lat_t, speed_gap=lgap, speed_failed=l_fail,
    )


def run_mc_rejection(p_a: float, p_b: float, n_arm: int, runs: int, rng: np.random.Generator) -> float:
    hits = 0
    for _ in range(runs):
        ca = int(rng.binomial(n_arm, p_a))
        cb = int(rng.binomial(n_arm, p_b))
        hits += contingency_p(ca, n_arm, cb, n_arm) < ALPHA
    return hits / runs


def audit_power_and_fpr(df: pd.DataFrame, counts, rng: np.random.Generator) -> None:
    section_banner("STAGE 6: POWER & TYPE-I SIMULATION")
    n_req = estimate_arm_size(REF_CONV, REF_CONV + MIN_LIFT)
    z_sum = stats.norm.ppf(1.0 - ALPHA / 2.0) + stats.norm.ppf(0.80)
    p_mid = REF_CONV + MIN_LIFT / 2.0
    print(f"Raw n/arm: {z_sum**2 * 2.0 * p_mid * (1.0 - p_mid) / MIN_LIFT**2:.2f}")
    daily_rate = len(df) / WINDOW_DAYS
    days_needed = 2 * n_req / daily_rate
    weeks = int(np.ceil(days_needed / 7.0))
    print(f"Horizon: {2 * n_req} / {daily_rate:.1f}/day = {days_needed:.1f} d -> {weeks} wk ({weeks * 7} d)")

    half_n = estimate_arm_size(REF_CONV, REF_CONV + MIN_LIFT / 2.0)
    print(f"Planned n/arm={n_req} | half-MDE n/arm={half_n} ({half_n / n_req:.2f}x)")

    power = run_mc_rejection(REF_CONV, REF_CONV + MIN_LIFT, n_req, MC_RUNS, rng)
    fpr = run_mc_rejection(REF_CONV, REF_CONV, n_req, MC_RUNS, rng)
    print(f"Power ({MC_RUNS} runs, 10% vs 11%): {power:.3f} | A/A FPR: {fpr:.3f}")
    print(f"A true 1 pp lift would be missed in about {1 - power:.0%} of tests of this size.")
    print(f"Observed min arm size: {min(counts.size_a, counts.size_b):,}")


def audit_peeking(df: pd.DataFrame, out_dir: Path, rng: np.random.Generator) -> None:
    section_banner("STAGE 7: SEQUENTIAL PEEKING AUDIT")
    rows = []
    for day in range(1, WINDOW_DAYS + 1):
        sub = df[df["visit_day"] <= day]
        agg = sub.groupby("group")["converted"].agg(["sum", "count"])
        p_value = contingency_p(int(agg.loc["A", "sum"]), int(agg.loc["A", "count"]),
                                int(agg.loc["B", "sum"]), int(agg.loc["B", "count"]))
        rows.append({"day": day, "users": len(sub), "p_value": p_value})
    timeline = pd.DataFrame(rows)
    print(timeline.round(4).to_string(index=False))
    hits = timeline.loc[timeline["p_value"] < ALPHA, "day"].tolist()
    print("Days with p < 0.05:", hits or "none")
    draw_pvalue_trajectory(timeline, hits, out_dir)

    day_arm = len(df) // WINDOW_DAYS // 2
    sizes = day_arm * np.arange(1, WINDOW_DAYS + 1)
    triggered = 0
    for _ in range(PEEK_RUNS):
        ca = np.cumsum(rng.binomial(day_arm, REF_CONV, WINDOW_DAYS))
        cb = np.cumsum(rng.binomial(day_arm, REF_CONV, WINDOW_DAYS))
        triggered += any(
            contingency_p(int(ca[i]), int(sizes[i]), int(cb[i]), int(sizes[i])) < ALPHA for i in range(WINDOW_DAYS)
        )
    print(f"Optional stopping FPR ({PEEK_RUNS} A/A runs, {day_arm}/arm/day): {triggered / PEEK_RUNS:.3f}")


def explore_device_slices(df: pd.DataFrame, out_dir: Path) -> None:
    section_banner("STAGE 8: EXPLORATORY DEVICE SLICES")
    records = []
    for platform in ["mobile", "desktop"]:
        agg = df[df["device"] == platform].groupby("group")["converted"].agg(["sum", "count"])
        ka, na = int(agg.loc["A", "sum"]), int(agg.loc["A", "count"])
        kb, nb = int(agg.loc["B", "sum"]), int(agg.loc["B", "count"])
        gap, low, high = unpooled_diff_ci(ka, na, kb, nb)
        records.append({"device": platform, "users_A": na, "users_B": nb, "conv_A": ka / na, "conv_B": kb / nb,
                        "diff_pp": gap * 100, "ci_low_pp": low * 100, "ci_high_pp": high * 100})
    seg = pd.DataFrame(records)
    for row in seg.itertuples():
        zero = "covers 0" if row.ci_low_pp <= 0 <= row.ci_high_pp else "excludes 0"
        print(f"EXPLORATORY [{row.device}]: B={row.conv_B:.2%} (n={row.users_B:,}) vs "
              f"A={row.conv_A:.2%} (n={row.users_A:,}) "
              f"({row.diff_pp:+.2f} pp, [{row.ci_low_pp:.2f}, {row.ci_high_pp:.2f}], {zero})")
    draw_device_bars(seg, out_dir)


def resolve_verdict(counts, conv, guard):
    section_banner("STAGE 9: LAUNCH GATE & REVENUE TRANSLATION")
    significant = conv.z_p < ALPHA
    tripped = [name for name, failed in [("refunds", guard.returns_failed), ("latency", guard.speed_failed)] if failed]

    if tripped:
        verdict, note = "Do not launch", f"gate 1: guardrail tripped ({', '.join(tripped)})"
    elif significant and conv.low > 0:
        verdict, note = "Launch", "gate 2: positive lift, CI > 0, guardrails clear"
    elif significant and conv.high < 0:
        verdict, note = "Do not launch", "gate 3: negative lift"
    elif conv.high < MIN_LIFT:
        verdict, note = "Do not launch", "gate 4: CI below MDE"
    else:
        verdict, note = "Extend the test", "gate 5: inconclusive with MDE still plausible"

    print(f"Primary p={conv.z_p:.4f} | CI [{conv.low * 100:.2f}, {conv.high * 100:.2f}] pp")
    print("Tripped guardrails:", tripped or "none")
    print("VERDICT:", verdict, "|", note)

    scale = 100_000
    print(f"Orders per {scale:,}: {conv.gap * scale:.0f} [{conv.low * scale:.0f}, {conv.high * scale:.0f}]")
    rpv_a = counts.rate_a * guard.basket_a.mean()
    rpv_b = counts.rate_b * guard.basket_b.mean()
    print(f"RPV (descriptive): A={rpv_a:.2f} | B={rpv_b:.2f} | delta={rpv_b - rpv_a:.2f} "
          f"({rpv_b / rpv_a - 1:.1%}, {(rpv_b - rpv_a) * scale:,.0f} EGP/{scale:,})")
    print(f"AOV delta B - A: {guard.basket_b.mean() - guard.basket_a.mean():.2f} EGP "
          f"({format_decision(guard.basket_test.pvalue, BONFERRONI_CUTOFF)})")
    return SimpleNamespace(verdict=verdict, reason=note, value_a=rpv_a, value_b=rpv_b)


def build_llm_prompt(counts, guard) -> None:
    section_banner("STAGE 10: AGGREGATED LLM PROMPT")
    sa, sb = guard.speed_a, guard.speed_b
    print(
        "14-day randomized grocery checkout experiment (aggregate stats only).\n"
        f"Arm A: {counts.size_a:,} users, {counts.hits_a:,} purchases.\n"
        f"Arm B: {counts.size_b:,} users, {counts.hits_b:,} purchases.\n"
        f"Refunds/buyers: A {guard.returns_a}/{guard.orders_a:,}, B {guard.returns_b}/{guard.orders_b:,}.\n"
        f"Load time (s): A mean={sa.mean():.3f} sd={sa.std(ddof=1):.3f} n={len(sa):,}; "
        f"B mean={sb.mean():.3f} sd={sb.std(ddof=1):.3f} n={len(sb):,}.\n"
        "Provide tests, Python snippets, and a launch verdict."
    )


def check_numbers(pairs: list[tuple[float, float, float]]) -> str:
    """Accept a claim only if every (claimed, computed, tolerance) triple agrees."""
    ok = all(abs(claimed - computed) <= tol for claimed, computed, tol in pairs)
    return "Accepted" if ok else "Corrected"


def audit_llm_claims(counts, conv, guard, outcome) -> None:
    section_banner("STAGE 11: LLM CLAIM VERIFICATION")
    c = AI_CLAIMS
    refund_a = guard.returns_a / guard.orders_a
    refund_b = guard.returns_b / guard.orders_b
    delay_rel = guard.speed_gap / guard.speed_a.mean()
    rpv_shift = outcome.value_b / outcome.value_a - 1.0
    aov_gap = guard.basket_b.mean() - guard.basket_a.mean()

    delay_verdict = check_numbers([
        (c["delay_s"], guard.speed_gap, 0.005),
        (c["delay_rel"], delay_rel, 0.0005),
        (c["delay_t"], guard.speed_test.statistic, 0.05),
    ])
    if guard.speed_test.pvalue >= c["delay_p_max"]:
        delay_verdict = "Corrected"

    # (claim, recomputed evidence, method, verdict)
    rows = [
        (
            f"Conversion A {c['rate_a']:.2%}, B {c['rate_b']:.2%}",
            f"A {counts.rate_a:.2%}, B {counts.rate_b:.2%}",
            "Purchases / assigned users",
            check_numbers([(c["rate_a"], counts.rate_a, 5e-5), (c["rate_b"], counts.rate_b, 5e-5)]),
        ),
        (
            f"+{c['gap_pp']:.2f} pp, relative lift {c['lift']:.1%}",
            f"{conv.gap * 100:.2f} pp, lift {conv.uplift:.2%}",
            "Difference and ratio of rates",
            check_numbers([(c["gap_pp"], conv.gap * 100, 0.005), (c["lift"], conv.uplift, 0.0005)]),
        ),
        (
            f"z {c['z']:.2f}, p {c['p']:.3f}",
            f"z={conv.z:.4f}, p={conv.z_p:.4f}, chi2_p={conv.chi_p:.4f}, perm_p={conv.shuffle_p:.4f}",
            "z-test, chi-square, permutation",
            check_numbers([(c["z"], conv.z, 0.005), (c["p"], conv.z_p, 0.0005)]),
        ),
        (
            f"95% CI {c['ci_low_pp']:.2f} to {c['ci_high_pp']:.2f} pp",
            f"[{conv.low * 100:.2f}, {conv.high * 100:.2f}] pp",
            "Unpooled Wald interval",
            check_numbers([(c["ci_low_pp"], conv.low * 100, 0.005), (c["ci_high_pp"], conv.high * 100, 0.005)]),
        ),
        (
            f"Refunds {c['refund_a']:.2%} vs {c['refund_b']:.2%}, z {c['refund_z']}, p {c['refund_p']}",
            f"{refund_a:.2%} vs {refund_b:.2%}, z={guard.return_z:.3f}, p={guard.return_p:.4f}",
            "Two-proportion z-test on buyers",
            check_numbers([
                (c["refund_a"], refund_a, 5e-5), (c["refund_b"], refund_b, 5e-5),
                (c["refund_z"], guard.return_z, 0.005), (c["refund_p"], guard.return_p, 0.005),
            ]),
        ),
        (
            "Refunds unaffected",
            f"CI [{guard.return_low * 100:.2f}, {guard.return_high * 100:.2f}] pp; equivalence not tested",
            "Refund difference interval",
            # Non-significance never shows equivalence, so the claim cannot be accepted.
            "Rejected" if guard.returns_failed else "Corrected",
        ),
        (
            f"B {c['delay_s']:.2f} s ({c['delay_rel']:.1%}) slower, t {c['delay_t']}, p < {c['delay_p_max']}",
            f"{guard.speed_gap:.3f} s ({delay_rel:.1%}), t={guard.speed_test.statistic:.3f}, "
            f"p={guard.speed_test.pvalue:.3g}",
            "Welch t-test",
            delay_verdict,
        ),
        (
            "Latency slowdown negligible",
            f"guardrail breached={guard.speed_failed} at alpha={BONFERRONI_CUTOFF:.4f}",
            "Latency guardrail rule",
            "Rejected" if guard.speed_failed else "Corrected",
        ),
        (
            "Launch variant B",
            f"{outcome.verdict} ({outcome.reason})",
            "Launch decision rule (stage 9)",
            "Accepted" if outcome.verdict == "Launch" else "Rejected",
        ),
        (
            f"About {c['revenue_gain']:.0%} revenue gain at constant order value",
            f"AOV diff={aov_gap:.2f} EGP (p={guard.basket_test.pvalue:.4f}); "
            f"RPV shift={rpv_shift:+.1%} (descriptive)",
            "Welch test on AOV, revenue per visitor",
            check_numbers([(c["revenue_gain"], rpv_shift, 0.01)]),
        ),
    ]
    ledger = pd.DataFrame(rows, columns=["claim", "recomputed", "method", "verdict"])
    with pd.option_context("display.max_colwidth", 120):
        print(ledger.to_string(index=False))
    print("\nCounts:", ledger["verdict"].value_counts().to_dict())


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FreshKart checkout A/B dataset.")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="Input CSV file")
    parser.add_argument("--figures-dir", type=Path, default=PLOT_FOLDER, help="Output directory for PNG figures")
    parser.add_argument("--seed", type=int, default=RNG_SEED, help="Seed for RNG draws")
    return parser.parse_args()


def execute(io_cfg: IOConfig, seed: int = RNG_SEED) -> None:
    rng = np.random.default_rng(seed)
    clean = audit_records(io_cfg.dataset_path)
    audit_randomization(clean)
    buyers, order_tbl, counts = compute_summaries(clean)

    draw_conversion_plot(counts, io_cfg.output_dir)
    draw_order_histograms(buyers, order_tbl, io_cfg.output_dir)

    conv = evaluate_conversion(clean, counts, rng)
    guard = evaluate_secondary_and_guardrails(clean, buyers, order_tbl, rng)
    draw_latency_histograms(guard, io_cfg.output_dir)

    audit_power_and_fpr(clean, counts, rng)
    audit_peeking(clean, io_cfg.output_dir, rng)
    explore_device_slices(clean, io_cfg.output_dir)
    outcome = resolve_verdict(counts, conv, guard)
    build_llm_prompt(counts, guard)
    audit_llm_claims(counts, conv, guard, outcome)


if __name__ == "__main__":
    args = parse_cli()
    execute(IOConfig(dataset_path=args.input, output_dir=args.figures_dir), seed=args.seed)
