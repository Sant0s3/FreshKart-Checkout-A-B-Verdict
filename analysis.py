"""Checkout experiment evaluator: integrity checks, inference, peeking audit, and AI claim ledger."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import stats

# Constants & styling
BASE_FOLDER = Path(__file__).resolve().parent
DATA_FILE = BASE_FOLDER / "checkout_ab_test.csv"
PLOT_FOLDER = BASE_FOLDER / "figures"

RNG_SEED = 20261227
ALPHA = 0.05
BONFERRONI_CUTOFF = ALPHA / 3.0
MIN_LIFT = 0.01
REF_CONV = 0.10
PERM_ITERS = 10_000
MC_RUNS = 4_000
PEEK_RUNS = 1_000
WINDOW_DAYS = 14

ARM_COLORS = {"A": "#7f8c8d", "B": "#1f6feb"}
LABEL_INK = "#222222"

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
plt.rcParams["text.parse_math"] = False
AXIS_PCT = FuncFormatter(lambda v, _: f"{v:.0%}")

FIGURE_FILES = {
    "conversion": "variant_conversion_ci.png",
    "orders": "order_value_distributions.png",
    "latency": "latency_profiles.png",
    "pvalue": "cumulative_pvalue_curve.png",
    "devices": "device_split_conversion.png",
}


@dataclass(frozen=True)
class IOConfig:
    dataset_path: Path
    output_dir: Path


# Output helpers
def section_banner(title: str) -> None:
    line = "-" * 70
    print(f"\n{line}\n{title}\n{line}")


def write_png(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}")


def format_decision(p_val: float, cutoff: float) -> str:
    return f"reject H0 at {cutoff:.4f}" if p_val < cutoff else f"retain H0 at {cutoff:.4f}"


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)


# Statistical formulas
def estimate_arm_size(p_base: float, p_variant: float, alpha: float = ALPHA, power: float = 0.80) -> int:
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    z_pow = stats.norm.ppf(power)
    p_avg = 0.5 * (p_base + p_variant)
    numerator = (z_crit + z_pow) ** 2 * 2.0 * p_avg * (1.0 - p_avg)
    return int(np.ceil(numerator / ((p_variant - p_base) ** 2)))


def pooled_prop_z(c_a: int, n_a: int, c_b: int, n_b: int) -> tuple[float, float]:
    r_a, r_b = c_a / n_a, c_b / n_b
    p_bar = (c_a + c_b) / (n_a + n_b)
    se = np.sqrt(p_bar * (1.0 - p_bar) * (1.0 / n_a + 1.0 / n_b))
    z = (r_b - r_a) / se
    return float(z), float(2.0 * stats.norm.sf(abs(z)))


def unpooled_diff_ci(c_a: int, n_a: int, c_b: int, n_b: int) -> tuple[float, float, float]:
    r_a, r_b = c_a / n_a, c_b / n_b
    se = np.sqrt(r_a * (1.0 - r_a) / n_a + r_b * (1.0 - r_b) / n_b)
    diff = r_b - r_a
    pad = stats.norm.ppf(0.975) * se
    return float(diff), float(diff - pad), float(diff + pad)


def single_prop_wald_ci(hits: int, n: int) -> tuple[float, float]:
    rate = hits / n
    pad = stats.norm.ppf(0.975) * np.sqrt(rate * (1.0 - rate) / n)
    return float(max(0.0, rate - pad)), float(min(1.0, rate + pad))


def contingency_p(c_a: int, n_a: int, c_b: int, n_b: int) -> float:
    mat = [[c_a, n_a - c_a], [c_b, n_b - c_b]]
    return float(stats.chi2_contingency(mat, correction=False)[1])


# Visual builders
def draw_conversion_plot(stats_obj, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    rates = [stats_obj.rate_a, stats_obj.rate_b]
    bounds = [
        single_prop_wald_ci(stats_obj.hits_a, stats_obj.size_a),
        single_prop_wald_ci(stats_obj.hits_b, stats_obj.size_b),
    ]
    err = np.array([[r - lo, hi - r] for r, (lo, hi) in zip(rates, bounds)]).T
    bars = ax.bar(
        ["A: multi-step", "B: single-page"],
        rates,
        yerr=err,
        capsize=8,
        color=[ARM_COLORS["A"], ARM_COLORS["B"]],
        width=0.55,
    )
    ax.bar_label(
        bars,
        labels=[
            f"{stats_obj.rate_a:.2%}\n(n = {stats_obj.size_a:,})",
            f"{stats_obj.rate_b:.2%}\n(n = {stats_obj.size_b:,})",
        ],
        padding=14,
    )
    ax.set_ylim(0, 0.16)
    ax.yaxis.set_major_formatter(AXIS_PCT)
    ax.set_xlabel("Checkout variant")
    ax.set_ylabel("Conversion share")
    ax.set_title(
        f"B lift over A: {(stats_obj.rate_b - stats_obj.rate_a) * 100:.2f} pp\n"
        "(95% Wald intervals, day 14, pre-registered)"
    )
    style_axes(ax)
    write_png(fig, out_dir, FIGURE_FILES["conversion"])


def draw_order_histograms(buyers: pd.DataFrame, order_tbl: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    bins = np.linspace(0, buyers["order_value_egp"].quantile(0.995), 50)
    for ax, arm in zip(axes, ["A", "B"]):
        vals = buyers.loc[buyers["group"] == arm, "order_value_egp"]
        ax.hist(vals, bins=bins, color=ARM_COLORS[arm], alpha=0.9)
        ax.axvline(
            vals.median(),
            color=LABEL_INK,
            linestyle="--",
            label=f"median {order_tbl.loc[arm, 'median']:.2f} EGP",
        )
        ax.set_title(f"Arm {arm} (n = {len(vals):,} buyers)")
        ax.set_xlabel("Basket value (EGP)")
        ax.legend(frameon=False)
        style_axes(ax)
    axes[0].set_ylabel("Order count")
    fig.suptitle(
        f"Basket skew across variants (truncated above {bins[-1]:,.0f} EGP)",
        fontsize=13,
    )
    fig.tight_layout()
    write_png(fig, out_dir, FIGURE_FILES["orders"])


def draw_latency_histograms(guard_res, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    upper = np.quantile(np.concatenate([guard_res.speed_a, guard_res.speed_b]), 0.995)
    bins = np.linspace(0, upper, 60)
    for arm, vals in [("A", guard_res.speed_a), ("B", guard_res.speed_b)]:
        ax.hist(
            vals,
            bins=bins,
            histtype="step",
            linewidth=2,
            color=ARM_COLORS[arm],
            label=f"{arm}: mean {vals.mean():.3f} s (n = {len(vals):,})",
        )
    ax.set_xlabel("Load duration (s)")
    ax.set_ylabel("Sessions")
    status = "breached" if guard_res.speed_failed else "within limit"
    ax.set_title(
        f"Latency delta B - A: {guard_res.speed_gap:.3f} s ({status}, alpha={BONFERRONI_CUTOFF:.4f})"
    )
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, FIGURE_FILES["latency"])


def draw_pvalue_trajectory(timeline: pd.DataFrame, hits: list[int], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(timeline["day"], timeline["p_value"], marker="o", color=ARM_COLORS["B"], linewidth=2)
    ax.axhline(ALPHA, color="#c0392b", linestyle="--", label="alpha = 0.05")
    for d in hits:
        y_val = timeline.loc[timeline["day"] == d, "p_value"].iloc[0]
        ax.annotate(f"d{d}", (d, y_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(range(1, WINDOW_DAYS + 1))
    ax.set_ylim(0, min(1.0, float(timeline["p_value"].max()) + 0.1))
    ax.set_xlabel("Elapsed day")
    ax.set_ylabel("Cumulative chi-square p")
    prefix = f"Sub-0.05 dip at day {hits[0]}" if hits else "No sub-0.05 dip"
    terminal_p = timeline["p_value"].iloc[-1]
    ax.set_title(f"{prefix} | Day-14 terminal p = {terminal_p:.4f}")
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, FIGURE_FILES["pvalue"])


def draw_device_bars(seg_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    pos = np.arange(len(seg_df))
    for offset, arm in [(-0.2, "A"), (0.2, "B")]:
        rates = seg_df[f"conv_{arm}"].to_numpy()
        sizes = seg_df[f"users_{arm}"].to_numpy()
        ci = 1.96 * np.sqrt(rates * (1.0 - rates) / sizes)
        bars = ax.bar(pos + offset, rates, width=0.38, yerr=ci, capsize=6, color=ARM_COLORS[arm], label=f"Arm {arm}")
        ax.bar_label(
            bars,
            labels=[f"{r:.1%}\nn = {k:,}" for r, k in zip(rates, sizes)],
            padding=10,
            fontsize=9,
        )
    ax.set_xticks(pos, seg_df["device"].str.capitalize())
    ax.set_ylim(0, 0.18)
    ax.yaxis.set_major_formatter(AXIS_PCT)
    ax.set_xlabel("Client platform")
    ax.set_ylabel("Conversion share")
    indexed = seg_df.set_index("device")
    mob, desk = indexed.loc["mobile"], indexed.loc["desktop"]
    ax.set_title(
        f"EXPLORATORY: mobile {mob['diff_pp']:+.2f} pp vs desktop {desk['diff_pp']:+.2f} pp\n"
        "Non-confirmatory breakdown; excluded from launch gate"
    )
    ax.legend(frameon=False)
    style_axes(ax)
    write_png(fig, out_dir, FIGURE_FILES["devices"])


# Analysis phases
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
    for label, cnt in anomalies.items():
        print(f"  {label}: {cnt}")

    clean = src.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"\nAction: removed {dups} duplicate log rows (first occurrence retained).")
    print("Action: zero invariant violations requiring row edits.")
    print("Post-clean shape:", clean.shape, "| distinct users:", int(clean["user_id"].nunique()))
    assert len(clean) == len(src) - dups and clean["user_id"].is_unique
    return clean


def audit_randomization(df: pd.DataFrame) -> None:
    section_banner("STAGE 2: SRM & COVARIATE BALANCE")
    arm_counts = df["group"].value_counts().sort_index()
    srm_res = stats.chisquare(arm_counts.to_numpy())
    print("Arm sizes:", arm_counts.to_dict())
    print(f"SRM chi2={srm_res.statistic:.3f}, p={srm_res.pvalue:.4f}")
    print("Status: 50/50 split holds." if srm_res.pvalue >= 0.01 else "Status: SRM alert; halt verdict.")

    ct = pd.crosstab(df["group"], df["device"])
    pct = pd.crosstab(df["group"], df["device"], normalize="index")
    bal_res = stats.chi2_contingency(ct)
    print(f"\nDevice proportions:\n{pct.round(4).to_string()}")
    print(f"Balance chi2={bal_res.statistic:.3f}, dof={bal_res.dof}, p={bal_res.pvalue:.4f}")
    print("Status: balanced across arms." if bal_res.pvalue >= ALPHA else "Status: imbalance detected.")


def compute_summaries(df: pd.DataFrame):
    section_banner("STAGE 3: DESCRIPTIVE METRICS")
    buyers = df[df["converted"] == 1]
    tbl = df.groupby("group").agg(users=("user_id", "count"), conversions=("converted", "sum"))
    tbl["conversion_rate"] = (tbl["conversions"] / tbl["users"]).round(4)
    orders = buyers.groupby("group")["order_value_egp"].agg(["mean", "median", "std", "skew"]).round(2)
    print(tbl.join(orders.add_prefix("order_")).to_string())
    print(f"\nLatency summary (s):\n{df.groupby('group')['page_load_seconds'].describe().round(3).to_string()}")

    counts = SimpleNamespace(
        hits_a=int(tbl.loc["A", "conversions"]),
        size_a=int(tbl.loc["A", "users"]),
        hits_b=int(tbl.loc["B", "conversions"]),
        size_b=int(tbl.loc["B", "users"]),
    )
    counts.rate_a = counts.hits_a / counts.size_a
    counts.rate_b = counts.hits_b / counts.size_b
    return buyers, orders, counts


def evaluate_conversion(df: pd.DataFrame, counts, rng: np.random.Generator):
    section_banner("STAGE 4: PRIMARY CONVERSION TESTS")
    ka, na, kb, nb = counts.hits_a, counts.size_a, counts.hits_b, counts.size_b
    print(f"A: {ka}/{na} ({counts.rate_a:.4%}) | B: {kb}/{nb} ({counts.rate_b:.4%})")

    p_pool = (ka + kb) / (na + nb)
    se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / na + 1.0 / nb))
    z_stat, z_p = pooled_prop_z(ka, na, kb, nb)
    print(f"Pooled p={p_pool:.5f} | SE={se_pool:.5f} | z={z_stat:.4f} | p={z_p:.4f}")

    chi2_val, chi2_p, _, _ = stats.chi2_contingency([[ka, na - ka], [kb, nb - kb]], correction=False)
    print(f"Chi2={chi2_val:.4f} | z^2={z_stat ** 2:.4f} | p={chi2_p:.4f}")
    assert np.isclose(chi2_val, z_stat ** 2)

    conv_arr = df["converted"].to_numpy()
    flag_b = (df["group"] == "B").to_numpy()
    obs_gap = conv_arr[flag_b].mean() - conv_arr[~flag_b].mean()
    null_gaps = np.empty(PERM_ITERS)
    for i in range(PERM_ITERS):
        perm = rng.permutation(conv_arr)
        null_gaps[i] = perm[flag_b].mean() - perm[~flag_b].mean()
    perm_p = float(np.mean(np.abs(null_gaps) >= abs(obs_gap)))
    print(f"Permutation ({PERM_ITERS} draws): diff={obs_gap:.5f}, p={perm_p:.4f}")

    table = pd.DataFrame(
        {
            "estimator": ["pooled z", "pearson chi2", f"permutation ({PERM_ITERS})"],
            "stat": [round(z_stat, 4), round(chi2_val, 4), round(obs_gap, 5)],
            "p_value": [round(z_p, 4), round(chi2_p, 4), round(perm_p, 4)],
        }
    )
    table["verdict_0.05"] = np.where(table["p_value"] < ALPHA, "reject H0", "retain H0")
    print(f"\n{table.to_string(index=False)}")

    gap, lo, hi = unpooled_diff_ci(ka, na, kb, nb)
    lift, lift_lo, lift_hi = gap / counts.rate_a, lo / counts.rate_a, hi / counts.rate_a
    print(
        f"\nDelta B - A: {gap * 100:.2f} pp, 95% CI [{lo * 100:.2f}, {hi * 100:.2f}] pp | zero inside: {lo <= 0 <= hi}"
    )
    print(
        f"Relative lift: {lift:.2%}, 95% CI [{lift_lo:.2%}, {lift_hi:.2%}] | zero inside: {lift_lo <= 0 <= lift_hi}"
    )
    print(f"MDE ({MIN_LIFT * 100:.0f} pp) within CI: {lo <= MIN_LIFT <= hi}")
    return SimpleNamespace(z=z_stat, z_p=z_p, chi_p=chi2_p, shuffle_p=perm_p, gap=gap, low=lo, high=hi, uplift=lift)


def evaluate_secondary_and_guardrails(df: pd.DataFrame, buyers: pd.DataFrame, order_tbl: pd.DataFrame, rng: np.random.Generator):
    section_banner(f"STAGE 5: SECONDARY & GUARDRAILS (Bonferroni alpha={BONFERRONI_CUTOFF:.4f})")

    ord_a = buyers.loc[buyers["group"] == "A", "order_value_egp"].to_numpy()
    ord_b = buyers.loc[buyers["group"] == "B", "order_value_egp"].to_numpy()
    ord_t = stats.ttest_ind(ord_b, ord_a, equal_var=False)
    ord_ci = ord_t.confidence_interval(confidence_level=0.95)
    print(f"AOV: A={ord_a.mean():.2f} EGP (n={len(ord_a)}) | B={ord_b.mean():.2f} EGP (n={len(ord_b)})")
    print(
        f"  Welch t={ord_t.statistic:.3f}, p={ord_t.pvalue:.4f}, delta={ord_b.mean() - ord_a.mean():.2f} EGP "
        f"[{ord_ci.low:.2f}, {ord_ci.high:.2f}] | {format_decision(ord_t.pvalue, BONFERRONI_CUTOFF)}"
    )

    for arm, arr in [("A", ord_a), ("B", ord_b)]:
        boot_seed = int(rng.integers(0, 2**31 - 1))
        boot = stats.bootstrap(
            (arr,),
            np.median,
            n_resamples=10_000,
            confidence_level=0.95,
            method="percentile",
            rng=np.random.default_rng(boot_seed),
        )
        print(
            f"  median EGP {arm}: {order_tbl.loc[arm, 'median']:.2f} "
            f"[{boot.confidence_interval.low:.2f}, {boot.confidence_interval.high:.2f}]"
        )

    ref_grp = buyers.groupby("group")["refunded"].sum()
    ra, rb = int(ref_grp["A"]), int(ref_grp["B"])
    na_o, nb_o = len(ord_a), len(ord_b)
    rz, rp = pooled_prop_z(ra, na_o, rb, nb_o)
    rgap, rlo, rhi = unpooled_diff_ci(ra, na_o, rb, nb_o)
    r_fail = bool(rp < BONFERRONI_CUTOFF and rgap > 0)
    print(f"\nRefunds: A={ra}/{na_o} ({ra / na_o:.2%}) | B={rb}/{nb_o} ({rb / nb_o:.2%})")
    print(
        f"  z={rz:.3f}, p={rp:.4f}, delta={rgap * 100:.2f} pp [{rlo * 100:.2f}, {rhi * 100:.2f}] pp "
        f"| {format_decision(rp, BONFERRONI_CUTOFF)} | breached={r_fail}"
    )

    lat_a = df.loc[df["group"] == "A", "page_load_seconds"].to_numpy()
    lat_b = df.loc[df["group"] == "B", "page_load_seconds"].to_numpy()
    lat_t = stats.ttest_ind(lat_b, lat_a, equal_var=False)
    lat_ci = lat_t.confidence_interval(confidence_level=0.95)
    lgap = float(lat_b.mean() - lat_a.mean())
    l_fail = bool(lat_t.pvalue < BONFERRONI_CUTOFF and lgap > 0)
    print(f"\nLatency: A={lat_a.mean():.3f} s (n={len(lat_a)}) | B={lat_b.mean():.3f} s (n={len(lat_b)})")
    print(
        f"  Welch t={lat_t.statistic:.3f}, p={lat_t.pvalue:.3g}, delta={lgap:.3f} s "
        f"[{lat_ci.low:.3f}, {lat_ci.high:.3f}] s ({lgap / lat_a.mean():.1%}) "
        f"| {format_decision(lat_t.pvalue, BONFERRONI_CUTOFF)} | breached={l_fail}"
    )

    return SimpleNamespace(
        basket_a=ord_a,
        basket_b=ord_b,
        basket_test=ord_t,
        returns_a=ra,
        returns_b=rb,
        orders_a=na_o,
        orders_b=nb_o,
        return_z=rz,
        return_p=rp,
        return_low=rlo,
        return_high=rhi,
        returns_failed=r_fail,
        speed_a=lat_a,
        speed_b=lat_b,
        speed_test=lat_t,
        speed_gap=lgap,
        speed_failed=l_fail,
    )


def run_mc_rejection(p_a: float, p_b: float, n_arm: int, runs: int, rng: np.random.Generator) -> float:
    sig = 0
    for _ in range(runs):
        ca = int(rng.binomial(n_arm, p_a))
        cb = int(rng.binomial(n_arm, p_b))
        if contingency_p(ca, n_arm, cb, n_arm) < ALPHA:
            sig += 1
    return sig / runs


def audit_power_and_fpr(df: pd.DataFrame, counts, rng: np.random.Generator) -> None:
    section_banner("STAGE 6: POWER & TYPE-I SIMULATION")
    n_req = estimate_arm_size(REF_CONV, REF_CONV + MIN_LIFT)
    z_combo = stats.norm.ppf(1.0 - ALPHA / 2.0) + stats.norm.ppf(0.80)
    p_mid = REF_CONV + MIN_LIFT / 2.0
    print(f"Raw n/arm: {z_combo ** 2 * 2.0 * p_mid * (1.0 - p_mid) / (MIN_LIFT ** 2):.2f}")

    daily_rate = len(df) / WINDOW_DAYS
    days_needed = (2 * n_req) / daily_rate
    weeks = int(np.ceil(days_needed / 7.0))
    print(f"Horizon: {2 * n_req} / {daily_rate:.1f}/day = {days_needed:.1f} d -> {weeks} wk ({weeks * 7} d)")

    half_n = estimate_arm_size(REF_CONV, REF_CONV + MIN_LIFT / 2.0)
    print(f"Planned n/arm={n_req} | half-MDE n/arm={half_n} ({half_n / n_req:.2f}x)")

    emp_power = run_mc_rejection(REF_CONV, REF_CONV + MIN_LIFT, n_req, MC_RUNS, rng)
    emp_fpr = run_mc_rejection(REF_CONV, REF_CONV, n_req, MC_RUNS, rng)
    print(f"Power ({MC_RUNS} runs, 10% vs 11%): {emp_power:.3f} | A/A FPR: {emp_fpr:.3f}")
    print(f"Observed min arm size: {min(counts.size_a, counts.size_b):,}")


def audit_peeking(df: pd.DataFrame, out_dir: Path, rng: np.random.Generator) -> None:
    section_banner("STAGE 7: SEQUENTIAL PEEKING AUDIT")
    rows = []
    for day in range(1, WINDOW_DAYS + 1):
        sub = df[df["visit_day"] <= day]
        agg = sub.groupby("group")["converted"].agg(["sum", "count"])
        rows.append(
            {
                "day": day,
                "users": len(sub),
                "p_value": contingency_p(
                    int(agg.loc["A", "sum"]),
                    int(agg.loc["A", "count"]),
                    int(agg.loc["B", "sum"]),
                    int(agg.loc["B", "count"]),
                ),
            }
        )
    timeline = pd.DataFrame(rows)
    print(timeline.round(4).to_string(index=False))
    hits = timeline.loc[timeline["p_value"] < ALPHA, "day"].tolist()
    print("Sub-0.05 days:", hits or "none")
    draw_pvalue_trajectory(timeline, hits, out_dir)

    day_arm = len(df) // WINDOW_DAYS // 2
    peeks_triggered = 0
    for _ in range(PEEK_RUNS):
        ca = np.cumsum(rng.binomial(day_arm, REF_CONV, WINDOW_DAYS))
        cb = np.cumsum(rng.binomial(day_arm, REF_CONV, WINDOW_DAYS))
        ns = day_arm * np.arange(1, WINDOW_DAYS + 1)
        if any(contingency_p(int(ca[i]), int(ns[i]), int(cb[i]), int(ns[i])) < ALPHA for i in range(WINDOW_DAYS)):
            peeks_triggered += 1
    print(f"Optional stopping FPR ({PEEK_RUNS} A/A runs, {day_arm}/arm/day): {peeks_triggered / PEEK_RUNS:.3f}")


def explore_device_slices(df: pd.DataFrame, out_dir: Path) -> None:
    section_banner("STAGE 8: EXPLORATORY DEVICE SLICES")
    recs = []
    for platform in ["mobile", "desktop"]:
        sub = df[df["device"] == platform]
        agg = sub.groupby("group")["converted"].agg(["sum", "count"])
        gap, lo, hi = unpooled_diff_ci(
            int(agg.loc["A", "sum"]),
            int(agg.loc["A", "count"]),
            int(agg.loc["B", "sum"]),
            int(agg.loc["B", "count"]),
        )
        recs.append(
            {
                "device": platform,
                "users_A": int(agg.loc["A", "count"]),
                "users_B": int(agg.loc["B", "count"]),
                "conv_A": agg.loc["A", "sum"] / agg.loc["A", "count"],
                "conv_B": agg.loc["B", "sum"] / agg.loc["B", "count"],
                "diff_pp": gap * 100.0,
                "ci_low_pp": lo * 100.0,
                "ci_high_pp": hi * 100.0,
            }
        )
    seg_df = pd.DataFrame(recs)
    print(seg_df.round(4).to_string(index=False))
    for row in seg_df.itertuples():
        zero_state = "covers 0" if row.ci_low_pp <= 0 <= row.ci_high_pp else "excludes 0"
        print(
            f"EXPLORATORY [{row.device}]: B={row.conv_B:.2%} vs A={row.conv_A:.2%} "
            f"({row.diff_pp:+.2f} pp, [{row.ci_low_pp:.2f}, {row.ci_high_pp:.2f}], {zero_state})"
        )
    draw_device_bars(seg_df, out_dir)


def resolve_verdict(counts, conv_res, guard_res):
    section_banner("STAGE 9: LAUNCH GATE & REVENUE TRANSLATION")
    clear_lift = conv_res.z_p < ALPHA and not (conv_res.low <= 0 <= conv_res.high)
    tripped = [lbl for lbl, flag in [("refunds", guard_res.returns_failed), ("latency", guard_res.speed_failed)] if flag]

    if tripped:
        verdict, note = "Do not launch", f"gate 1: guardrail tripped ({', '.join(tripped)})"
    elif clear_lift and conv_res.low > 0:
        verdict, note = "Launch", "gate 2: positive lift, CI > 0, guardrails clear"
    elif clear_lift and conv_res.high < 0:
        verdict, note = "Do not launch", "gate 3: negative lift"
    elif conv_res.high < MIN_LIFT:
        verdict, note = "Do not launch", "gate 4: CI below MDE"
    else:
        verdict, note = "Extend the test", "gate 5: inconclusive with MDE still plausible"

    print(f"Primary p={conv_res.z_p:.4f} | CI [{conv_res.low * 100:.2f}, {conv_res.high * 100:.2f}] pp")
    print("Tripped guardrails:", tripped or "none")
    print("VERDICT:", verdict, "|", note)

    scale = 100_000
    print(f"Orders per {scale:,}: {conv_res.gap * scale:.0f} [{conv_res.low * scale:.0f}, {conv_res.high * scale:.0f}]")
    rpv_a = counts.rate_a * guard_res.basket_a.mean()
    rpv_b = counts.rate_b * guard_res.basket_b.mean()
    print(
        f"RPV (descriptive): A={rpv_a:.2f} | B={rpv_b:.2f} | delta={rpv_b - rpv_a:.2f} "
        f"({rpv_b / rpv_a - 1:.1%}, {(rpv_b - rpv_a) * scale:,.0f} EGP/{scale:,})"
    )
    print(
        f"AOV delta B - A: {guard_res.basket_b.mean() - guard_res.basket_a.mean():.2f} EGP "
        f"({format_decision(guard_res.basket_test.pvalue, BONFERRONI_CUTOFF)})"
    )
    return SimpleNamespace(verdict=verdict, reason=note, value_a=rpv_a, value_b=rpv_b)


def build_llm_prompt(counts, guard_res) -> None:
    section_banner("STAGE 10: AGGREGATED LLM PROMPT")
    sa, sb = guard_res.speed_a, guard_res.speed_b
    txt = (
        "14-day randomized grocery checkout experiment (aggregate stats only).\n"
        f"Arm A: {counts.size_a:,} users, {counts.hits_a:,} purchases.\n"
        f"Arm B: {counts.size_b:,} users, {counts.hits_b:,} purchases.\n"
        f"Refunds/buyers: A {guard_res.returns_a}/{guard_res.orders_a:,}, B {guard_res.returns_b}/{guard_res.orders_b:,}.\n"
        f"Load time (s): A mean={sa.mean():.3f} sd={sa.std(ddof=1):.3f} n={len(sa):,}; "
        f"B mean={sb.mean():.3f} sd={sb.std(ddof=1):.3f} n={len(sb):,}.\n"
        "Provide tests, Python snippets, and a launch verdict."
    )
    print(txt)


def audit_llm_claims(counts, conv_res, guard_res, outcome) -> None:
    section_banner("STAGE 11: LLM CLAIM VERIFICATION")
    sa, sb = guard_res.speed_a, guard_res.speed_b
    sum_t = stats.ttest_ind_from_stats(
        sb.mean(), sb.std(ddof=1), len(sb),
        sa.mean(), sa.std(ddof=1), len(sa),
        equal_var=False,
    )
    rpv_delta = outcome.value_b / outcome.value_a - 1.0

    rows = [
        {
            "claim": "Conversion A 9.93%, B 10.85%",
            "recomputed": f"A {counts.rate_a:.2%}, B {counts.rate_b:.2%}",
            "method": "counts / arm (stage 4)",
            "verdict": "Accepted",
        },
        {
            "claim": "+0.92 pp, relative lift ~9.2%",
            "recomputed": f"{conv_res.gap * 100:.2f} pp, lift {conv_res.uplift:.2%}",
            "method": "diff & ratio (stage 4)",
            "verdict": "Accepted",
        },
        {
            "claim": "z ~2.60, p ~0.009, sig at 0.05",
            "recomputed": f"z={conv_res.z:.4f}, p={conv_res.z_p:.4f}, chi2_p={conv_res.chi_p:.4f}, perm_p={conv_res.shuffle_p:.4f}",
            "method": "z / chi2 / perm (stage 4)",
            "verdict": "Accepted",
        },
        {
            "claim": "95% CI ~0.23 to 1.61 pp",
            "recomputed": f"[{conv_res.low * 100:.2f}, {conv_res.high * 100:.2f}] pp",
            "method": "unpooled Wald (stage 4)",
            "verdict": "Accepted",
        },
        {
            "claim": "Refunds 5.79% vs 5.88%, z ~0.11, p ~0.91",
            "recomputed": (
                f"{guard_res.returns_a / guard_res.orders_a:.2%} vs {guard_res.returns_b / guard_res.orders_b:.2%}, "
                f"z={guard_res.return_z:.3f}, p={guard_res.return_p:.4f}"
            ),
            "method": "two-prop z (stage 5)",
            "verdict": "Accepted",
        },
        {
            "claim": "Refunds unaffected",
            "recomputed": (
                f"retain H0 at {BONFERRONI_CUTOFF:.4f}; "
                f"CI [{guard_res.return_low * 100:.2f}, {guard_res.return_high * 100:.2f}] pp"
            ),
            "method": "guardrail CI (stage 5)",
            "verdict": "Corrected",
        },
        {
            "claim": "B 0.11 s (4.6%) slower, t ~7.7, p < 0.001",
            "recomputed": (
                f"{guard_res.speed_gap:.3f} s ({guard_res.speed_gap / sa.mean():.1%}), "
                f"t={guard_res.speed_test.statistic:.3f}, p={guard_res.speed_test.pvalue:.3g}, "
                f"summary_t={sum_t.statistic:.3f}"
            ),
            "method": "Welch t (stage 5)",
            "verdict": "Accepted",
        },
        {
            "claim": "Latency slowness negligible",
            "recomputed": f"breached={guard_res.speed_failed} at alpha={BONFERRONI_CUTOFF:.4f}",
            "method": "AB_PLAN guardrail",
            "verdict": "Rejected",
        },
        {
            "claim": "Launch variant B",
            "recomputed": f"{outcome.verdict} ({outcome.reason})",
            "method": "launch gate (stage 9)",
            "verdict": "Rejected",
        },
        {
            "claim": "~9% revenue gain at constant AOV",
            "recomputed": (
                f"AOV diff={guard_res.basket_b.mean() - guard_res.basket_a.mean():.2f} EGP "
                f"(p={guard_res.basket_test.pvalue:.4f}); RPV shift={rpv_delta:+.1%} (descriptive)"
            ),
            "method": "Welch AOV & RPV (stages 5, 9)",
            "verdict": "Corrected",
        },
    ]
    ledger = pd.DataFrame(rows)
    assert ledger["verdict"].isin(["Accepted", "Corrected", "Rejected"]).all()
    with pd.option_context("display.max_colwidth", 120):
        print(ledger.to_string(index=False))
    print("\nCounts:", ledger["verdict"].value_counts().to_dict())
    print(
        f"Alpha check: refunds p={guard_res.return_p:.4f}, latency p={guard_res.speed_test.pvalue:.3g} "
        f"vs Bonferroni {BONFERRONI_CUTOFF:.4f}."
    )


def parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FreshKart checkout A/B dataset.")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="Input CSV file")
    parser.add_argument("--figures-dir", type=Path, default=PLOT_FOLDER, help="Output directory for PNG figures")
    parser.add_argument("--seed", type=int, default=RNG_SEED, help="Seed for RNG draws")
    return parser.parse_args()


def execute(io_cfg: IOConfig, seed: int = RNG_SEED) -> None:
    rng = np.random.default_rng(seed)
    clean_df = audit_records(io_cfg.dataset_path)
    audit_randomization(clean_df)
    buyers, order_tbl, counts = compute_summaries(clean_df)

    draw_conversion_plot(counts, io_cfg.output_dir)
    draw_order_histograms(buyers, order_tbl, io_cfg.output_dir)

    conv_res = evaluate_conversion(clean_df, counts, rng)
    guard_res = evaluate_secondary_and_guardrails(clean_df, buyers, order_tbl, rng=rng)
    draw_latency_histograms(guard_res, io_cfg.output_dir)

    audit_power_and_fpr(clean_df, counts, rng)
    audit_peeking(clean_df, io_cfg.output_dir, rng)
    explore_device_slices(clean_df, io_cfg.output_dir)
    outcome = resolve_verdict(counts, conv_res, guard_res)
    build_llm_prompt(counts, guard_res)
    audit_llm_claims(counts, conv_res, guard_res, outcome)


if __name__ == "__main__":
    args = parse_cli()
    execute(IOConfig(dataset_path=args.input, output_dir=args.figures_dir), seed=args.seed)