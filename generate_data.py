"""FreshKart IP4 synthetic checkout dataset generator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "checkout_ab_test.csv"


@dataclass(frozen=True)
class SimulationConfig:
    output_file: Path = DEFAULT_OUTPUT
    n_visitors: int = 30_000
    duplicate_rows: int = 150
    master_seed: int = 42
    repeat_seed: int = 1
    mobile_share: float = 0.65
    split_ratio_a: float = 0.50


def sample_traffic(rng: np.random.Generator, cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = cfg.n_visitors
    visit_days = rng.integers(1, 15, size=n)
    devices = np.where(rng.random(n) < cfg.mobile_share, "mobile", "desktop")
    variants = np.where(rng.random(n) < cfg.split_ratio_a, "A", "B")
    return visit_days, devices, variants


def sample_conversions(rng: np.random.Generator, devices: np.ndarray, variants: np.ndarray) -> np.ndarray:
    is_mobile = devices == "mobile"
    rates = np.where(
        variants == "A",
        np.where(is_mobile, 0.09, 0.12),
        np.where(is_mobile, 0.10, 0.125),
    )
    return (rng.random(devices.size) < rates).astype(np.int64)


def sample_orders_and_refunds(
    rng: np.random.Generator,
    variants: np.ndarray,
    conversions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    buyers = conversions == 1
    baskets = rng.lognormal(mean=5.9, sigma=0.5, size=conversions.size)
    order_values = np.round(np.where(buyers, baskets, 0.0), 2)
    refund_rates = np.where(variants == "A", 0.05, 0.065)
    refunds = (buyers & (rng.random(conversions.size) < refund_rates)).astype(np.int64)
    return order_values, refunds


def sample_latency(rng: np.random.Generator, variants: np.ndarray) -> np.ndarray:
    # Two separate draws, A first and then B; each row keeps the draw for its arm.
    n = variants.size
    load_a = rng.gamma(shape=4.0, scale=0.60, size=n)
    load_b = rng.gamma(shape=4.0, scale=0.625, size=n)
    return np.round(np.where(variants == "A", load_a, load_b), 2)


def generate_frame(cfg: SimulationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.master_seed)
    visit_days, devices, variants = sample_traffic(rng, cfg)
    conversions = sample_conversions(rng, devices, variants)
    order_values, refunds = sample_orders_and_refunds(rng, variants, conversions)
    load_seconds = sample_latency(rng, variants)

    return pd.DataFrame(
        {
            "user_id": np.arange(1, cfg.n_visitors + 1, dtype=np.int64),
            "visit_day": visit_days,
            "device": devices,
            "group": variants,
            "converted": conversions,
            "order_value_egp": order_values,
            "refunded": refunds,
            "page_load_seconds": load_seconds,
        }
    )


def inject_duplicate_logs(df: pd.DataFrame, cfg: SimulationConfig) -> pd.DataFrame:
    if cfg.duplicate_rows <= 0:
        return df.copy()
    n_dups = min(cfg.duplicate_rows, len(df))
    repeats = df.sample(n=n_dups, random_state=cfg.repeat_seed, replace=False)
    return pd.concat([df, repeats], ignore_index=True)


def parse_args() -> SimulationConfig:
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(description="Generate FreshKart A/B checkout CSV.")
    parser.add_argument("--out", type=Path, default=defaults.output_file)
    parser.add_argument("--visitors", type=int, default=defaults.n_visitors)
    parser.add_argument("--duplicates", type=int, default=defaults.duplicate_rows)
    parser.add_argument("--seed", type=int, default=defaults.master_seed)
    parser.add_argument("--repeat-seed", type=int, default=defaults.repeat_seed)
    args = parser.parse_args()
    return SimulationConfig(
        output_file=args.out,
        n_visitors=args.visitors,
        duplicate_rows=args.duplicates,
        master_seed=args.seed,
        repeat_seed=args.repeat_seed,
    )


def main() -> None:
    cfg = parse_args()
    base_df = generate_frame(cfg)
    final_df = inject_duplicate_logs(base_df, cfg)
    cfg.output_file.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(cfg.output_file, index=False)

    print(f"Wrote {cfg.output_file.name} ({final_df.shape[0]} rows, {final_df.shape[1]} cols)")
    print(f"Duplicate rows: {int(final_df.duplicated().sum())}")
    print(final_df.head())


if __name__ == "__main__":
    main()