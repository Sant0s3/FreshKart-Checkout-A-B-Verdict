# Imports
from pathlib import Path

import numpy as np
import pandas as pd

# Settings
TARGET_FILE = Path(__file__).resolve().parent / "checkout_experiment_data.csv"
VISITOR_COUNT = 30_000
COPY_COUNT = 150
RANDOM_STATE = 42


# Who visited, on what, and which checkout they saw
def draw_visitors(generator):
    days = generator.integers(1, 15, VISITOR_COUNT)     # days 1 to 14
    devices = np.where(generator.random(VISITOR_COUNT) < 0.65, "mobile", "desktop")
    arms = np.where(generator.random(VISITOR_COUNT) < 0.5, "A", "B")
    return days, devices, arms


# Purchase decision: the chance depends on checkout version and device
def draw_purchases(generator, devices, arms):
    on_phone = devices == "mobile"
    buy_chance = np.where(arms == "A",
                          np.where(on_phone, 0.09, 0.12),
                          np.where(on_phone, 0.10, 0.125))
    return (generator.random(VISITOR_COUNT) < buy_chance).astype(int)


# Order amount and refund flag, both zero for non-buyers
def draw_orders(generator, arms, purchases):
    bought = purchases == 1
    amounts = np.round(np.where(bought, generator.lognormal(5.9, 0.5, VISITOR_COUNT), 0), 2)
    refund_chance = np.where(arms == "A", 0.05, 0.065)
    returns = np.where(bought, generator.random(VISITOR_COUNT) < refund_chance, False).astype(int)
    return amounts, returns


# Page speed: version B is set slightly slower on average
def draw_load_times(generator, arms):
    return np.round(np.where(arms == "A",
                             generator.gamma(4, 0.6, VISITOR_COUNT),
                             generator.gamma(4, 0.625, VISITOR_COUNT)), 2)


def build_dataset():
    # One shared generator, so the order of these calls must not change
    generator = np.random.default_rng(RANDOM_STATE)
    days, devices, arms = draw_visitors(generator)
    purchases = draw_purchases(generator, devices, arms)
    amounts, returns = draw_orders(generator, arms, purchases)
    seconds = draw_load_times(generator, arms)

    # Column names stay as they are because the analysis script reads them
    return pd.DataFrame({
        "user_id": np.arange(1, VISITOR_COUNT + 1),
        "visit_day": days,
        "device": devices,
        "group": arms,
        "converted": purchases,
        "order_value_egp": amounts,
        "refunded": returns,
        "page_load_seconds": seconds,
    })


def add_logging_errors(table):
    # Append exact copies of some rows to imitate a logging fault
    repeats = table.sample(COPY_COUNT, random_state=1)
    return pd.concat([table, repeats], ignore_index=True)


def main():
    table = add_logging_errors(build_dataset())
    table.to_csv(TARGET_FILE, index=False)

    # Quick confirmation of what was written
    print("Saved", TARGET_FILE.name)
    print("Shape:", table.shape)
    print("Duplicated rows:", table.duplicated().sum())
    print(table.head())


if __name__ == "__main__":
    main()