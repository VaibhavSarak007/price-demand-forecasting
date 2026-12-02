"""
Generates DUMMY (synthetic) versions of the two datasets used in this project.

The column names and formats match the original Kaggle datasets, so the real
files can replace these at any time without changing any code:
  Dataset 1: https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset
  Dataset 2: https://www.kaggle.com/datasets/suddharshan/retail-price-optimization

Output:
  Dataset/Dataset1/retail_store_inventory.csv
  Dataset/Dataset2/retail_price.csv

Run:  python generate_dummy_data.py           (skips files that already exist)
      python generate_dummy_data.py --force   (regenerate)
"""
import os

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter",
                   3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer",
                   9: "Autumn", 10: "Autumn", 11: "Autumn"}


# --------------------------------------------------------------------------
# Dataset 1 : daily store inventory (5 stores x 20 products x 731 days)
# --------------------------------------------------------------------------
def make_dataset1():
    stores = [f"S{i:03d}" for i in range(1, 6)]
    store_region = dict(zip(stores, ["North", "South", "East", "West", "North"]))
    products = [f"P{i:04d}" for i in range(1, 21)]
    categories = ["Groceries", "Toys", "Electronics", "Furniture", "Clothing"]
    price_range = {"Groceries": (10, 30), "Toys": (15, 50), "Electronics": (40, 100),
                   "Furniture": (50, 100), "Clothing": (20, 60)}
    # how strongly each category reacts to the season (price multiplier)
    season_price = {"Winter": 1.05, "Spring": 0.98, "Summer": 0.95, "Autumn": 1.02}
    season_demand = {
        "Groceries": {"Winter": 1.0, "Spring": 1.0, "Summer": 1.05, "Autumn": 1.0},
        "Toys": {"Winter": 1.35, "Spring": 0.9, "Summer": 1.0, "Autumn": 0.95},
        "Electronics": {"Winter": 1.25, "Spring": 0.9, "Summer": 0.95, "Autumn": 1.05},
        "Furniture": {"Winter": 0.9, "Spring": 1.15, "Summer": 1.05, "Autumn": 0.95},
        "Clothing": {"Winter": 1.15, "Spring": 1.0, "Summer": 1.1, "Autumn": 0.9},
    }
    weather_by_season = {"Winter": ([0.15, 0.25, 0.25, 0.35]),
                         "Spring": ([0.35, 0.35, 0.25, 0.05]),
                         "Summer": ([0.55, 0.25, 0.2, 0.0]),
                         "Autumn": ([0.3, 0.3, 0.35, 0.05])}
    weathers = ["Sunny", "Cloudy", "Rainy", "Snowy"]
    weather_demand = {"Sunny": 1.05, "Cloudy": 1.0, "Rainy": 0.9, "Snowy": 0.8}

    prod_cat = {p: categories[i % len(categories)] for i, p in enumerate(products)}
    prod_base_price = {p: rng.uniform(*price_range[prod_cat[p]]) for p in products}
    prod_base_demand = {p: rng.uniform(60, 180) for p in products}
    store_factor = {s: rng.uniform(0.85, 1.15) for s in stores}

    dates = pd.date_range("2022-01-01", "2024-01-01", freq="D")
    rows = []
    for d in dates:
        season = SEASON_OF_MONTH[d.month]
        trend = 1 + 0.06 * (d - dates[0]).days / 365  # slow price inflation
        for s in stores:
            weather = rng.choice(weathers, p=weather_by_season[season])
            for p in products:
                cat = prod_cat[p]
                promo = int(rng.random() < 0.25)
                discount = int(rng.choice([0, 5, 10, 15, 20],
                                          p=[0.1, 0.15, 0.25, 0.25, 0.25] if promo
                                          else [0.5, 0.2, 0.15, 0.1, 0.05]))
                price = (prod_base_price[p] * trend * season_price[season]
                         * (1 + 0.05 * (d.dayofweek >= 5)) * rng.normal(1, 0.03))
                competitor = price * rng.uniform(0.92, 1.08)
                eff_price = price * (1 - discount / 100)
                demand = (prod_base_demand[p] * store_factor[s]
                          * season_demand[cat][season] * weather_demand[weather]
                          * (1.25 if promo else 1.0)
                          * (eff_price / prod_base_price[p]) ** -1.1
                          * (competitor / price) ** 0.8)
                units_sold = max(0, int(rng.poisson(max(demand, 1))))
                inventory = int(units_sold + rng.integers(20, 350))
                units_ordered = int(rng.integers(20, 200))
                forecast = max(0.0, units_sold * rng.normal(1, 0.04) + rng.normal(0, 4))
                rows.append([d.strftime("%Y-%m-%d"), s, p, cat, store_region[s],
                             inventory, units_sold, units_ordered, round(forecast, 2),
                             round(price, 2), discount, weather, promo,
                             round(competitor, 2), season])

    cols = ["Date", "Store ID", "Product ID", "Category", "Region", "Inventory Level",
            "Units Sold", "Units Ordered", "Demand Forecast", "Price", "Discount",
            "Weather Condition", "Holiday/Promotion", "Competitor Pricing", "Seasonality"]
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------
# Dataset 2 : monthly product price data (e-commerce style)
# --------------------------------------------------------------------------
def make_dataset2():
    cats = {"bed_bath_table": ("bed", 40, 120), "garden_tools": ("garden", 30, 120),
            "consoles_games": ("consoles", 30, 80), "health_beauty": ("health", 40, 200),
            "cool_stuff": ("cool", 50, 300), "perfumery": ("perfumery", 50, 150),
            "computers_accessories": ("computers", 60, 350),
            "watches_gifts": ("watches", 80, 250), "furniture_decor": ("furniture", 40, 160)}
    months = pd.date_range("2017-01-01", "2018-08-01", freq="MS")
    holidays = {1: 1, 2: 2, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1, 9: 1, 10: 2, 11: 3, 12: 4}

    rows = []
    for cat, (prefix, lo, hi) in cats.items():
        n_products = int(rng.integers(4, 8))
        for k in range(1, n_products + 1):
            pid = f"{prefix}{k}"
            base = rng.uniform(lo, hi)
            weight = int(rng.integers(200, 9000))
            volume = int(rng.integers(1500, 30000))
            name_len = int(rng.integers(30, 60))
            desc_len = int(rng.integers(150, 2500))
            photos = int(rng.integers(1, 7))
            score = round(float(rng.uniform(3.5, 4.8)), 1)
            freight_base = 8 + weight / 600
            start = int(rng.integers(0, 6))
            prev_price = None
            for m in months[start:]:
                if rng.random() < 0.12:  # some months have no sales
                    continue
                unit_price = base * (1 + 0.004 * (m.month - 1)) * rng.normal(1, 0.04)
                if prev_price is None:
                    prev_price = unit_price
                comps = [unit_price * rng.uniform(0.8, 1.25) for _ in range(3)]
                ps = [round(float(rng.uniform(3.6, 4.5)), 1) for _ in range(3)]
                fps = [freight_base * rng.uniform(0.8, 1.3) for _ in range(3)]
                customers = int(rng.integers(20, 250) * (1.3 if m.month in (11, 12) else 1))
                rel = unit_price / np.mean(comps)
                qty = max(1, int(rng.poisson(max(customers * 0.08 * rel ** -2.0
                                                 * (1 + 0.05 * holidays[m.month])
                                                 * (score / 4.2), 1))))
                freight = freight_base * rng.uniform(0.85, 1.2)
                weekday = int(rng.integers(20, 24))
                weekend = int(rng.integers(8, 11))
                rows.append([pid, cat, m.strftime("%d-%m-%Y"), qty,
                             round(unit_price * qty, 2), round(freight, 6),
                             round(unit_price, 2), name_len, desc_len, photos, weight,
                             score, customers, weekday, weekend, holidays[m.month],
                             m.month, m.year, round(qty / customers * 100, 6), volume,
                             round(comps[0], 6), ps[0], round(fps[0], 6),
                             round(comps[1], 6), ps[1], round(fps[1], 6),
                             round(comps[2], 6), ps[2], round(fps[2], 6),
                             round(prev_price, 2)])
                prev_price = unit_price

    cols = ["product_id", "product_category_name", "month_year", "qty", "total_price",
            "freight_price", "unit_price", "product_name_lenght",
            "product_description_lenght", "product_photos_qty", "product_weight_g",
            "product_score", "customers", "weekday", "weekend", "holiday", "month", "year",
            "s", "volume", "comp_1", "ps1", "fp1", "comp_2", "ps2", "fp2", "comp_3", "ps3",
            "fp3", "lag_price"]
    return pd.DataFrame(rows, columns=cols)


def create(force=False):
    """Creates the dummy CSV files (skips files that already exist unless force=True)."""
    base = os.path.dirname(os.path.abspath(__file__))
    f1 = os.path.join(base, "Dataset", "Dataset1", "retail_store_inventory.csv")
    f2 = os.path.join(base, "Dataset", "Dataset2", "retail_price.csv")
    for path, maker, name in ((f1, make_dataset1, "Dataset 1"),
                              (f2, make_dataset2, "Dataset 2")):
        if os.path.exists(path) and not force:
            print(f"[SKIP] {name} already exists: {path} (use --force to overwrite)")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = maker()
        df.to_csv(path, index=False)
        print(f"[OK] {name} created: {len(df):,} rows -> {path}")


if __name__ == "__main__":
    import sys
    create(force="--force" in sys.argv)
