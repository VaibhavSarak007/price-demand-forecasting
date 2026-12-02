"""
Date-wise automatic forecast.

The user only picks the product (and store) and a date range. For every date the
model inputs are filled in automatically:
  - dates that exist in the dataset  -> the real recorded row is used
    (so predictions can be compared with the actual values)
  - future dates                     -> built from the product's recent history
    (recent averages, the usual season / weather / holidays for that month),
    plus the optional "what-if" settings (discount, promotion, competitor price...)
"""
import calendar

import numpy as np
import pandas as pd

from SubFunction.RegressionModels import DATE_COL, DATE_FORMAT, TASKS, predict

ID_COLS = {1: ["Store ID", "Product ID"], 2: ["product_id"]}


def _mode(s, default=None):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else default


def history(raw, db, keys):
    """All rows of one product (+store), sorted by date, with a parsed date column."""
    m = np.ones(len(raw), dtype=bool)
    for col, val in zip(ID_COLS[db], keys):
        m &= raw[col].astype(str).values == str(val)
    sub = raw[m].copy()
    sub["_date"] = pd.to_datetime(sub[DATE_COL[db]], format=DATE_FORMAT[db])
    return sub.sort_values("_date").reset_index(drop=True)


def date_list(db, start, end):
    freq = "D" if db == 1 else "MS"
    if db == 2:
        start = pd.Timestamp(start).replace(day=1)
        end = pd.Timestamp(end).replace(day=1)
    return list(pd.date_range(start, end, freq=freq))


# --------------------------------------------------------------------------
# Dataset 1 (daily, store + product)
# --------------------------------------------------------------------------
def _rows_ds1(raw, sub, dates, wi):
    recent = sub.tail(30)
    last = sub.iloc[-1]
    season_by_month = (raw.assign(_m=pd.to_datetime(raw["Date"]).dt.month)
                       .groupby("_m")["Seasonality"].agg(_mode).to_dict())
    weather_by_season = sub.groupby("Seasonality")["Weather Condition"].agg(_mode).to_dict()
    existing = {d: r for d, r in zip(sub["_date"], sub.to_dict("records"))}

    rows, source = [], []
    for d in dates:
        if d in existing and wi["use_actual"]:
            rows.append(existing[d])
            source.append("Recorded data")
            continue
        season = season_by_month.get(d.month, last["Seasonality"])
        rows.append({
            "Date": d.strftime("%Y-%m-%d"),
            "Store ID": last["Store ID"], "Product ID": last["Product ID"],
            "Category": last["Category"], "Region": last["Region"],
            "Inventory Level": round(recent["Inventory Level"].mean()),
            "Units Sold": round(recent["Units Sold"].mean()),
            "Units Ordered": round(recent["Units Ordered"].mean()),
            "Discount": wi["discount"],
            "Weather Condition": (wi["weather"] if wi["weather"] != "Auto (seasonal)"
                                  else weather_by_season.get(season, _mode(sub["Weather Condition"]))),
            "Holiday/Promotion": int(wi["promotion"]),
            "Competitor Pricing": round(recent["Competitor Pricing"].mean()
                                        * (1 + wi["competitor_change"] / 100), 2),
            "Seasonality": season,
        })
        source.append("Auto-filled (forecast)")
    return pd.DataFrame(rows), source


# --------------------------------------------------------------------------
# Dataset 2 (monthly, product)
# --------------------------------------------------------------------------
def _month_days(d):
    n = calendar.monthrange(d.year, d.month)[1]
    days = pd.date_range(d, periods=n, freq="D")
    weekend = int(days.dayofweek.isin([5, 6]).sum())
    return n - weekend, weekend


def _row_ds2(raw, sub, d, wi, lag_price):
    recent = sub.tail(3)
    last = sub.iloc[-1]
    holiday_by_month = raw.groupby("month")["holiday"].agg(_mode).to_dict()
    weekday, weekend = _month_days(d)
    chg = 1 + wi["competitor_change"] / 100
    row = {
        "product_id": last["product_id"],
        "product_category_name": last["product_category_name"],
        "month_year": d.strftime("%d-%m-%Y"),
        "freight_price": recent["freight_price"].mean(),
        "product_name_lenght": last["product_name_lenght"],
        "product_description_lenght": last["product_description_lenght"],
        "product_photos_qty": last["product_photos_qty"],
        "product_weight_g": last["product_weight_g"],
        "product_score": last["product_score"],
        "customers": round(recent["customers"].mean() * (1 + wi["customer_change"] / 100)),
        "weekday": weekday, "weekend": weekend,
        "holiday": int(holiday_by_month.get(d.month, 1)),
        "month": d.month, "year": d.year,
        "volume": last["volume"],
        "lag_price": lag_price,
    }
    for i in (1, 2, 3):
        row[f"comp_{i}"] = recent[f"comp_{i}"].mean() * chg
        row[f"ps{i}"] = recent[f"ps{i}"].mean()
        row[f"fp{i}"] = recent[f"fp{i}"].mean()
    return row


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------
def forecast(raw, db, keys, start, end, bundles, what_if):
    """Returns a DataFrame: date, source, predicted price/demand, actual price/demand,
    plus the input columns used."""
    sub = history(raw, db, keys)
    if sub.empty:
        raise ValueError("No history found for this selection.")
    dates = date_list(db, start, end)
    if not dates:
        raise ValueError("Please select a valid date range.")
    pb, dbd = bundles["price"], bundles["demand"]
    p_col, d_col = TASKS[db]["price"]["target"], TASKS[db]["demand"]["target"]

    if db == 1:
        rows, source = _rows_ds1(raw, sub, dates, what_if)
        X = rows[pb["raw_inputs"]]
        price = predict(pb, X)
        X2 = X.copy()
        X2[p_col] = price
        demand = predict(dbd, X2)
    else:
        # monthly: predicted price of one month becomes "lag_price" of the next
        existing = {d: r for d, r in zip(sub["_date"], sub.to_dict("records"))}
        before = sub[sub["_date"] < dates[0]]
        lag = float(before[p_col].iloc[-1]) if len(before) else float(sub[p_col].iloc[0])
        recs, source, price, demand = [], [], [], []
        for d in dates:
            if d in existing and what_if["use_actual"]:
                r = existing[d]
                source.append("Recorded data")
            else:
                r = _row_ds2(raw, sub, d, what_if, lag)
                source.append("Auto-filled (forecast)")
            x = pd.DataFrame([r])[pb["raw_inputs"]]
            p = float(predict(pb, x)[0])
            x2 = x.copy()
            x2[p_col] = p
            q = float(predict(dbd, x2)[0])
            recs.append(r)
            price.append(p)
            demand.append(q)
            lag = float(r[p_col]) if p_col in r and r.get(p_col) == r.get(p_col) else p
        rows = pd.DataFrame(recs)

    out = pd.DataFrame({
        "Date": dates,
        "Source": source,
        "Predicted Price": np.round(price, 2),
        "Predicted Demand": np.round(demand, 0),
    })
    out["Est. Revenue"] = np.round(out["Predicted Price"] * out["Predicted Demand"], 2)
    out["Actual Price"] = rows[p_col].values if p_col in rows else np.nan
    out["Actual Demand"] = rows[d_col].values if d_col in rows else np.nan
    inputs = rows[[c for c in pb["raw_inputs"] if c in rows.columns]].copy()
    return out, inputs, sub
