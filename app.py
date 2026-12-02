"""
Streamlit web app - Price Estimation & Demand Forecasting

Run:  streamlit run app.py      (or double-click run_streamlit.bat on Windows)
"""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from SubFunction.Forecast import ID_COLS, forecast, history
from SubFunction.RegressionModels import (DATASET_NAMES, DATE_COL, DATE_FORMAT, TASKS,
                                          load_bundle, load_raw, models_ready,
                                          predict_price_demand, train_all)

st.set_page_config(page_title="Price & Demand Forecasting", page_icon="📈",
                   layout="wide")

PRICE_C, DEMAND_C, ACTUAL_C, REV_C = "#6366f1", "#10b981", "#94a3b8", "#f59e0b"
MODEL_COLORS = ["#6366f1", "#10b981", "#f59e0b", "#ec4899"]

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg, #4338ca 0%, #7c3aed 55%, #db2777 100%);
       padding: 26px 32px; border-radius: 18px; color: #fff; margin-bottom: 22px;
       box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color: #fff; margin: 0; font-size: 2.0rem; font-weight: 800;}
.hero p {color: #e0e7ff; margin: 6px 0 0 0; font-size: 1.02rem;}
.kpi {background: #fff; border: 1px solid #e5e7eb; border-radius: 16px;
      padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,.05); min-height: 132px;}
.kpi .label {color: #64748b; font-size: .82rem; font-weight: 600;
             text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {color: #0f172a; font-size: 1.65rem; font-weight: 800; margin-top: 4px;}
.kpi .sub {color: #64748b; font-size: .82rem; margin-top: 2px;}
.kpi .icon {float: right; font-size: 1.5rem;}
.step {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px;
       padding: 14px 16px; height: 100%;}
.step b {color: #4338ca;}
.badge {display: inline-block; padding: 2px 10px; border-radius: 999px;
        background: #eef2ff; color: #4338ca; font-size: .8rem; font-weight: 600;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #eef2ff 0%, #fdf2f8 100%);}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def kpi(col, icon, label, value, sub=""):
    col.markdown(f'<div class="kpi"><span class="icon">{icon}</span>'
                 f'<div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def style_fig(fig, height=380):
    fig.update_layout(template="plotly_white", height=height,
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=1.08, x=0),
                      font=dict(family="Inter, Segoe UI, sans-serif"))
    return fig


# --------------------------------------------------------------------------
# Data / models
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_raw(db):
    return load_raw(db)


@st.cache_resource(show_spinner=False)
def get_bundles():
    return {(db, t): load_bundle(db, t) for db in (1, 2) for t in ("price", "demand")}


def run_training():
    box = st.empty()
    lines = []

    def log(msg):
        lines.append(msg)
        box.code("\n".join(lines))

    with st.spinner("Training models... (about 1 minute)"):
        train_all(log=log)
    get_bundles.clear()
    box.empty()
    st.success("Models trained and saved.")


try:
    for _db in (1, 2):
        get_raw(_db)
except FileNotFoundError:
    # no dataset yet (e.g. fresh online deployment) -> create the dummy dataset
    with st.spinner("Preparing dataset (first run only)..."):
        import generate_dummy_data
        generate_dummy_data.create()
    get_raw.clear()

if not models_ready():
    st.info("First run: training the models (about 1 minute)...")
    run_training()

bundles = get_bundles()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📈 Price & Demand")
    st.caption("Forecasting system")
    page = st.radio("Navigation", ["🏠 Dashboard", "🗓️ Date-wise Forecast",
                                   "📊 Data Explorer", "🤖 Model Comparison",
                                   "📁 Batch Prediction"], label_visibility="collapsed")
    st.markdown("---")
    db = st.selectbox("Dataset", (1, 2), format_func=lambda d: DATASET_NAMES[d].split(" - ")[1])
    st.caption(DATASET_NAMES[db])
    st.markdown("---")
    with st.expander("⚙️ Settings"):
        if st.button("🔁 Retrain models", width="stretch"):
            run_training()
            bundles = get_bundles()

raw = get_raw(db)
P_COL, D_COL = TASKS[db]["price"]["target"], TASKS[db]["demand"]["target"]
dates_all = pd.to_datetime(raw[DATE_COL[db]], format=DATE_FORMAT[db])
FIRST, LAST = dates_all.min().date(), dates_all.max().date()
pair = {"price": bundles[(db, "price")], "demand": bundles[(db, "demand")]}

# ==========================================================================
# Dashboard
# ==========================================================================
if page == "🏠 Dashboard":
    hero("Price Estimation & Demand Forecasting",
         "Regression-based system that estimates product prices and forecasts demand "
         "from retail sales history.")
    pb, dd = pair["price"], pair["demand"]
    mp, md = pb["metrics"][pb["best_model"]], dd["metrics"][dd["best_model"]]
    c = st.columns(4)
    kpi(c[0], "🗂️", "Records", f"{len(raw):,}", f"{FIRST:%d %b %Y} → {LAST:%d %b %Y}")
    kpi(c[1], "🏷️", "Products", raw[ID_COLS[db][-1]].nunique(),
        f"{raw[ID_COLS[db][0]].nunique()} stores" if db == 1 else
        f"{raw['product_category_name'].nunique()} categories")
    kpi(c[2], "💲", "Price model accuracy", f"R² {mp['R2']:.3f}",
        f"{pb['best_model']} · MAPE {mp['MAPE (%)']:.1f}%")
    kpi(c[3], "📦", "Demand model accuracy", f"R² {md['R2']:.3f}",
        f"{dd['best_model']} · MAPE {md['MAPE (%)']:.1f}%")

    st.write("")
    cat_col = "Category" if db == 1 else "product_category_name"
    tmp = raw.assign(_date=dates_all)
    monthly = tmp.groupby(pd.Grouper(key="_date", freq="MS")).agg(
        price=(P_COL, "mean"), demand=(D_COL, "sum"),
        days=("_date", "nunique")).reset_index()
    if db == 1:  # leave out incomplete months (e.g. a month with only 1 day of data)
        monthly = monthly[monthly["days"] >= 20]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=monthly["_date"], y=monthly["demand"], name="Total demand",
                         marker_color=DEMAND_C, opacity=.55), secondary_y=False)
    fig.add_trace(go.Scatter(x=monthly["_date"], y=monthly["price"], name="Average price",
                             line=dict(color=PRICE_C, width=3)), secondary_y=True)
    fig.update_yaxes(title_text="Demand (units)", secondary_y=False)
    fig.update_yaxes(title_text="Price ($)", secondary_y=True)
    st.plotly_chart(style_fig(fig.update_layout(title="Monthly demand and average price")))

    c1, c2 = st.columns(2)
    share = tmp.groupby(cat_col)[D_COL].sum().reset_index()
    c1.plotly_chart(style_fig(px.pie(share, names=cat_col, values=D_COL, hole=.55,
                                     title="Demand share by category"), 340))
    avgp = tmp.groupby(cat_col)[P_COL].mean().sort_values().reset_index()
    c2.plotly_chart(style_fig(px.bar(avgp, x=P_COL, y=cat_col, orientation="h",
                                     title="Average price by category",
                                     color_discrete_sequence=[PRICE_C]), 340))

    st.markdown("#### How it works")
    steps = [("1. Preprocessing", "Dates → day, week, month, weekend & season features; "
              "categories one-hot encoded; numbers scaled."),
             ("2. Model training", "Linear Regression, Decision Tree, Random Forest and "
              "Gradient Boosting are trained and compared."),
             ("3. Evaluation", "Last 20% of the data (by date) is the test set. "
              "MAE, RMSE, MAPE and R² are measured."),
             ("4. Forecasting", "Best model predicts the price; the predicted price is "
              "then used to forecast demand.")]
    for col, (t, d) in zip(st.columns(4), steps):
        col.markdown(f'<div class="step"><b>{t}</b><br>{d}</div>', unsafe_allow_html=True)

# ==========================================================================
# Date-wise forecast (automatic)
# ==========================================================================
elif page == "🗓️ Date-wise Forecast":
    hero("🗓️ Date-wise Forecast",
         "Pick a product and a date range — inputs are filled in automatically from "
         "the product's history and the forecast updates instantly.")

    # ---- selection -------------------------------------------------------
    s1, s2, s3 = st.columns([1, 1, 2])
    if db == 1:
        store = s1.selectbox("🏬 Store", sorted(raw["Store ID"].unique()))
        products = sorted(raw.loc[raw["Store ID"] == store, "Product ID"].unique())
        prod = s2.selectbox("🏷️ Product", products)
        keys = (store, prod)
        default_start = LAST + dt.timedelta(days=1)
        rng = s3.date_input("📅 Date range", value=(default_start,
                                                     default_start + dt.timedelta(days=29)),
                            min_value=FIRST, max_value=LAST + dt.timedelta(days=365),
                            format="DD/MM/YYYY")
        if not isinstance(rng, (tuple, list)) or len(rng) != 2:
            st.info("Select both a start and an end date.")
            st.stop()
        start, end = rng
    else:
        cats = sorted(raw["product_category_name"].unique())
        cat = s1.selectbox("🗂️ Category", cats)
        prod = s2.selectbox("🏷️ Product",
                            sorted(raw.loc[raw["product_category_name"] == cat,
                                           "product_id"].unique()))
        keys = (prod,)
        months = pd.date_range(FIRST, pd.Timestamp(LAST) + pd.DateOffset(months=12),
                               freq="MS")
        labels = [m.strftime("%b %Y") for m in months]
        last_i = labels.index(pd.Timestamp(LAST).strftime("%b %Y"))
        a, b = s3.select_slider("📅 Month range", options=labels,
                                value=(labels[last_i + 1], labels[min(last_i + 6,
                                                                      len(labels) - 1)]))
        start, end = months[labels.index(a)], months[labels.index(b)]

    # ---- quick ranges ------------------------------------------------------
    st.caption(f"Data available from **{FIRST:%d %b %Y}** to **{LAST:%d %b %Y}**. "
               "Dates inside this period use the recorded data (so you can compare with "
               "actual values); later dates are forecast automatically.")

    # ---- what-if ---------------------------------------------------------
    sub = history(raw, db, keys)
    with st.expander("🎛️ What-if scenario (applies to forecast dates)", expanded=False):
        w = st.columns(4)
        if db == 1:
            what_if = {
                "discount": w[0].select_slider("Discount %", [0, 5, 10, 15, 20],
                                               value=int(sub["Discount"].tail(30).mode()[0])),
                "promotion": w[1].toggle("Holiday / Promotion", value=False),
                "competitor_change": w[2].slider("Competitor price change %", -20, 20, 0),
                "weather": w[3].selectbox("Weather", ["Auto (seasonal)"] + sorted(
                    raw["Weather Condition"].unique())),
                "use_actual": True,
            }
        else:
            what_if = {
                "competitor_change": w[0].slider("Competitor price change %", -20, 20, 0),
                "customer_change": w[1].slider("Customer traffic change %", -50, 50, 0),
                "use_actual": True,
            }

    # ---- forecast --------------------------------------------------------
    try:
        out, inputs, sub = forecast(raw, db, keys, start, end, pair, what_if)
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    has_actual = out["Actual Price"].notna()
    c = st.columns(5)
    kpi(c[0], "💲", "Avg predicted price", f"$ {out['Predicted Price'].mean():.2f}",
        f"range {out['Predicted Price'].min():.2f} – {out['Predicted Price'].max():.2f}")
    kpi(c[1], "📦", "Total demand", f"{out['Predicted Demand'].sum():,.0f}",
        f"{out['Predicted Demand'].mean():.0f} per {'day' if db == 1 else 'month'}")
    kpi(c[2], "💰", "Est. revenue", f"$ {out['Est. Revenue'].sum():,.0f}",
        "price × demand")
    peak = out.loc[out["Predicted Demand"].idxmax()]
    kpi(c[3], "🔝", "Peak demand", f"{peak['Predicted Demand']:.0f}",
        peak["Date"].strftime("%d %b %Y" if db == 1 else "%b %Y"))
    if has_actual.any():
        a = out[has_actual]
        mape = (np.abs(a["Predicted Price"] - a["Actual Price"]) / a["Actual Price"]).mean() * 100
        kpi(c[4], "🎯", "Price accuracy", f"{100 - mape:.1f}%",
            f"on {has_actual.sum()} recorded {'days' if db == 1 else 'months'}")
    else:
        kpi(c[4], "🔮", "Forecast horizon", f"{len(out)}",
            f"future {'days' if db == 1 else 'months'}")

    st.write("")
    t1, t2, t3 = st.tabs(["📈 Forecast chart", "📋 Forecast table", "🧾 Inputs used"])
    with t1:
        hist_win = sub[sub["_date"] < pd.Timestamp(start)].tail(60 if db == 1 else 12)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08,
                            subplot_titles=("Price ($)", "Demand (units)"))
        for r, (pc, ac, color) in enumerate([("Predicted Price", P_COL, PRICE_C),
                                             ("Predicted Demand", D_COL, DEMAND_C)], 1):
            fig.add_trace(go.Scatter(x=hist_win["_date"], y=hist_win[ac],
                                     name="History" if r == 1 else None,
                                     showlegend=r == 1,
                                     line=dict(color=ACTUAL_C, width=1.5)), row=r, col=1)
            if has_actual.any():
                fig.add_trace(go.Scatter(x=out.loc[has_actual, "Date"],
                                         y=out.loc[has_actual, "Actual " + pc.split()[1]],
                                         name="Actual" if r == 1 else None, showlegend=r == 1,
                                         line=dict(color="#334155", width=1.5)), row=r, col=1)
            fig.add_trace(go.Scatter(x=out["Date"], y=out[pc], name=pc,
                                     mode="lines+markers" if len(out) < 60 else "lines",
                                     line=dict(color=color, width=3, dash="dot")),
                          row=r, col=1)
        fig.add_vline(x=pd.Timestamp(LAST), line_dash="dash", line_color="#ef4444")
        fig.add_annotation(x=pd.Timestamp(LAST), y=1.04, yref="paper",
                           text="data ends", showarrow=False,
                           font=dict(color="#ef4444", size=11))
        st.plotly_chart(style_fig(fig, 560))

        if db == 1:
            dow = out.assign(Day=out["Date"].dt.day_name()).groupby(
                "Day", sort=False)["Predicted Demand"].mean().reindex(
                ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                 "Sunday"]).dropna().reset_index()
            st.plotly_chart(style_fig(px.bar(dow, x="Day", y="Predicted Demand",
                                             title="Average forecast demand by weekday",
                                             color_discrete_sequence=[DEMAND_C]), 300))
    with t2:
        show = out.copy()
        show["Date"] = show["Date"].dt.strftime("%d-%m-%Y" if db == 1 else "%b %Y")
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={
                         "Predicted Price": st.column_config.NumberColumn(format="$ %.2f"),
                         "Actual Price": st.column_config.NumberColumn(format="$ %.2f"),
                         "Est. Revenue": st.column_config.NumberColumn(format="$ %.0f"),
                         "Predicted Demand": st.column_config.ProgressColumn(
                             format="%.0f", min_value=0,
                             max_value=float(max(out["Predicted Demand"].max(), 1))),
                     })
        st.download_button("⬇️ Download forecast (CSV)", show.to_csv(index=False),
                           file_name=f"forecast_{'_'.join(map(str, keys))}.csv",
                           mime="text/csv", type="primary")
    with t3:
        st.caption("Model inputs for each date. Recorded dates use real data; future dates "
                   "are auto-filled from recent history and the what-if settings.")
        inp = inputs.copy()
        inp.insert(0, "Source", out["Source"].values)
        st.dataframe(inp, hide_index=True, width="stretch")

    # ---- manual single prediction ---------------------------------------
    with st.expander("✍️ Manual prediction (enter every input yourself)"):
        pb = pair["price"]
        with st.form("manual"):
            values = {}
            d = st.date_input("Date", value=LAST + dt.timedelta(days=1), format="DD/MM/YYYY")
            values[DATE_COL[db]] = (d.strftime("%Y-%m-%d") if db == 1
                                    else d.replace(day=1).strftime("%d-%m-%Y"))
            cols = st.columns(4)
            last_row = sub.iloc[-1]
            for i, cname in enumerate(c for c in pb["raw_inputs"] if c != DATE_COL[db]):
                opt = pb["options"][cname]
                default = last_row[cname] if cname in last_row else pb["defaults"][cname]
                col = cols[i % 4]
                if isinstance(opt, list):
                    values[cname] = col.selectbox(cname, opt, index=opt.index(str(default))
                                                  if str(default) in opt else 0)
                elif opt[2]:
                    values[cname] = col.number_input(cname, value=int(round(float(default))),
                                                     step=1)
                else:
                    values[cname] = col.number_input(cname, value=round(float(default), 2),
                                                     step=0.5, format="%.2f")
            go_btn = st.form_submit_button("Predict", type="primary")
        if go_btn:
            p, q = predict_price_demand(db, pd.DataFrame([values]), pair)
            m1, m2 = st.columns(2)
            kpi(m1, "💲", "Estimated price", f"$ {p[0]:.2f}")
            kpi(m2, "📦", "Forecast demand", f"{q[0]:.0f} units")

# ==========================================================================
# Data explorer
# ==========================================================================
elif page == "📊 Data Explorer":
    hero("📊 Data Explorer", DATASET_NAMES[db])
    cat_col = "Category" if db == 1 else "product_category_name"
    tmp = raw.assign(_date=dates_all)

    f1, f2 = st.columns([2, 1])
    cats = f1.multiselect("Filter categories", sorted(tmp[cat_col].unique()),
                          default=sorted(tmp[cat_col].unique()))
    rng = f2.date_input("Date range", value=(FIRST, LAST), min_value=FIRST,
                        max_value=LAST, format="DD/MM/YYYY")
    if isinstance(rng, (tuple, list)) and len(rng) == 2:
        tmp = tmp[(tmp["_date"].dt.date >= rng[0]) & (tmp["_date"].dt.date <= rng[1])]
    tmp = tmp[tmp[cat_col].isin(cats)]
    if tmp.empty:
        st.warning("No data for this filter.")
        st.stop()

    c = st.columns(4)
    kpi(c[0], "🗂️", "Rows", f"{len(tmp):,}")
    kpi(c[1], "💲", f"Avg {P_COL}", f"{tmp[P_COL].mean():.2f}")
    kpi(c[2], "📦", f"Avg {D_COL}", f"{tmp[D_COL].mean():.1f}")
    kpi(c[3], "🏷️", "Categories", tmp[cat_col].nunique())
    st.write("")

    trend = (tmp.groupby([pd.Grouper(key="_date", freq="MS"), cat_col])[[P_COL, D_COL]]
             .mean().reset_index())
    c1, c2 = st.columns(2)
    c1.plotly_chart(style_fig(px.line(trend, x="_date", y=P_COL, color=cat_col,
                                      title=f"Average {P_COL} over time",
                                      labels={"_date": ""})))
    c2.plotly_chart(style_fig(px.line(trend, x="_date", y=D_COL, color=cat_col,
                                      title=f"Average {D_COL} over time",
                                      labels={"_date": ""})))
    c1, c2 = st.columns(2)
    c1.plotly_chart(style_fig(px.box(tmp, x=cat_col, y=P_COL, color=cat_col,
                                     title=f"{P_COL} distribution by category")))
    corr = tmp.drop(columns="_date").select_dtypes("number").corr().round(2)
    c2.plotly_chart(style_fig(px.imshow(corr, text_auto=True, aspect="auto",
                                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                        title="Correlation heatmap")))
    with st.expander("🔎 View data"):
        st.dataframe(tmp.drop(columns="_date"), width="stretch", hide_index=True)
    with st.expander("📐 Summary statistics"):
        st.dataframe(tmp.drop(columns="_date").describe().T, width="stretch")

# ==========================================================================
# Model comparison
# ==========================================================================
elif page == "🤖 Model Comparison":
    hero("🤖 Model Comparison",
         "Four regression models trained on the same data and tested on the last 20% "
         "(by date).")
    task = st.radio("Task", ("price", "demand"), horizontal=True,
                    format_func=lambda t: TASKS[db][t]["label"])
    b = pair[task]
    met = pd.DataFrame(b["metrics"]).T
    best = met.loc[b["best_model"]]
    c = st.columns(4)
    kpi(c[0], "🏆", "Best model", b["best_model"], f"target: {b['config']['target']}")
    kpi(c[1], "🎯", "R² score", f"{best['R2']:.4f}", "1.0 = perfect")
    kpi(c[2], "📏", "MAE", f"{best['MAE']:.3f}", "mean absolute error")
    kpi(c[3], "📉", "MAPE", f"{best['MAPE (%)']:.2f}%", "mean abs. % error")
    st.write("")

    met.index.name = "Model"
    st.dataframe(met.style.format("{:.4f}")
                 .highlight_max(subset=["R2"], color="#dcfce7")
                 .highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#dcfce7"),
                 width="stretch")

    m = met.reset_index()
    c1, c2 = st.columns(2)
    c1.plotly_chart(style_fig(px.bar(m, x="Model", y="R2", color="Model", text_auto=".3f",
                                     color_discrete_sequence=MODEL_COLORS,
                                     title="R² score (higher is better)"), 340))
    c2.plotly_chart(style_fig(px.bar(m, x="Model", y="MAE", color="Model", text_auto=".2f",
                                     color_discrete_sequence=MODEL_COLORS,
                                     title="MAE (lower is better)"), 340))

    c1, c2 = st.columns([3, 2])
    fig = go.Figure()
    x = np.arange(len(b["test_actual"]))
    fig.add_trace(go.Scatter(x=x, y=b["test_actual"], name="Actual",
                             line=dict(color=ACTUAL_C)))
    fig.add_trace(go.Scatter(x=x, y=b["test_pred"], name="Predicted",
                             line=dict(color=PRICE_C if task == "price" else DEMAND_C)))
    fig.update_layout(title=f"Actual vs predicted (last {len(x)} test samples)")
    c1.plotly_chart(style_fig(fig))
    sc = px.scatter(x=b["test_actual"], y=b["test_pred"], opacity=.5,
                    labels={"x": "Actual", "y": "Predicted"}, title="Prediction scatter",
                    color_discrete_sequence=[PRICE_C if task == "price" else DEMAND_C])
    lo, hi = min(b["test_actual"]), max(b["test_actual"])
    sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect",
                            line=dict(color="#ef4444", dash="dash")))
    c2.plotly_chart(style_fig(sc))

    if b["importance"]:
        imp = pd.DataFrame(b["importance"], columns=["Feature", "Importance"])
        st.plotly_chart(style_fig(px.bar(imp.iloc[::-1], x="Importance", y="Feature",
                                         orientation="h", title="Top features",
                                         color_discrete_sequence=[PRICE_C]), 420))

# ==========================================================================
# Batch prediction
# ==========================================================================
elif page == "📁 Batch Prediction":
    hero("📁 Batch Prediction", "Upload a CSV file and get price and demand predictions "
                               "for every row.")
    pb = pair["price"]
    with st.expander("📄 Required columns", expanded=False):
        st.code(", ".join(pb["raw_inputs"]))
    sample = raw.tail(20)[pb["raw_inputs"]]
    st.download_button("⬇️ Download sample CSV", sample.to_csv(index=False),
                       file_name=f"sample_dataset{db}.csv", mime="text/csv")

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        df.columns = [c.strip() for c in df.columns]
        try:
            price, demand = predict_price_demand(db, df, pair)
            out = df.copy()
            out["Predicted_Price"] = np.round(price, 2)
            out["Predicted_Demand"] = np.round(demand, 0)
            c = st.columns(3)
            kpi(c[0], "🧾", "Rows predicted", f"{len(out):,}")
            kpi(c[1], "💲", "Avg predicted price", f"$ {price.mean():.2f}")
            kpi(c[2], "📦", "Total predicted demand", f"{demand.sum():,.0f}")
            st.write("")
            st.dataframe(out, width="stretch", hide_index=True)
            st.download_button("⬇️ Download predictions", out.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv",
                               type="primary")
        except Exception as e:
            st.error(f"Could not predict: {e}")
