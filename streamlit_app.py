"""Ames House Price Dashboard: market overview, price estimator, model performance."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from house_price import config as C  # noqa: E402
from house_price.predict import load_metrics, load_model, load_schema, make_input_row, predict_frame  # noqa: E402

st.set_page_config(page_title="Ames House Price Dashboard", page_icon="🏠", layout="wide")

ACCENT = "#2563EB"
GREY = "#94A3B8"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [ACCENT, "#F59E0B", "#10B981", "#EF4444", "#8B5CF6"]

NEIGHBORHOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State Univ.", "Sawyer": "Sawyer", "SawyerW": "Sawyer West",
    "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland", "Veenker": "Veenker",
}
QUALITY = {"Ex": "Excellent", "Gd": "Good", "TA": "Typical / average", "Fa": "Fair", "Po": "Poor",
           "NA": "None"}
BLDG = {"1Fam": "Single-family detached", "2fmCon": "Two-family conversion", "Duplex": "Duplex",
        "TwnhsE": "Townhouse (end unit)", "Twnhs": "Townhouse (inside unit)"}
STYLE = {"1Story": "One story", "1.5Fin": "1½ story (finished)", "1.5Unf": "1½ story (unfinished)",
         "2Story": "Two story", "2.5Fin": "2½ story (finished)", "2.5Unf": "2½ story (unfinished)",
         "SFoyer": "Split foyer", "SLvl": "Split level"}


def usd(x: float) -> str:
    return f"${x:,.0f}"


def usd_k(x: float) -> str:
    """Compact dollars for metric cards, e.g. $163k."""
    if abs(x) < 1000:
        return usd(x)
    return f"${x / 1000:,.1f}k" if abs(x) < 100_000 else f"${x / 1000:,.0f}k"


# ---------------------------------------------------------------- data & model
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(C.TRAIN_CSV)
    df["NeighborhoodName"] = df["Neighborhood"].map(NEIGHBORHOODS).fillna(df["Neighborhood"])
    df["PricePerSqFt"] = df["SalePrice"] / df["GrLivArea"]
    return df


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


@st.cache_data
def artifacts():
    return (load_metrics(), load_schema(), pd.read_csv(C.COMPARISON_PATH),
            pd.read_csv(C.HOLDOUT_PATH), pd.read_csv(C.IMPORTANCE_PATH))


df = load_data()
model = get_model()
metrics, schema, comparison, holdout, importance = artifacts()


# ---------------------------------------------------------------- pages
def page_overview():
    st.title("Ames housing market")
    st.caption("1,460 residential sales in Ames, Iowa, 2006–2010 (Kaggle training data).")

    with st.expander("Filters", expanded=True):
        c1, c2, c3 = st.columns([2, 1, 1])
        nb = c1.multiselect("Neighbourhood", sorted(df["NeighborhoodName"].unique()))
        years = c2.slider("Year sold", 2006, 2010, (2006, 2010))
        qual = c3.slider("Overall quality", 1, 10, (1, 10))
    d = df[df["YrSold"].between(*years) & df["OverallQual"].between(*qual)]
    if nb:
        d = d[d["NeighborhoodName"].isin(nb)]
    if d.empty:
        st.warning("No sales match these filters.")
        return

    k = st.columns(4)
    k[0].metric("Sales", f"{len(d):,}")
    k[1].metric("Median price", usd_k(d["SalePrice"].median()))
    k[2].metric("Median $/sq ft", usd(d["PricePerSqFt"].median()))
    k[3].metric("Median size", f"{d['GrLivArea'].median():,.0f} sq ft")

    c1, c2 = st.columns(2)
    fig = px.histogram(d, x="SalePrice", nbins=50, title="Sale price distribution")
    fig.update_layout(xaxis_tickprefix="$", bargap=0.05, yaxis_title="Houses")
    c1.plotly_chart(fig, width="stretch")

    fig = px.scatter(d, x="GrLivArea", y="SalePrice", color="OverallQual", opacity=0.7,
                     color_continuous_scale="Blues", hover_data=["NeighborhoodName", "YearBuilt"],
                     title="Price vs living area, coloured by overall quality",
                     labels={"GrLivArea": "Above-ground living area (sq ft)", "OverallQual": "Quality"})
    fig.update_layout(yaxis_tickprefix="$")
    c2.plotly_chart(fig, width="stretch")

    by_nb = (d.groupby("NeighborhoodName")["SalePrice"].agg(["median", "count"])
             .sort_values("median").reset_index())
    fig = px.bar(by_nb, x="median", y="NeighborhoodName", orientation="h",
                 hover_data={"count": True}, title="Median sale price by neighbourhood",
                 labels={"median": "Median price", "NeighborhoodName": "", "count": "Sales"})
    fig.update_layout(xaxis_tickprefix="$", height=max(350, 24 * len(by_nb)))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    fig = px.box(d, x="OverallQual", y="SalePrice", title="Price by overall quality",
                 labels={"OverallQual": "Overall quality (1–10)"})
    fig.update_layout(yaxis_tickprefix="$")
    c1.plotly_chart(fig, width="stretch")

    decade = d.assign(Decade=(d["YearBuilt"] // 10) * 10).groupby("Decade")["SalePrice"].median().reset_index()
    fig = px.line(decade, x="Decade", y="SalePrice", markers=True, title="Median price by decade built")
    fig.update_layout(yaxis_tickprefix="$")
    c2.plotly_chart(fig, width="stretch")


def _select(container, label, col, labels=None, default=None):
    options = schema[col]["options"]
    default = default if default in options else schema[col]["default"]
    fmt = (lambda v: labels.get(v, v)) if labels else str
    return container.selectbox(label, options, index=options.index(default), format_func=fmt)


@st.cache_data
def similar_house_defaults(neighborhood: str, quality: int) -> dict:
    """Schema whose defaults come from sales in the same neighbourhood with similar quality."""
    peers = df[(df["Neighborhood"] == neighborhood) & df["OverallQual"].between(quality - 1, quality + 1)]
    if len(peers) < 5:
        peers = df[df["OverallQual"].between(quality - 1, quality + 1)]
    local = {}
    for col, spec in schema.items():
        local[col] = dict(spec)
        if spec["type"] == "numeric" and peers[col].notna().any():
            local[col]["default"] = float(peers[col].median())
        elif spec["type"] == "categorical":
            local[col]["default"] = peers[col].fillna("NA").mode().iloc[0]
    return local


def page_estimator():
    st.title("Price estimator")
    st.caption("Describe a house. Details you don't set are filled in from similar sales "
               "(same neighbourhood, similar overall quality).")

    with st.form("house"):
        st.subheader("Location and type")
        c = st.columns(3)
        nbhd = _select(c[0], "Neighbourhood", "Neighborhood", NEIGHBORHOODS, "CollgCr")
        bldg = _select(c[1], "Building type", "BldgType", BLDG)
        style = _select(c[2], "House style", "HouseStyle", STYLE)

        st.subheader("Quality and age")
        c = st.columns(4)
        oq = c[0].slider("Overall quality", 1, 10, 6, help="Material and finish, 1 = very poor, 10 = very excellent")
        oc = c[1].slider("Overall condition", 1, 10, 5)
        yb = c[2].number_input("Year built", 1872, 2010, 1990)
        yr = c[3].number_input("Year remodelled", 1950, 2010, 1995,
                               help="Same as year built if never remodelled")
        c = st.columns(3)
        exq = _select(c[0], "Exterior quality", "ExterQual", QUALITY, "TA")
        kq = _select(c[1], "Kitchen quality", "KitchenQual", QUALITY, "TA")
        air = c[2].radio("Central air conditioning", ["Y", "N"], horizontal=True,
                         format_func=lambda v: "Yes" if v == "Y" else "No")

        st.subheader("Size and rooms")
        c = st.columns(4)
        first = c[0].number_input("1st floor area (sq ft)", 300, 5000, 1100, step=50)
        second = c[1].number_input("2nd floor area (sq ft)", 0, 2500, 0, step=50)
        bsmt = c[2].number_input("Basement area (sq ft)", 0, 6000, 1000, step=50)
        lot = c[3].number_input("Lot area (sq ft)", 1300, 220000, 9500, step=250)
        c = st.columns(5)
        beds = c[0].number_input("Bedrooms", 0, 8, 3)
        full = c[1].number_input("Full bathrooms", 0, 4, 2)
        half = c[2].number_input("Half bathrooms", 0, 2, 0)
        fire = c[3].number_input("Fireplaces", 0, 3, 1)
        cars = c[4].number_input("Garage capacity (cars)", 0, 4, 2)

        submitted = st.form_submit_button("Estimate price", type="primary", width="stretch")

    living = first + second
    rooms = int(np.clip(beds + 3, 2, 14))
    overrides = {
        "Neighborhood": nbhd, "BldgType": bldg, "HouseStyle": style,
        "OverallQual": oq, "OverallCond": oc, "YearBuilt": yb, "YearRemodAdd": max(yr, yb),
        "ExterQual": exq, "KitchenQual": kq, "CentralAir": air,
        "1stFlrSF": first, "2ndFlrSF": second, "GrLivArea": living, "LowQualFinSF": 0,
        "TotalBsmtSF": bsmt, "BsmtFinSF1": min(bsmt, 400), "BsmtFinSF2": 0,
        "BsmtUnfSF": max(bsmt - 400, 0), "LotArea": lot,
        "BedroomAbvGr": beds, "TotRmsAbvGrd": rooms, "FullBath": full, "HalfBath": half,
        "Fireplaces": fire, "GarageCars": cars, "GarageArea": 0 if cars == 0 else 260 * cars,
        "GarageYrBlt": yb,
    }
    if bsmt == 0:
        overrides.update({c: "NA" for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]})
        overrides.update({"BsmtFullBath": 0, "BsmtHalfBath": 0})
    if cars == 0:
        overrides.update({c: "NA" for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]})
        overrides["GarageYrBlt"] = np.nan
    if fire == 0:
        overrides["FireplaceQu"] = "NA"

    schema_local = similar_house_defaults(nbhd, oq)
    row = make_input_row(overrides, schema_local)
    price = float(predict_frame(model, row)[0])
    lo = price * np.exp(metrics["log_residual_interval_80"]["p10"])
    hi = price * np.exp(metrics["log_residual_interval_80"]["p90"])

    if not submitted:
        st.info("Showing the estimate for the default house. Change the details and press **Estimate price**.")
    c = st.columns([1, 1, 1])
    c[0].metric("Estimated sale price", usd(price))
    c[1].metric("80% range", f"{usd_k(lo)} – {usd_k(hi)}",
                help="Based on the spread of errors on held-out houses: 8 in 10 sold within this range.")
    c[2].metric("Price per sq ft", usd(price / max(living, 1)))

    st.subheader("What if?")
    c1, c2 = st.columns(2)
    q_rows = pd.concat([make_input_row({**overrides, "OverallQual": q}, schema_local) for q in range(1, 11)])
    fig = px.line(x=list(range(1, 11)), y=predict_frame(model, q_rows), markers=True,
                  labels={"x": "Overall quality", "y": "Estimated price"},
                  title="Estimate as overall quality changes")
    fig.add_vline(x=oq, line_dash="dot", line_color=GREY)
    fig.update_layout(yaxis_tickprefix="$")
    c1.plotly_chart(fig, width="stretch")

    sizes = np.linspace(max(400, first * 0.5), first * 1.8, 12).round()
    s_rows = pd.concat([make_input_row({**overrides, "1stFlrSF": s, "GrLivArea": s + second}, schema_local)
                        for s in sizes])
    fig = px.line(x=sizes + second, y=predict_frame(model, s_rows), markers=True,
                  labels={"x": "Living area (sq ft)", "y": "Estimated price"},
                  title="Estimate as living area changes")
    fig.add_vline(x=living, line_dash="dot", line_color=GREY)
    fig.update_layout(yaxis_tickprefix="$")
    c2.plotly_chart(fig, width="stretch")

    st.subheader("Comparable sales")
    comps = df[df["Neighborhood"] == nbhd].copy()
    if comps.empty:
        comps = df.copy()
    comps["distance"] = (((comps["GrLivArea"] - living) / 400) ** 2
                         + ((comps["OverallQual"] - oq) / 1.5) ** 2
                         + ((comps["YearBuilt"] - yb) / 20) ** 2) ** 0.5
    comps = comps.nsmallest(6, "distance")
    st.dataframe(
        comps[["NeighborhoodName", "SalePrice", "GrLivArea", "OverallQual", "YearBuilt",
               "BedroomAbvGr", "GarageCars", "YrSold"]].rename(columns={
                   "NeighborhoodName": "Neighbourhood", "SalePrice": "Sold for", "GrLivArea": "Living area",
                   "OverallQual": "Quality", "YearBuilt": "Built", "BedroomAbvGr": "Beds",
                   "GarageCars": "Garage", "YrSold": "Year sold"}),
        hide_index=True, width="stretch",
        column_config={"Sold for": st.column_config.NumberColumn(format="$%,d")})


def page_performance():
    st.title("Model performance")
    h = metrics["holdout"]
    st.caption(f"Selected model: **{metrics['selected_model']}**, chosen by 5-fold cross-validation. "
               f"All scores below are on {metrics['n_holdout_rows']} houses the models never saw during training or tuning.")
    k = st.columns(4)
    k[0].metric("RMSLE", f"{h['rmsle']:.3f}", help="Root mean squared error of log prices (the Kaggle metric)")
    k[1].metric("Avg. error", usd_k(h["mae_usd"]), help=f"Mean absolute error: {usd(h['mae_usd'])}")
    k[2].metric("Avg. % error", f"{h['mape_pct']:.1f}%", help="Mean absolute percentage error")
    k[3].metric("R²", f"{h['r2']:.3f}", help="Share of price variance explained")

    st.subheader("Model comparison")
    comp = comparison.sort_values("cv_rmsle_mean", ascending=False)
    fig = go.Figure()
    fig.add_bar(y=comp["model"], x=comp["cv_rmsle_mean"], error_x=dict(array=comp["cv_rmsle_std"]),
                orientation="h", name="Cross-validation", marker_color=GREY)
    fig.add_bar(y=comp["model"], x=comp["holdout_rmsle"], orientation="h", name="Holdout",
                marker_color=ACCENT)
    fig.update_layout(barmode="group", xaxis_title="RMSLE (lower is better)", height=420,
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    table = comparison[["model", "cv_rmsle_mean", "cv_rmsle_std", "holdout_rmsle", "holdout_mae_usd",
                        "holdout_r2", "best_params"]].rename(columns={
        "model": "Model", "cv_rmsle_mean": "CV RMSLE", "cv_rmsle_std": "CV SD", "holdout_rmsle": "Holdout RMSLE",
        "holdout_mae_usd": "Holdout MAE", "holdout_r2": "Holdout R²", "best_params": "Tuned parameters"})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "CV RMSLE": st.column_config.NumberColumn(format="%.4f"),
        "CV SD": st.column_config.NumberColumn(format="%.4f"),
        "Holdout RMSLE": st.column_config.NumberColumn(format="%.4f"),
        "Holdout MAE": st.column_config.NumberColumn(format="$%,d"),
        "Holdout R²": st.column_config.NumberColumn(format="%.3f")})

    c1, c2 = st.columns(2)
    hd = holdout.assign(error_pct=(holdout["predicted"] - holdout["actual"]) / holdout["actual"] * 100,
                        NeighborhoodName=holdout["Neighborhood"].map(NEIGHBORHOODS))
    fig = px.scatter(hd, x="actual", y="predicted", opacity=0.7, hover_data=["NeighborhoodName", "GrLivArea"],
                     title="Predicted vs actual price (holdout)", labels={"actual": "Actual", "predicted": "Predicted"})
    lim = [hd[["actual", "predicted"]].min().min(), hd[["actual", "predicted"]].max().max()]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color=GREY), name="Perfect"))
    fig.update_layout(xaxis_tickprefix="$", yaxis_tickprefix="$", showlegend=False)
    c1.plotly_chart(fig, width="stretch")

    fig = px.histogram(hd, x="error_pct", nbins=40, title="Prediction error (%)",
                       labels={"error_pct": "Error (% of actual price)"})
    fig.update_layout(yaxis_title="Houses", bargap=0.05)
    c2.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    top = importance.head(15).iloc[::-1]
    fig = px.bar(top, x="importance_mean", y="feature", orientation="h", error_x="importance_std",
                 title="Most important inputs (permutation importance)",
                 labels={"importance_mean": "Increase in RMSLE when shuffled", "feature": ""})
    fig.update_layout(height=480)
    c1.plotly_chart(fig, width="stretch")

    nb_err = (hd.groupby("NeighborhoodName")["error_pct"].apply(lambda s: s.abs().median())
              .sort_values().reset_index())
    fig = px.bar(nb_err, x="error_pct", y="NeighborhoodName", orientation="h",
                 title="Median absolute error by neighbourhood (holdout)",
                 labels={"error_pct": "Median absolute error (%)", "NeighborhoodName": ""})
    fig.update_layout(height=480)
    c2.plotly_chart(fig, width="stretch")


def page_batch():
    st.title("Batch predictions")
    st.caption("Upload a CSV with the Kaggle columns. Missing columns are filled with typical values.")
    up = st.file_uploader("CSV file", type="csv")
    use_test = st.toggle("Use the Kaggle test set (1,459 houses) instead")
    if up is None and not use_test:
        return
    data = pd.read_csv(C.TEST_CSV) if use_test else pd.read_csv(up)
    missing = [c for c in schema if c not in data]
    for col in missing:
        default = schema[col]["default"]
        data[col] = np.nan if default == "NA" else default
    if missing:
        st.warning(f"{len(missing)} columns were missing and filled with typical values: "
                   + ", ".join(missing[:15]) + ("…" if len(missing) > 15 else ""))
    try:
        preds = predict_frame(model, data[[c for c in [C.ID_COL, *schema] if c in data]])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not score this file: {exc}")
        return
    out = data[[C.ID_COL]].copy() if C.ID_COL in data else pd.DataFrame({C.ID_COL: range(1, len(data) + 1)})
    out["PredictedPrice"] = preds.round(0)
    if "Neighborhood" in data:
        out["Neighborhood"] = data["Neighborhood"].map(NEIGHBORHOODS).fillna(data["Neighborhood"])
    k = st.columns(3)
    k[0].metric("Houses scored", f"{len(out):,}")
    k[1].metric("Median prediction", usd_k(out["PredictedPrice"].median()))
    k[2].metric("Range", f"{usd_k(out['PredictedPrice'].min())} – {usd_k(out['PredictedPrice'].max())}")
    fig = px.histogram(out, x="PredictedPrice", nbins=50, title="Predicted prices")
    fig.update_layout(xaxis_tickprefix="$", bargap=0.05, yaxis_title="Houses")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(out, hide_index=True, width="stretch",
                 column_config={"PredictedPrice": st.column_config.NumberColumn(format="$%,d")})
    st.download_button("Download predictions (CSV)", out.to_csv(index=False), "predictions.csv",
                       "text/csv", type="primary")


def page_about():
    st.title("About this project")
    st.markdown(f"""
**Goal.** Predict the sale price of a house in Ames, Iowa from 79 descriptive features
([Kaggle: House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)).

**Method**
- **No leakage.** Imputation, encoding, skew correction and scaling are fitted inside a scikit-learn
  pipeline on training folds only.
- **Domain-aware cleaning.** Missing values that mean "absent" (no garage, no pool) become their own
  category or zero; lot frontage is filled with the neighbourhood median.
- **Features.** Total floor area, total bathrooms, house and remodel age, quality × living area,
  ordinal encoding of quality ratings, log transform of skewed areas and of the target.
- **Outliers.** Two partial sales with very large living areas and low prices, flagged by the
  dataset's author, are removed from training data only.
- **Models.** Linear, Ridge, Lasso, ElasticNet, Random Forest, XGBoost and LightGBM, each tuned with
  5-fold randomized search, plus an equal-weight blend of ElasticNet, XGBoost and LightGBM.
- **Evaluation.** A 20% holdout, stratified by price, is used once for the final comparison.

**Selected model:** {metrics['selected_model']} · holdout RMSLE {metrics['holdout']['rmsle']:.4f} ·
MAE {usd(metrics['holdout']['mae_usd'])}

**Limits.** Sales are from 2006–2010 in one US city, so prices are not current and do not transfer
to other markets. The 80% range comes from holdout errors and is approximate.

Built by **Eyob Mulugeta** · [Source code](https://github.com/Jobmrtall/House-Price-Prediction-Using-Linear-Regression-Random-Forest-and-XGBoost)
""")


pg = st.navigation([
    st.Page(page_overview, title="Market overview", icon=":material/bar_chart:", url_path="overview", default=True),
    st.Page(page_estimator, title="Price estimator", icon=":material/calculate:", url_path="estimator"),
    st.Page(page_performance, title="Model performance", icon=":material/insights:", url_path="performance"),
    st.Page(page_batch, title="Batch predictions", icon=":material/upload_file:", url_path="batch"),
    st.Page(page_about, title="About", icon=":material/info:", url_path="about"),
])
pg.run()
