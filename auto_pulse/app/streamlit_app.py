"""Auto Pulse – Precision Car Pricing and Dynamic Comparison (Streamlit app).

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from autopulse import load_config, resolve
from autopulse.data import TARGET, clean, load_raw
from autopulse.features import INPUT_COLUMNS
from autopulse.predict import complete_input, load_artifacts

st.set_page_config(page_title="Auto Pulse", page_icon="🚗", layout="wide")

LOGOS_URL = ("https://raw.githubusercontent.com/KaiHaVertzz29/"
             "Auto-Pulse-Car-Price-Prediction-and-Dynamic-Comparision/main/car_logos.csv")
PRICE_BANDS = [0, 30000, 60000, 100000, 200000, float("inf")]
BAND_LABELS = ["Entry-Level", "Mid-Range", "Premium/Executive", "Luxury/High-End", "Ultra-Luxury/Exotic"]
ACCENT = "#2a6fdb"


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading listings…")
def get_data() -> pd.DataFrame:
    df = clean(load_raw())
    df["price_band"] = pd.cut(df[TARGET], PRICE_BANDS, labels=BAND_LABELS).astype(str)
    df["band_score"] = pd.cut(df[TARGET], PRICE_BANDS, labels=False) + 1
    return df


@st.cache_resource(show_spinner="Loading model…")
def get_model():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_logos() -> dict:
    try:
        lg = pd.read_csv(LOGOS_URL)
        return dict(zip(lg.Brand.str.lower(), lg.Link))
    except Exception:
        return {}


def usd(x: float) -> str:
    return f"${x:,.0f}"


# --------------------------------------------------------------------------- charts
def bar(df, x, y, *, horizontal=False, color=None, title=None, sort="-y", height=320, fmt="$,.0f"):
    enc_x, enc_y = (alt.X(f"{y}:Q", title=None, axis=alt.Axis(format=fmt)),
                    alt.Y(f"{x}:N", sort="-x", title=None)) if horizontal else \
                   (alt.X(f"{x}:N", sort=sort, title=None),
                    alt.Y(f"{y}:Q", title=None, axis=alt.Axis(format=fmt)))
    c = alt.Chart(df, title=title).mark_bar(color=ACCENT if color is None else None).encode(
        x=enc_x, y=enc_y, tooltip=[x, alt.Tooltip(y, format=fmt)])
    if color:
        c = c.encode(color=alt.Color(f"{color}:N", legend=None))
    st.altair_chart(c.properties(height=height), use_container_width=True)


def donut(df, cat, val, title=None, height=300):
    c = alt.Chart(df, title=title).mark_arc(innerRadius=60).encode(
        theta=f"{val}:Q",
        color=alt.Color(f"{cat}:N", sort=alt.EncodingSortField(field=val, order="descending")),
        order=alt.Order(f"{val}:Q", sort="descending"),
        tooltip=[cat, alt.Tooltip(val, format=".1f")])
    st.altair_chart(c.properties(height=height), use_container_width=True)


def line(df, x, y, title=None, color=None, height=300):
    c = alt.Chart(df, title=title).mark_line(point=True).encode(
        x=alt.X(f"{x}:O", title=None), y=alt.Y(f"{y}:Q", title=None, axis=alt.Axis(format="$,.0f")),
        tooltip=[x, alt.Tooltip(y, format="$,.0f")])
    c = c.encode(color=f"{color}:N") if color else c.mark_line(point=True, color=ACCENT)
    st.altair_chart(c.properties(height=height), use_container_width=True)


def share(series: pd.Series, name: str) -> pd.DataFrame:
    s = series.value_counts(normalize=True) * 100
    return s.rename("share").rename_axis(name).reset_index()


# --------------------------------------------------------------------------- pages
def page_home():
    st.title(":orange[Auto Pulse]")
    st.caption("Precision car pricing and dynamic comparison — Vietnamese used & new car listings (bonbanh.com)")
    model, meta = get_model()
    m = meta["metrics"]["test"]["new_model"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Listings", f"{meta['metrics']['dataset']['rows_clean']:,}")
    c2.metric("Typical error (median)", f"{m['median_ape']*100:.1f}%")
    c3.metric("Predictions within 10%", f"{m['within_10pct']*100:.0f}%")
    c4.metric("R² (log price)", f"{m['r2_log']:.3f}")
    st.markdown("""
* **Predict** – estimate a car's price with an 80% price range and comparable listings
* **Compare** – brand vs brand, model vs model, or the whole dataset
* **Insights** – market share and price structure by body type, colour and brand
* **Explore & Download** – filter the listings and export them as CSV
* **Model Performance** – how accurate the model is and how it was built
""")


def page_predict():
    df = get_data()
    model, meta = get_model()
    models = meta["models"]
    st.header(":blue[Predict a car's price]")

    with st.sidebar:
        st.markdown("### :orange[Car details]")
        brand = st.selectbox("Brand", sorted(models), index=sorted(models).index("Toyota"))
        grades = sorted(models[brand], key=lambda g: -models[brand][g]["n"])
        grade = st.selectbox("Model", grades)
        info = models[brand][grade]
        variant = st.selectbox("Version / trim (optional)", ["Not sure"] + info["variants"],
                               help="Taken from listing titles, e.g. 'Wildtrak 3.2L 4x4 AT'. "
                                    "Picking one noticeably improves accuracy.")
        variant = None if variant == "Not sure" else variant
        condition = st.radio("Condition", ["Used car", "New car"], horizontal=True)
        y0, y1 = meta["year_range"]
        year = st.slider("Year of manufacture", y0, y1, value=min(y1, 2019) if condition == "Used car" else y1)
        mileage = 0
        if condition == "Used car":
            default_km = int(min(15000 * max(1, 2023 - year), 300000))
            mileage = st.number_input("Mileage (km)", 0, 1_000_000, default_km, step=1000)

        base = complete_input({"brand": brand, "grade": grade, "variant": variant}, meta)
        with st.expander("More details (pre-filled with typical values)"):
            def pick(label, key, opts):
                opts = list(opts)
                val = base.get(key)
                return st.selectbox(label, opts, index=opts.index(val) if val in opts else 0)
            car_type = pick("Body type", "car_model", info["car_types"] + [o for o in meta["options"]["car_model"] if o not in info["car_types"]])
            transmission = pick("Transmission", "transmission", meta["options"]["transmission"])
            drive = pick("Drive type", "drive_type", meta["options"]["drive_type"])
            engine_type = pick("Fuel / engine type", "engine_type", meta["options"]["engine_type"])
            engine_cap = st.number_input("Engine capacity (L)", 0.0, 10.0, float(base.get("engine_capacity") or 2.0), 0.1)
            origin = pick("Origin", "origin", meta["options"]["origin"])
            ext = pick("Exterior colour", "exterior_color", meta["options"]["exterior_color"])
            inn = pick("Interior colour", "interior_color", meta["options"]["interior_color"])
            seats = st.number_input("Seats", 1, 50, int(base.get("seating_capacity") or 5))
        go = st.button("Predict price 🚘", type="primary", width="stretch")

    if not go:
        st.info("Choose a car in the sidebar and press **Predict price**. Brand, model, condition and year "
                "are the essentials; everything else is pre-filled with the most common value for that model.")
        return

    car = {"brand": brand, "grade": grade, "variant": variant, "condition": condition,
           "year_of_manufacture": year, "mileage": mileage, "car_model": car_type,
           "transmission": transmission, "drive_type": drive, "engine_type": engine_type,
           "engine_capacity": engine_cap, "origin": origin, "exterior_color": ext,
           "interior_color": inn, "seating_capacity": seats}
    row = complete_input(car, meta)
    X = pd.DataFrame([{c: row.get(c) for c in INPUT_COLUMNS}])
    res = model.predict_interval(X).iloc[0]

    logo = get_logos().get(brand.lower())
    c0, c1, c2 = st.columns((1, 3, 3))
    if logo:
        c0.image(logo, width=90)
    c1.metric(f"{brand} {grade}{' ' + variant if variant else ''} · {year}", usd(res.price))
    c2.metric(f"Likely range ({int(model.interval_coverage_*100)}% of cars)", f"{usd(res.low)} – {usd(res.high)}")
    if info["n"] < 30:
        st.warning(f"Only {info['n']} listings of this model in the data — treat the estimate with extra caution.")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Estimated value by year of manufacture")
        years = list(range(max(y0, year - 8), min(y1, year + 4) + 1))
        Xy = pd.concat([X.assign(year_of_manufacture=yy,
                                 mileage=0 if condition == "New car" else 15000 * max(1, 2023 - yy))
                        for yy in years], ignore_index=True)
        curve = model.predict_interval(Xy).assign(year=years)
        band = alt.Chart(curve).mark_area(opacity=0.2, color=ACCENT).encode(
            x=alt.X("year:O", title=None), y=alt.Y("low:Q", title=None, axis=alt.Axis(format="$,.0f")), y2="high:Q")
        ln = alt.Chart(curve).mark_line(point=True, color=ACCENT).encode(
            x="year:O", y="price:Q", tooltip=["year", alt.Tooltip("price", format="$,.0f")])
        st.altair_chart((band + ln).properties(height=300), use_container_width=True)
        st.caption("Mileage assumed at ~15,000 km/year for this curve.")
    with right:
        st.markdown("##### Comparable listings in the data")
        comp = df[(df.brand == brand) & (df.grade == grade) & (df.condition == condition)
                  & (df.year_of_manufacture.between(year - 1, year + 1))]
        if variant:
            same = comp[comp.variant == variant]
            comp = same if len(same) >= 3 else comp
        if len(comp):
            st.write(f"{len(comp)} listings · median {usd(comp[TARGET].median())}")
            st.dataframe(comp[["car_name", "year_of_manufacture", "mileage", TARGET]]
                         .sort_values(TARGET).rename(columns={TARGET: "price_usd"}).head(50),
                         hide_index=True, width="stretch")
        else:
            st.write("No close matches (same model, condition, ±1 year).")


def page_compare():
    df = get_data()
    kind = st.sidebar.radio("Comparison", ["Brand vs Brand", "Model vs Model", "Whole dataset"])
    if kind == "Brand vs Brand":
        brands = df.brand.value_counts().index.tolist()
        c1, c2 = st.columns(2)
        b1 = c1.selectbox("First brand", brands, index=0)
        b2 = c2.selectbox("Second brand", brands, index=1)
        for col, b in ((c1, b1), (c2, b2)):
            d = df[df.brand == b]
            with col:
                st.markdown(f"#### {b}")
                st.write(f"{len(d):,} listings · median {usd(d[TARGET].median())} · "
                         f"mostly **{d.price_band.mode()[0]}** (avg score {d.band_score.mean():.1f}/5)")
                line(d[d.year_of_manufacture > 2000].groupby("year_of_manufacture")[TARGET].median().reset_index(),
                     "year_of_manufacture", TARGET, title="Median price by year")
                top = d.grade.value_counts().head(15).index
                bar(d[d.grade.isin(top)].groupby("grade")[TARGET].median().reset_index(), "grade", TARGET,
                    title="Median price by model (top 15 by listings)")
                bar(d.groupby("car_model")[TARGET].median().reset_index(), "car_model", TARGET,
                    title="Median price by body type")
                st.markdown("Models per body type")
                st.write({k: int(v) for k, v in d.groupby("car_model").grade.nunique().items()})
                donut(share(d.drive_type, "drive_type"), "drive_type", "share", title="Drive type (%)")
                donut(share(d.engine_type, "engine_type"), "engine_type", "share", title="Engine type (%)")

    elif kind == "Model vs Model":
        brands = df.brand.value_counts().index.tolist()
        c1, c2 = st.columns(2)
        picks = []
        for col, i in ((c1, 0), (c2, 1)):
            b = col.selectbox(f"Brand {i+1}", brands, index=i, key=f"b{i}")
            g = col.selectbox(f"Model {i+1}", df[df.brand == b].grade.value_counts().index.tolist(), key=f"g{i}")
            picks.append((b, g))
        sub = pd.concat([df[(df.brand == b) & (df.grade == g)].assign(car=f"{b} {g}") for b, g in picks])
        st.altair_chart(alt.Chart(sub, title="Price vs year (each dot is a listing)").mark_circle(opacity=0.5).encode(
            x=alt.X("year_of_manufacture:Q", scale=alt.Scale(zero=False), title=None),
            y=alt.Y(f"{TARGET}:Q", axis=alt.Axis(format="$,.0f"), title=None),
            color="car:N", tooltip=["car_name", "mileage", alt.Tooltip(TARGET, format="$,.0f")]
        ).properties(height=380), use_container_width=True)
        summary = sub.groupby("car").agg(listings=(TARGET, "size"), median_price=(TARGET, "median"),
                                         median_year=("year_of_manufacture", "median"),
                                         median_km=("mileage", "median"),
                                         engine_l=("engine_capacity", "median"),
                                         seats=("seating_capacity", "median"),
                                         automatic_share=("transmission", lambda s: (s == "Automatic").mean()))
        st.dataframe(summary.style.format({"median_price": "${:,.0f}", "median_km": "{:,.0f}",
                                           "automatic_share": "{:.0%}", "median_year": "{:.0f}"}),
                     width="stretch")
        line(sub.groupby(["car", "year_of_manufacture"])[TARGET].median().reset_index(),
             "year_of_manufacture", TARGET, color="car", title="Median price by year")

    else:
        num = ["mileage", "seating_capacity", "year_of_manufacture", TARGET, "engine_capacity"]
        cat = ["condition", "car_model", "exterior_color", "interior_color", "transmission",
               "drive_type", "brand", "engine_type", "origin"]
        c1, c2 = st.columns(2)
        n = c1.selectbox("Numeric column", num, index=3)
        c = c2.selectbox("Group by", cat, index=1)
        log = st.checkbox("Log scale", value=(n == TARGET))
        scale = alt.Scale(type="log") if log else alt.Scale()
        st.altair_chart(alt.Chart(df.dropna(subset=[n])).mark_bar(color=ACCENT).encode(
            x=alt.X(f"{n}:Q", bin=alt.Bin(maxbins=60), title=n), y=alt.Y("count()", title=None)
        ).properties(height=260, title=f"Distribution of {n}"), use_container_width=True)
        top = df[c].value_counts().head(20).index
        st.altair_chart(alt.Chart(df[df[c].isin(top)].dropna(subset=[n])).mark_boxplot().encode(
            x=alt.X(f"{c}:N", title=None), y=alt.Y(f"{n}:Q", scale=scale, title=None), color=alt.Color(f"{c}:N", legend=None)
        ).properties(height=360, title=f"{n} by {c}"), use_container_width=True)


def page_insights():
    df = get_data()
    st.header(":blue[Insights]")
    st.caption("Shares and prices describe this dataset only, not the whole market.")
    sel = st.selectbox("Topic", ["Body type", "Exterior colour", "Brand", "Numbers"])
    if sel == "Body type":
        c1, c2 = st.columns(2)
        with c1:
            bar(df.groupby("car_model")[TARGET].median().reset_index(), "car_model", TARGET,
                horizontal=True, title="Median price by body type")
            t = st.selectbox("Brand share within body type", df.car_model.value_counts().index.tolist())
        with c2:
            donut(share(df.car_model, "car_model"), "car_model", "share", title="Share of listings (%)")
        s = share(df[df.car_model == t].brand, "brand")
        s.loc[s.share < 2, "brand"] = "Other (<2%)"
        donut(s.groupby("brand", as_index=False).share.sum(), "brand", "share", title=f"Brands among {t} (%)")
    elif sel == "Exterior colour":
        bar(df.groupby("exterior_color")[TARGET].median().reset_index(), "exterior_color", TARGET,
            title="Median price by colour")
        donut(share(df.exterior_color, "exterior_color"), "exterior_color", "share", title="Colour share (%)")
    elif sel == "Brand":
        bar(df.groupby("brand")[TARGET].median().reset_index(), "brand", TARGET, title="Median price by brand", height=380)
        st.markdown("**Price score** – Entry 1 · Mid 2 · Premium 3 · Luxury 4 · Exotic 5")
        score = df.groupby("brand").band_score.mean().round(2).reset_index()
        bar(score, "brand", "band_score", title="Average price score by brand", fmt=".1f", height=380)
        cat = st.selectbox("Brands whose typical car falls in", BAND_LABELS)
        names = score[score.band_score.round() == BAND_LABELS.index(cat) + 1].brand
        sub = df[df.brand.isin(names)]
        if len(sub):
            bar(sub.groupby("brand")[TARGET].median().reset_index(), "brand", TARGET, title=f"{cat} brands")
        else:
            st.write("No brand averages into this category.")
        b = st.selectbox("Model share for brand", df.brand.value_counts().index.tolist())
        s = share(df[df.brand == b].grade, "grade").head(15)
        donut(s, "grade", "share", title=f"{b}: top models (% of listings)")
    else:
        for col in ["year_of_manufacture", "num_of_doors", "engine_capacity"]:
            bar(df[col].value_counts().rename("count").rename_axis(col).reset_index(), col, "count",
                sort="x", fmt=",.0f", title=col, height=220)


def page_download():
    df = get_data()
    st.header("Explore & download")
    sb = st.sidebar
    sb.subheader("Filters")
    cond = sb.multiselect("Condition", sorted(df.condition.unique()))
    yr = sb.slider("Year", int(df.year_of_manufacture.min()), int(df.year_of_manufacture.max()),
                   (int(df.year_of_manufacture.min()), int(df.year_of_manufacture.max())))
    band = sb.multiselect("Price category", BAND_LABELS)
    brands = sb.multiselect("Brand", sorted(df.brand.unique()))
    grades = sb.multiselect("Model", sorted(df[df.brand.isin(brands)].grade.unique()) if brands else [])
    trans = sb.multiselect("Transmission", sorted(df.transmission.unique()))
    lo, hi = int(df[TARGET].min()), int(df[TARGET].max())
    pr = sb.slider("Price (USD)", lo, hi, (lo, hi), step=500)

    f = df[df.year_of_manufacture.between(*yr) & df[TARGET].between(*pr)]
    for col, vals in (("condition", cond), ("price_band", band), ("brand", brands),
                      ("grade", grades), ("transmission", trans)):
        if vals:
            f = f[f[col].isin(vals)]
    cols = ["car_name", "brand", "grade", "variant", "condition", "year_of_manufacture", "mileage",
            "car_model", "transmission", "drive_type", "engine_type", "engine_capacity", "origin",
            "exterior_color", "interior_color", "seating_capacity", TARGET, "price_band", "url"]
    f = f[[c for c in cols if c in f]].reset_index(drop=True)
    st.write(f"**{len(f):,}** listings match")
    st.dataframe(f, width="stretch", height=480)
    st.download_button("Download filtered CSV", f.to_csv(index=False), "filtered_car_data.csv", "text/csv")


def page_performance():
    _, meta = get_model()
    m = meta["metrics"]
    st.header("Model performance")
    new, old, served = (m["test"]["new_model"], m["test"]["baseline_original_notebook"],
                        m["test"]["baseline_as_served_by_original_app"])
    rows = [("Median % error", "median_ape", "{:.1%}"), ("Mean % error (MAPE)", "mape", "{:.1%}"),
            ("Within 10% of real price", "within_10pct", "{:.1%}"), ("Within 20%", "within_20pct", "{:.1%}"),
            ("MAE (USD)", "mae", "${:,.0f}"), ("R² (log price)", "r2_log", "{:.4f}"), ("R² (USD)", "r2", "{:.4f}")]
    tbl = pd.DataFrame({"Metric": [r[0] for r in rows],
                        "Original app (as deployed)": [r[2].format(served[r[1]]) for r in rows],
                        "Original model": [r[2].format(old[r[1]]) for r in rows],
                        "New model": [r[2].format(new[r[1]]) for r in rows]})
    st.dataframe(tbl, hide_index=True, width="stretch")
    st.caption(f"Held-out test set of {new['n']:,} listings never seen in training. "
               f"80% price range contains the real price for {new['interval_coverage']:.0%} of test cars.")
    fig_dir = resolve(load_config()["artifacts"]["figures_dir"])
    c1, c2 = st.columns(2)
    for col, name in ((c1, "error_by_price_band.png"), (c2, "pred_vs_actual.png")):
        p = fig_dir / name
        if p.exists():
            col.image(str(p))
    p = fig_dir / "feature_importance.png"
    if p.exists():
        st.image(str(p), width=520)
    with st.expander("Raw metrics JSON"):
        st.json(m)


PAGES = {"Home": page_home, "Predict": page_predict, "Compare": page_compare,
         "Insights": page_insights, "Explore & Download": page_download,
         "Model Performance": page_performance}


def main():
    choice = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    PAGES[choice]()


if __name__ == "__main__":
    main()
