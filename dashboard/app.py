"""UrbanPulse AI dashboard.  Run: streamlit run dashboard/app.py"""

import json
import os

# One forecast is 66 rows. Threads only add waiting on a busy machine. Must precede scikit-learn.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from urbanpulse.config import PROCESSED, REPORTS, load_config
from urbanpulse.experiments import registry
from urbanpulse.forecast import STEP, actual_at, load_bundle, predict_at
from urbanpulse.geo import GEOJSON, load_geo
from urbanpulse.preprocessing import DROPOFFS, load_demand, manhattan_zones
from urbanpulse.visualization import (
    ACTUAL,
    BASELINE,
    MODES,
    MUTED,
    PREDICTED,
    SEQUENTIAL,
    demand_map,
    load_geojson,
)

st.set_page_config(page_title="UrbanPulse AI", page_icon=":material/local_taxi:", layout="wide")

RESULTS = REPORTS / "evaluation" / "final_results.json"
PREDICTIONS = PROCESSED / "holdout_predictions.parquet"
MODEL = "urbanpulse_model"
LABELS = {
    MODEL: "UrbanPulse model",
    "previous_interval": "Previous 15 min",
    "same_time_yesterday": "Same time yesterday",
    "same_time_last_week": "Same time last week",
    "zone_time_of_week_mean": "Zone x time-of-week mean",
    "rolling_4_week_mean": "Mean of last 4 weeks",
    "zero": "Always zero",
}
SEGMENTS = {
    "weekday": "Weekday",
    "weekend": "Weekend",
    "night_00_06": "Night, 00-06",
    "morning_06_12": "Morning, 06-12",
    "afternoon_12_18": "Afternoon, 12-18",
    "evening_18_24": "Evening, 18-24",
    "peak": "Busy cells, 51 or more",
    "mid": "Medium cells, 10-50",
    "low": "Quiet cells, 9 or fewer",
}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@st.cache_data
def results() -> dict:
    return json.loads(RESULTS.read_text())


@st.cache_data
def predictions() -> pd.DataFrame:
    return pd.read_parquet(PREDICTIONS)


@st.cache_data
def demand() -> pd.DataFrame:
    return load_demand()


@st.cache_data
def aux() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(DROPOFFS), pd.read_parquet(PROCESSED / "weather.parquet")


@st.cache_resource
def serving() -> tuple:
    return load_bundle(), load_geo()


@st.cache_data
def zones() -> pd.DataFrame:
    g = load_geo()
    return pd.DataFrame(
        {"zone": g.zones, "name": list(manhattan_zones().values()), "lat": g.lat, "lon": g.lon}
    )


@st.cache_data
def shapes() -> dict:
    return load_geojson()


def fmt(ts: pd.Timestamp) -> str:
    return f"{ts:%a %d %b %Y, %H:%M}"


def pick_time(label: str, lo: pd.Timestamp, hi: pd.Timestamp, key: str) -> pd.Timestamp:
    """Date and time inputs restricted to [lo, hi]; out-of-range choices are clamped and said so."""
    a, b = st.columns(2)
    default = pd.Timestamp("2026-10-15 18:00")
    day = a.date_input(f"{label} date", default.date(), lo.date(), hi.date(), key=f"{key}_d")
    clock = b.time_input(f"{label} time", default.time(), step=900, key=f"{key}_t")
    ts = pd.Timestamp.combine(day, clock).floor(STEP)
    clamped = min(max(ts, lo), hi)
    if clamped != ts:
        st.warning(f"{fmt(ts)} is outside the available range. Showing {fmt(clamped)}.")
    return clamped


def show_map(frame: pd.DataFrame, key: str) -> None:
    observed = frame["actual"].notna().any()
    options = MODES if observed else MODES[:1]
    mode = st.segmented_control("Bars show", options, default=options[0], key=f"{key}_mode")
    mode = mode or options[0]
    st.pydeck_chart(demand_map(frame, shapes(), mode, vmax=120), height=620)
    if mode == "Predicted beside actual":
        text = (
            f"<span style='color:{PREDICTED}'>&#9632;</span> Predicted &nbsp; "
            f"<span style='color:{ACTUAL}'>&#9632;</span> Actual"
        )
    elif mode.startswith("Error"):
        text = (
            "<span style='color:#eb6263'>&#9632;</span> Busier than forecast &nbsp; "
            "<span style='color:#338ced'>&#9632;</span> Quieter than forecast. "
            "Bar heights are 3x the demand scale."
        )
    else:
        ramp = ", ".join(SEQUENTIAL)
        text = (
            "0 <span style='display:inline-block;width:160px;height:10px;"
            f"background:linear-gradient(90deg,{ramp})'></span> 120+ pickups per 15 min"
        )
    st.markdown(text, unsafe_allow_html=True)


def ranked(frame: pd.DataFrame) -> None:
    cols = {"name": "Zone", "predicted": "Predicted", "actual": "Actual"}
    t = frame[list(cols)].rename(columns=cols).sort_values("Predicted", ascending=False)
    num = {c: st.column_config.NumberColumn(format="%.1f") for c in ("Predicted", "Actual")}
    st.markdown("**Highest predicted demand**")
    st.dataframe(t.head(8), hide_index=True, column_config=num)
    st.markdown("**Lowest predicted demand**")
    st.dataframe(t.tail(5).iloc[::-1], hide_index=True, column_config=num)


def overview() -> None:
    r, p = results(), predictions()
    st.info(
        "**Offline predictions on historical data.** The model never saw September-October 2026 "
        "during training or selection. This is not a live feed.",
        icon=":material/history:",
    )
    t = pick_time("Target interval", p["ts"].min(), p["ts"].max(), "ov")
    now = p[p["ts"] == t].merge(zones(), on="zone")
    pooled = r["models"][MODEL]["pooled"]
    c = st.columns(5)
    c[0].metric("Target interval", f"{t:%H:%M}-{t + STEP:%H:%M}", help=fmt(t))
    c[1].metric("Forecast made at", f"{t - (r['lead_steps'] - 1) * STEP:%H:%M}")
    c[2].metric("Predicted pickups", f"{now['predicted'].sum():,.0f}")
    c[3].metric("Actual pickups", f"{now['actual'].sum():,.0f}")
    c[4].metric(
        "Holdout MAE", f"{pooled['mae']:.2f}", help="Pickups per zone per 15 min, Sep-Oct 2026"
    )
    left, right = st.columns([3, 1.5])
    with left:
        show_map(now, "ov")
    with right:
        ranked(now)


def live_style() -> None:
    st.warning(
        "**Simulated forecast.** The model runs now, but on recorded history cut off at the chosen "
        "clock time. TLC publishes trips about two months late, so no real-time forecast exists.",
        icon=":material/science:",
    )
    bundle, geo = serving()
    d = demand()
    end = d.index[-1] + STEP
    origin = pick_time("Pretend it is", pd.Timestamp("2026-09-01"), end, "live")
    drop, wx = aux()
    f = predict_at(bundle, d, geo, origin, drop, wx)
    target = f["target_start"].iloc[0]
    f["actual"] = actual_at(d, target)
    f["latest"] = actual_at(d, origin - STEP)
    f = f.merge(zones(), on="zone")
    seen = f["actual"].notna().any()
    c = st.columns(4)
    c[0].metric("Clock", f"{origin:%H:%M}", help=fmt(origin))
    c[1].metric("Forecast interval", f"{target:%H:%M}-{target + STEP:%H:%M}")
    c[2].metric("Predicted pickups", f"{f['predicted'].sum():,.0f}")
    c[3].metric("What happened", f"{f['actual'].sum():,.0f}" if seen else "Not in the data")
    left, right = st.columns([3, 1.9])
    with left:
        show_map(f, "live")
    with right:
        st.markdown("**Expected change from the latest observed interval**")
        st.caption(
            "Hypothetical repositioning view. It says where pickups are expected to rise, not "
            "where drivers are, and it is not dispatch advice."
        )
        f["change"] = f["predicted"] - f["latest"]
        t = f.sort_values("change", ascending=False)[["name", "change", "latest", "predicted"]]
        num = {
            "name": "Zone",
            "latest": st.column_config.NumberColumn("Observed", format="%.0f"),
            "predicted": st.column_config.NumberColumn("Predicted", format="%.1f"),
            "change": st.column_config.NumberColumn("Change", format="%+.1f"),
        }
        st.dataframe(t, hide_index=True, column_config=num, height=430)
    level = bundle.intervals.level
    st.markdown(f"**All zones with {level:.0%} prediction intervals**")
    table = f[["zone", "name", "predicted", "lower", "upper", "actual"]]
    st.dataframe(
        table.sort_values("predicted", ascending=False),
        hide_index=True,
        column_config={"zone": "Zone ID", "name": "Zone"}
        | {
            c: st.column_config.NumberColumn(c.capitalize(), format="%.1f")
            for c in ("predicted", "lower", "upper", "actual")
        },
    )


def historical() -> None:
    st.info("**Observed pickups only.** No predictions on this page.", icon=":material/history:")
    d, z = demand(), zones()
    names = dict(zip(z["zone"].astype(str), z["name"], strict=True))
    a, b = st.columns(2)
    lo, hi = d.index[0].date(), d.index[-1].date()
    span = a.date_input("Period", (pd.Timestamp("2025-09-01").date(), hi), lo, hi)
    pick = b.selectbox("Zone", ["All Manhattan", *names.values()])
    if not isinstance(span, tuple) or len(span) != 2:
        st.warning("Choose both a start and an end date.")
        return
    d = d.loc[str(span[0]) : str(span[1])]
    if pick == "All Manhattan":
        s = d.sum(axis=1, min_count=1)
    else:
        s = d[next(k for k, v in names.items() if v == pick)]
    s = s.rename("pickups").rename_axis("ts").reset_index()
    s["hour"], s["dow"] = s["ts"].dt.hour, s["ts"].dt.day_of_week.map(dict(enumerate(DAYS)))
    s["kind"] = np.where(s["ts"].dt.day_of_week >= 5, "Weekend", "Weekday")

    st.subheader("Average pickups per 15 minutes by hour")
    hourly = s.groupby(["kind", "hour"], as_index=False)["pickups"].mean()
    colour = alt.Color(
        "kind:N",
        title=None,
        scale=alt.Scale(domain=["Weekday", "Weekend"], range=[PREDICTED, ACTUAL]),
    )
    st.altair_chart(
        alt.Chart(hourly)
        .mark_line(strokeWidth=2, point={"size": 50})
        .encode(
            alt.X("hour:Q", title="Hour of day", scale=alt.Scale(domain=[0, 23])),
            alt.Y("pickups:Q", title="Pickups"),
            colour,
            tooltip=["kind", "hour", alt.Tooltip("pickups", format=".1f")],
        )
        .properties(height=280)
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Weekly pattern")
        heat = s.groupby(["dow", "hour"], as_index=False)["pickups"].mean()
        st.altair_chart(
            alt.Chart(heat)
            .mark_rect(stroke="#191919", strokeWidth=1)
            .encode(
                alt.X("hour:O", title="Hour of day"),
                alt.Y("dow:O", title=None, sort=DAYS),
                alt.Color("pickups:Q", title="Pickups", scale=alt.Scale(range=SEQUENTIAL)),
                tooltip=["dow", "hour", alt.Tooltip("pickups", format=".1f")],
            )
            .properties(height=300)
        )
    with right:
        st.subheader("Daily total")
        daily = s.set_index("ts")["pickups"].resample("D").sum().reset_index()
        st.altair_chart(
            alt.Chart(daily)
            .mark_line(strokeWidth=1.5, color=PREDICTED)
            .encode(
                alt.X("ts:T", title=None),
                alt.Y("pickups:Q", title="Pickups per day"),
                tooltip=[alt.Tooltip("ts:T", title="Date"), alt.Tooltip("pickups", format=",.0f")],
            )
            .properties(height=300)
        )
    st.subheader("Recurring hotspots")
    st.caption("How often each zone ranks among the ten busiest in a 15-minute interval.")
    top = (d.rank(axis=1, ascending=False, method="min") <= 10).mean()
    hot = pd.DataFrame({"Zone": [names[k] for k in top.index], "share": top.to_numpy(),
                        "mean": d.mean().to_numpy()}).nlargest(15, "share")  # fmt: skip
    st.altair_chart(
        alt.Chart(hot)
        .mark_bar(size=14, cornerRadiusEnd=4, color=PREDICTED)
        .encode(
            alt.X("share:Q", title="Share of intervals in the top ten", axis=alt.Axis(format="%")),
            alt.Y("Zone:N", sort="-x", title=None,
                  axis=alt.Axis(labelLimit=240, labelOverlap=False)),
            tooltip=["Zone", alt.Tooltip("share", format=".0%"),
                     alt.Tooltip("mean", title="Mean pickups per 15 min", format=".1f")],
        )
        .properties(height=420)
    )  # fmt: skip


def evaluation() -> None:
    r, p = results(), predictions()
    a, b = r["holdout_period"]
    st.info(
        f"**Offline evaluation on the frozen holdout**, {a} up to {b} (end excluded). "
        "Every method uses the same information cut-off and the same intervals.",
        icon=":material/verified:",
    )
    rows = [{"Method": LABELS[k], **v["pooled"]} for k, v in r["models"].items() if k != "zero"]
    t = pd.DataFrame(rows).sort_values("mae")
    t["kind"] = np.where(t["Method"] == LABELS[MODEL], "Model", "Baseline")
    left, right = st.columns([1, 1.1])
    with left:
        st.subheader("Mean absolute error by method")
        base = alt.Chart(t).encode(
            alt.Y("Method:N", sort=list(t["Method"]), title=None, axis=alt.Axis(labelLimit=220)),
            alt.X("mae:Q", title="MAE, pickups per zone per 15 min"),
        )
        bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
            alt.Color(
                "kind:N",
                title=None,
                scale=alt.Scale(domain=["Model", "Baseline"], range=[PREDICTED, MUTED]),
            ),
            tooltip=["Method", alt.Tooltip("mae", format=".3f")],
        )
        text = base.mark_text(align="left", dx=6, color="#efefef").encode(
            alt.Text("mae:Q", format=".2f")
        )
        st.altair_chart((bars + text).properties(height=270))
    with right:
        st.subheader("All metrics")
        show = t.drop(columns=["kind", "n"]).rename(
            columns={"mae": "MAE", "rmse": "RMSE", "poisson_deviance": "Poisson dev.",
                     "wape": "WAPE", "bias": "Bias"}
        )  # fmt: skip
        st.dataframe(show.round(3), hide_index=True)
        cov = r["intervals"]
        st.caption(
            f"Prediction intervals: nominal {cov['nominal']:.0%}, measured coverage "
            f"{cov['overall']['coverage']:.1%} on the holdout."
        )

    st.subheader("Actual versus predicted")
    z = zones()
    c = st.columns([2, 1, 1.4])
    name = c[0].selectbox("Zone", z["name"], index=int((z["name"] == "Midtown Center").argmax()))
    day = c[1].date_input("Day", pd.Timestamp("2026-10-15"), p["ts"].min(), p["ts"].max())
    against = c[2].selectbox(
        "Baseline shown", ["zone_time_of_week_mean", "previous_interval", "same_time_last_week"],
        format_func=LABELS.get,
    )  # fmt: skip
    zid = int(z.loc[z["name"] == name, "zone"].iloc[0])
    q = p[(p["zone"] == zid) & (p["ts"].dt.normalize() == pd.Timestamp(day))]
    series = {"actual": "Actual", "predicted": "Predicted", against: LABELS[against]}
    long = q.rename(columns=series).melt("ts", list(series.values()), "Series", "Pickups")
    band = (
        alt.Chart(q)
        .mark_area(opacity=0.22, color=PREDICTED)
        .encode(alt.X("ts:T", title=None), alt.Y("lower:Q", title="Pickups"), alt.Y2("upper:Q"))
    )
    lines = (
        alt.Chart(long)
        .mark_line(strokeWidth=2)
        .encode(
            alt.X("ts:T"),
            alt.Y("Pickups:Q"),
            alt.Color("Series:N", title=None,
                      scale=alt.Scale(domain=list(series.values()),
                                      range=[ACTUAL, PREDICTED, BASELINE])),
            tooltip=[alt.Tooltip("ts:T", format="%H:%M"), "Series",
                     alt.Tooltip("Pickups", format=".1f")],
        )
    )  # fmt: skip
    st.altair_chart((band + lines).properties(height=320))
    st.caption(f"Shaded: {r['intervals']['nominal']:.0%} prediction interval.")

    left, right = st.columns(2)
    with left:
        st.subheader("Error distribution")
        err = (p["actual"] - p["predicted"]).clip(-20, 20)
        n, edges = np.histogram(err, bins=np.arange(-20.5, 21.5))
        h = pd.DataFrame({"error": (edges[:-1] + edges[1:]) / 2, "share": n / n.sum()})
        st.altair_chart(
            alt.Chart(h)
            .mark_bar(size=8, color=PREDICTED)
            .encode(
                alt.X("error:Q", title="Actual minus predicted (tails gathered at 20)"),
                alt.Y("share:Q", title="Share of zone-intervals", axis=alt.Axis(format="%")),
                tooltip=["error", alt.Tooltip("share", format=".1%")],
            )
            .properties(height=300)
        )
    with right:
        st.subheader("Where the model wins and loses")
        ref = "zone_time_of_week_mean"
        seg = pd.DataFrame(
            {"Model": {k: v["mae"] for k, v in r["models"][MODEL]["segments"].items()},
             "Previous 15 min": {k: v["mae"] for k, v in
                                 r["models"]["previous_interval"]["segments"].items()},
             LABELS[ref]: {k: v["mae"] for k, v in r["models"][ref]["segments"].items()}}
        )  # fmt: skip
        seg = seg.loc[list(SEGMENTS)].rename(SEGMENTS)
        seg.index.name = "MAE in segment"
        st.dataframe(seg.round(2).reset_index(), hide_index=True)
    st.subheader("Zone-level error")
    zt = pd.DataFrame({k: r["models"][k]["zone_mae"] for k in (MODEL, "previous_interval", ref)})
    zt.index = zt.index.astype(int)
    zt = z.set_index("zone")[["name"]].join(zt)
    zt["Mean demand"] = p.groupby("zone")["actual"].mean()
    zt["vs previous"] = zt[MODEL] / zt["previous_interval"] - 1
    zt["vs time-of-week"] = zt[MODEL] / zt[ref] - 1
    zt = zt.rename(columns=LABELS | {"name": "Zone"}).sort_values("vs time-of-week")
    pct = {c: st.column_config.NumberColumn(format="percent") for c in ("vs previous", "vs time-of-week")}  # noqa: E501  # fmt: skip
    st.dataframe(zt.round(3), hide_index=True, column_config=pct)


def experiments() -> None:
    st.info(
        "**Development experiments** on five rolling validation months before the holdout. "
        "Rejected ideas are listed too.",
        icon=":material/labs:",
    )
    lead = load_config()["forecast"]["lead_steps"]
    runs = {e["experiment"]: e for e in registry() if e["lead_steps"] == lead}  # latest wins
    rows = []
    for k, e in sorted(runs.items()):
        cmp, decision = e.get("vs_parent", {}), e.get("decision", "reference")
        rows.append(
            {"Experiment": k, "Parent": e["parent"] or "", "Decision": decision,
             "MAE": e["pooled"]["mae"], "Change": cmp.get("rel_change"), "lo": cmp.get("ci_low"),
             "hi": cmp.get("ci_high"), "Folds improved": cmp.get("folds_improved"),
             "Poisson dev.": e["pooled"]["poisson_deviance"], "Fit (s)": e["fit_seconds"],
             "Hypothesis": e["hypothesis"]}
        )  # fmt: skip
    t = pd.DataFrame(rows)
    c = t.dropna(subset=["Change"])
    st.subheader("Change in MAE against the parent experiment")
    x = alt.X("Change:Q", title="Relative MAE change, 95% day-bootstrap interval (left is better)",
              axis=alt.Axis(format="+.1%"))  # fmt: skip
    y = alt.Y("Experiment:N", title=None)
    colour = alt.Color(
        "Decision:N", scale=alt.Scale(domain=["accept", "reject"], range=[PREDICTED, MUTED])
    )
    dots = alt.Chart(c).mark_point(filled=True, size=90, opacity=1).encode(
        x, y, colour, alt.Shape("Decision:N"),
        tooltip=["Experiment", "Parent", alt.Tooltip("Change", format="+.2%"), "Hypothesis"],
    )  # fmt: skip
    bars = alt.Chart(c).mark_rule(strokeWidth=2).encode(alt.X("lo:Q"), alt.X2("hi:Q"), y, colour)
    zero = (
        alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x")
    )
    st.altair_chart((zero + bars + dots).properties(height=28 * len(c) + 60))
    st.dataframe(
        t.drop(columns=["lo", "hi"]).round(4),
        hide_index=True,
        column_config={"Change": st.column_config.NumberColumn(format="percent")},
    )
    st.subheader("Selected version")
    r = results()
    keys = ("experiment", "spec", "train_period", "holdout_period", "git", "versions")
    st.json({k: r[k] for k in keys}, expanded=False)


PAGES = {
    "Overview": overview,
    "Live-style forecast": live_style,
    "Historical analysis": historical,
    "Model evaluation": evaluation,
    "Experiment comparison": experiments,
}

st.html("<style>.block-container{padding-top:2.5rem}</style>")
st.title("UrbanPulse AI")
st.caption("Yellow Taxi pickup demand per Manhattan taxi zone, 15 minutes ahead. Research demo.")
missing = [f.name for f in (RESULTS, PREDICTIONS, GEOJSON) if not f.exists()]
if missing:
    st.error(f"Missing {', '.join(missing)}. Run the pipeline described in README.md first.")
    st.stop()
page = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption(
    "Data: NYC Taxi & Limousine Commission trip records. The TLC did not create the trip data and "
    "makes no representation as to its accuracy."
)
PAGES[page]()
