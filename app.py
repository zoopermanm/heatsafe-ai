
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="HeatSafe", page_icon="🌡️", layout="wide")

st.title("🌡️ HeatSafe")
st.subheader("AI-Assisted Occupational Heat-Stress Monitoring & Early-Warning System")
st.caption("M.Tech HSE • Data & Model Academic Prototype")
st.info(
    "This prototype uses SYNTHETIC worksite data for demonstration. "
    "It is not a substitute for calibrated instruments, site procedures, or professional HSE judgment."
)

@st.cache_data
def load_data():
    df = pd.read_csv("heatsafe_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Timestamp"] = pd.to_datetime(df["Date"].dt.strftime("%Y-%m-%d") + " " + df["Time"])
    return df

df = load_data()

# Controls
st.sidebar.header("Scenario")
available_dates = sorted(df["Date"].dt.date.unique())
selected_date = st.sidebar.selectbox("Simulated workday", available_dates, index=len(available_dates)-1)
day_df = df[df["Date"].dt.date == selected_date].copy().sort_values("Timestamp")
selected_time = st.sidebar.selectbox("Observation time", day_df["Time"].tolist(), index=len(day_df)-1)
row = day_df[day_df["Time"] == selected_time].iloc[0]

st.sidebar.markdown("---")
st.sidebar.caption("Reference comparison in this prototype uses the workload/acclimatization values stored in the dataset.")

# Core values
tdb = float(row["Tdb °C"])
tnwb = float(row["Tnwb °C"])
tg = float(row["Tg °C"])
caf = float(row["CAF °C"])
wbgt = float(row["Measured WBGT °C"])
effective = float(row["Effective WBGT °C"])
limit = float(row["Reference Limit °C"])
margin = effective - limit
workload = row["Workload"]
accl = row["Acclimatized?"]
clothing = row["Clothing"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Dry-Bulb Temp.", f"{tdb:.1f} °C")
c2.metric("Natural Wet-Bulb", f"{tnwb:.1f} °C")
c3.metric("Globe Temp.", f"{tg:.1f} °C")
c4.metric("Effective WBGT", f"{effective:.1f} °C", delta=f"{margin:+.1f} °C vs reference")

st.subheader("Current HSE Assessment")
a1, a2, a3 = st.columns(3)
a1.metric("Workload", workload)
a2.metric("Acclimatized", accl)
a3.metric("Selected Reference", f"{limit:.1f} °C")

if effective > limit:
    st.error(
        f"⚠️ Effective WBGT ({effective:.1f} °C) exceeds the selected reference "
        f"({limit:.1f} °C) by {margin:.1f} °C. HSE review and appropriate heat controls are required."
    )
else:
    st.success(
        f"Effective WBGT ({effective:.1f} °C) is within the selected reference "
        f"({limit:.1f} °C) for this simulated observation."
    )

st.caption(
    "An exceedance is a heat-stress management flag. It does not predict that a particular worker will become ill."
)

st.subheader("How HeatSafe Calculates WBGT")
st.latex(r"WBGT_{outdoor}=0.7T_{nwb}+0.2T_g+0.1T_{db}")
st.write(
    f"= 0.7 × {tnwb:.1f} + 0.2 × {tg:.1f} + 0.1 × {tdb:.1f} "
    f"= **{wbgt:.2f} °C**"
)
st.latex(r"Effective\ WBGT = Measured\ WBGT + Clothing\ Adjustment")
st.write(
    f"= {wbgt:.2f} + {caf:.1f} = **{effective:.2f} °C**  "
    f"(Clothing: {clothing})"
)

st.subheader("Selected Workday Trend")
trend = day_df.set_index("Timestamp")[["Effective WBGT °C", "Reference Limit °C"]]
st.line_chart(trend)

st.subheader("30-Day Pattern")
daily = df.groupby("Date", as_index=False).agg(
    Max_Effective_WBGT=("Effective WBGT °C","max"),
    Mean_Effective_WBGT=("Effective WBGT °C","mean"),
)
st.line_chart(daily.set_index("Date"))

st.subheader("Early-Warning Forecast Demonstration")
st.write(
    "The prototype uses a transparent 3-observation moving-average baseline to demonstrate "
    "next-hour forecasting. This predictive layer does not replace the WBGT/reference assessment."
)
vals = day_df["Effective WBGT °C"].tolist()
times = day_df["Time"].tolist()
if len(vals) >= 3:
    forecast = float(np.mean(vals[-3:]))
    current_limit = float(day_df.iloc[-1]["Reference Limit °C"])
    st.metric("Illustrative next-observation forecast", f"{forecast:.1f} °C")
    if forecast > current_limit:
        st.warning("Forecast suggests the selected reference may remain exceeded. Plan/review controls before continued exposure.")
    else:
        st.info("Forecast is below the selected reference, but conditions and worker factors still require ongoing monitoring.")

st.subheader("Engineering / HSE Verification")
verification = pd.DataFrame({
    "Item": [
        "Outdoor WBGT",
        "Clothing adjustment",
        "Effective WBGT",
        "Workload",
        "Acclimatization",
        "Reference comparison"
    ],
    "Model / Input": [
        f"{wbgt:.2f} °C",
        f"+{caf:.1f} °C",
        f"{effective:.2f} °C",
        workload,
        accl,
        f"{effective:.2f} vs {limit:.2f} °C"
    ],
    "Verification basis": [
        "0.7×Tnwb + 0.2×Tg + 0.1×Tdb",
        "Dataset clothing adjustment factor",
        "Measured WBGT + CAF",
        "Recorded work category",
        "Recorded acclimatization category",
        "Effective WBGT compared with selected workload/acclimatization reference"
    ]
})
st.dataframe(verification, use_container_width=True, hide_index=True)

st.subheader("Responsible AI / HSE Guardrails")
st.markdown("""
- **WBGT calculation is not AI.** It is the transparent HSE assessment layer.
- The predictive component supports **early warning**, not diagnosis.
- Ambient temperature alone is not treated as sufficient for occupational heat assessment.
- High heat exposure does **not** mean HeatSafe can predict that a specific worker will suffer heat illness.
- Real deployment would require calibrated measurements, applicable standards/procedures, site-specific assessment, and competent HSE judgment.
- The demonstration dataset is synthetic and contains no real worker health information.
""")

with st.expander("View synthetic dataset"):
    st.dataframe(day_df.drop(columns=["Timestamp"]), use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("HeatSafe academic prototype • Synthetic data • Human-verified HSE calculations")
