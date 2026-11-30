
import streamlit as st
import pandas as pd
import numpy as np
import json, joblib

st.set_page_config(page_title="HeatSafe v3", page_icon="🌡️", layout="wide")
REFERENCE = 28.0

st.title("🌡️ HeatSafe")
st.subheader("AI-Assisted Occupational Heat-Stress Monitoring & Early-Warning System")
st.caption("M.Tech HSE • Data & Model Academic Prototype")
st.info(
    "SYNTHETIC worksite data are used for demonstration. "
    "For consistency, this prototype fixes the assessment scenario as an "
    "ACCLIMATIZED worker performing MODERATE work, using a 28.0 °C effective-WBGT "
    "reference throughout. This does not mean 28 °C is universal for all workers or tasks."
)

@st.cache_data
def load_data():
    d = pd.read_csv("heatsafe_data.csv")
    d["Date"] = pd.to_datetime(d["Date"])
    d["hour"] = pd.to_datetime(d["Time"], format="%H:%M").dt.hour
    d["Timestamp"] = pd.to_datetime(d["Date"].dt.strftime("%Y-%m-%d") + " " + d["Time"])
    return d

df = load_data()
model = joblib.load("heatsafe_model.joblib")
with open("model_metrics.json","r") as f:
    metrics = json.load(f)
test = pd.read_csv("model_test_results.csv")
test["Date"] = pd.to_datetime(test["Date"])

st.sidebar.header("Demonstration scenario")
st.sidebar.write("**Workload:** Moderate")
st.sidebar.write("**Acclimatized:** Yes")
st.sidebar.write("**Fixed reference:** 28.0 °C")
dates = sorted(df["Date"].dt.date.unique())
selected_date = st.sidebar.selectbox("Simulated workday", dates, index=len(dates)-1)
day = df[df["Date"].dt.date == selected_date].sort_values("Timestamp")
selected_time = st.sidebar.selectbox("Observation time", day["Time"].tolist(), index=max(0,len(day)-2))
row = day[day["Time"] == selected_time].iloc[0]

tdb, tnwb, tg = float(row["Tdb °C"]), float(row["Tnwb °C"]), float(row["Tg °C"])
caf = float(row["CAF °C"])
wbgt = float(row["Measured WBGT °C"])
eff = float(row["Effective WBGT °C"])
margin = eff - REFERENCE

c1,c2,c3,c4 = st.columns(4)
c1.metric("Dry-Bulb", f"{tdb:.1f} °C")
c2.metric("Natural Wet-Bulb", f"{tnwb:.1f} °C")
c3.metric("Globe Temp.", f"{tg:.1f} °C")
c4.metric("Effective WBGT", f"{eff:.1f} °C", delta=f"{margin:+.1f} °C vs 28 °C")

st.header("1. Current HSE Assessment — verified layer")
a,b,c = st.columns(3)
a.metric("Workload", "Moderate")
b.metric("Acclimatized", "Yes")
c.metric("Fixed Demonstration Reference", "28.0 °C")

if eff > REFERENCE:
    st.error(
        f"⚠️ Current effective WBGT ({eff:.1f} °C) exceeds the fixed 28.0 °C "
        f"demonstration reference by {margin:.1f} °C. HSE review and appropriate controls are required."
    )
else:
    st.success(
        f"Current effective WBGT ({eff:.1f} °C) is within the fixed 28.0 °C demonstration reference."
    )

st.markdown("**Transparent calculation**")
st.latex(r"WBGT_{outdoor}=0.7T_{nwb}+0.2T_g+0.1T_{db}")
st.write(
    f"0.7×{tnwb:.1f} + 0.2×{tg:.1f} + 0.1×{tdb:.1f} = **{wbgt:.2f} °C**; "
    f"clothing adjustment {caf:+.1f} °C → **effective WBGT {eff:.2f} °C**."
)

st.header("2. ML Early Warning — next-hour prediction")
x = pd.DataFrame([{
    "Tdb °C":tdb, "Tnwb °C":tnwb, "Tg °C":tg,
    "Effective WBGT °C":eff, "hour":int(row["hour"])
}])
forecast = float(model.predict(x)[0])
forecast_margin = forecast - REFERENCE

p1,p2,p3 = st.columns(3)
p1.metric("Predicted next-hour effective WBGT", f"{forecast:.1f} °C")
p2.metric("Same fixed reference used", "28.0 °C")
p3.metric("Forecast margin", f"{forecast_margin:+.1f} °C")

if forecast > REFERENCE:
    st.warning(
        f"🤖 Early warning: the ML model predicts next-hour effective WBGT above the "
        f"same fixed 28.0 °C reference by {forecast_margin:.1f} °C."
    )
else:
    st.info(
        "The ML forecast is below the fixed 28.0 °C reference. "
        "Measured WBGT and competent HSE judgment still take priority."
    )

st.header("3. Heat-Stress Trend")
plot = day.set_index("Timestamp")[["Effective WBGT °C"]].copy()
plot["Fixed reference 28 °C"] = REFERENCE
st.line_chart(plot)

st.header("4. ML Model Performance — held-out synthetic test data")
m1,m2,m3,m4 = st.columns(4)
m1.metric("MAE", f'{metrics["mae_c"]:.2f} °C')
m2.metric("RMSE", f'{metrics["rmse_c"]:.2f} °C')
m3.metric("Missed exceedances", metrics["false_negative"])
m4.metric("False alarms", metrics["false_positive"])

chart_df = test[["next_effective","predicted_next_effective"]].rename(columns={
    "next_effective":"Actual next-hour WBGT",
    "predicted_next_effective":"Predicted next-hour WBGT"
})
st.line_chart(chart_df)

st.caption(
    "The model was evaluated against the SAME 28.0 °C reference used throughout the dashboard. "
    "A missed exceedance is safety-significant and demonstrates why ML must not override measured HSE assessment."
)

st.header("5. HSE Interpretation & Responsible AI")
st.markdown("""
- **28.0 °C is fixed only for this academic demonstration scenario:** acclimatized + moderate work.
- The fixed reference makes current readings, forecasts, graphs and model evaluation directly comparable.
- **28.0 °C is not presented as a universal occupational heat limit.** Other workloads, acclimatization states, clothing/PPE and applicable procedures can require different assessment.
- WBGT/reference assessment is the verified HSE layer; ML provides an additional early-warning forecast.
- A forecast cannot diagnose heat illness or declare an individual worker medically safe.
- Real deployment requires calibrated measurements, site-specific assessment, applicable standards/procedures and competent HSE judgment.
""")

with st.expander("View synthetic data for selected day"):
    st.dataframe(day.drop(columns=["Timestamp"]), use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("HeatSafe • Synthetic academic prototype • Fixed 28 °C demonstration reference • Human-verified HSE layer")
