import streamlit as st
import pandas as pd
import numpy as np
import json, joblib

st.set_page_config(page_title='HeatSafe v2', page_icon='🌡️', layout='wide')
st.title('🌡️ HeatSafe v2')
st.subheader('AI-Assisted Occupational Heat-Stress Monitoring & Early-Warning System')
st.caption('M.Tech HSE • Data & Model Academic Prototype')
st.info('SYNTHETIC worksite data are used for demonstration. This prototype does not replace calibrated instruments, applicable procedures, or competent HSE judgment.')

@st.cache_data
def load_data():
    d=pd.read_csv('heatsafe_data.csv'); d['Date']=pd.to_datetime(d['Date']); d['Hour']=d['Time'].str[:2].astype(int); return d
@st.cache_resource
def load_model(): return joblib.load('heatsafe_model.joblib')

df=load_data(); model=load_model(); metrics=json.load(open('model_metrics.json'))
test=pd.read_csv('model_test_results.csv')

st.sidebar.header('Scenario')
dates=sorted(df['Date'].dt.date.unique()); selected_date=st.sidebar.selectbox('Simulated workday',dates,index=len(dates)-1)
day=df[df['Date'].dt.date==selected_date].sort_values('Hour').copy(); selected_time=st.sidebar.selectbox('Observation time',day['Time'].tolist(),index=max(0,len(day)-2))
r=day[day['Time']==selected_time].iloc[0]

# Current validated HSE layer
wbgt=float(r['Measured WBGT °C']); eff=float(r['Effective WBGT °C']); limit=float(r['Reference Limit °C']); margin=eff-limit
c1,c2,c3,c4=st.columns(4)
c1.metric('Dry-Bulb',f"{r['Tdb °C']:.1f} °C"); c2.metric('Natural Wet-Bulb',f"{r['Tnwb °C']:.1f} °C"); c3.metric('Globe Temp.',f"{r['Tg °C']:.1f} °C"); c4.metric('Effective WBGT',f'{eff:.1f} °C',delta=f'{margin:+.1f} °C vs reference')
st.subheader('1. Current HSE Assessment — verified layer')
a,b,c=st.columns(3); a.metric('Workload',r['Workload']); b.metric('Acclimatized',r['Acclimatized?']); c.metric('Selected Reference',f'{limit:.1f} °C')
if eff>limit: st.error(f'⚠️ Current effective WBGT ({eff:.1f} °C) exceeds the selected reference ({limit:.1f} °C) by {margin:.1f} °C. HSE review and appropriate controls are required.')
else: st.success(f'Current effective WBGT ({eff:.1f} °C) is within the selected reference ({limit:.1f} °C). Continue monitoring.')

st.markdown('**Transparent calculation**')
st.latex(r'WBGT_{outdoor}=0.7T_{nwb}+0.2T_g+0.1T_{db}')
st.write(f"0.7×{r['Tnwb °C']:.1f} + 0.2×{r['Tg °C']:.1f} + 0.1×{r['Tdb °C']:.1f} = **{wbgt:.2f} °C**; clothing adjustment {r['CAF °C']:+.1f} °C → effective WBGT **{eff:.2f} °C**.")

# ML layer
st.subheader('2. ML Early Warning — next-hour prediction')
features=['Hour','Tdb °C','Tnwb °C','Tg °C','CAF °C','Effective WBGT °C']
x=pd.DataFrame([{f:r[f] for f in features}]); pred=float(model.predict(x)[0])
# For demo, next reference is known from synthetic scenario if next row exists
idx=day.index.get_loc(r.name); next_exists=idx < len(day)-1
next_limit=float(day.iloc[idx+1]['Reference Limit °C']) if next_exists else limit
m1,m2,m3=st.columns(3); m1.metric('Predicted next-hour effective WBGT',f'{pred:.1f} °C'); m2.metric('Next reference used',f'{next_limit:.1f} °C'); m3.metric('Forecast margin',f'{pred-next_limit:+.1f} °C')
if pred>next_limit: st.warning('🔮 EARLY WARNING: the ML forecast predicts the selected reference may be exceeded next hour. Review controls before continued exposure.')
else: st.info('🔮 Forecast is below the selected next-hour reference. This does not override current measurements or ongoing monitoring.')

st.subheader('3. Model Performance — held-out test data')
p1,p2,p3,p4=st.columns(4); p1.metric('MAE',f"{metrics['MAE_C']:.2f} °C"); p2.metric('RMSE',f"{metrics['RMSE_C']:.2f} °C"); p3.metric('Missed exceedances',metrics['false_negatives']); p4.metric('False alarms',metrics['false_positives'])
st.caption(f"Chronological evaluation: {metrics['train_rows']} training rows and {metrics['test_rows']} held-out test rows. The model is intentionally not presented as perfect.")
plot=test.copy(); plot['Case']=range(1,len(plot)+1); plot=plot.set_index('Case')[['NextEffective','Predicted Next Effective WBGT °C']]; plot.columns=['Actual next-hour effective WBGT','ML prediction']; st.line_chart(plot)
if metrics['false_negatives']>0:
    st.error(f"Responsible-AI finding: the model missed {metrics['false_negatives']} actual reference exceedance(s) in testing. Therefore ML forecasts must never override measured WBGT assessment or HSE judgment.")

st.subheader('4. Workday Heat Trend')
st.line_chart(day.set_index('Time')[['Effective WBGT °C','Reference Limit °C']])

st.subheader('5. HSE Control Considerations')
st.markdown('''When heat stress is elevated or forecast to increase, the competent HSE team should review site-specific controls such as engineering controls, work scheduling/pacing, access to cooler recovery areas, hydration arrangements, acclimatization, clothing/PPE burden, training, supervision, and emergency response. **HeatSafe does not automatically prescribe a work/rest schedule.**''')

st.subheader('6. Responsible AI & Verification')
st.markdown('''
- **WBGT is not AI:** the current assessment uses a transparent HSE calculation.
- **ML role:** forecast next-hour effective WBGT for early warning.
- **Human oversight:** a forecast cannot declare a worker medically safe or unsafe.
- **Known model error:** held-out testing includes a missed exceedance; this is retained rather than hidden.
- **Data safety:** the demonstration uses synthetic environmental/work-condition data and no real worker medical records.
- **Deployment limitation:** real use requires calibrated sensors, site validation, applicable standards/procedures, and competent HSE judgment.
''')
with st.expander('View held-out ML test results'): st.dataframe(test,use_container_width=True,hide_index=True)
with st.expander('View synthetic workday data'): st.dataframe(day.drop(columns=['Hour']),use_container_width=True,hide_index=True)
st.markdown('---'); st.caption('HeatSafe v2 academic prototype • Synthetic data • Transparent HSE layer + tested ML early-warning layer')
