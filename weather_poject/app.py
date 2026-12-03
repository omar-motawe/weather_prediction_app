import os
import streamlit as st
import numpy as np
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    model = joblib.load(os.path.join(BASE_DIR, 'weather_model.pkl'))
    scaler = joblib.load(os.path.join(BASE_DIR, 'weather_scaler.pkl'))
    return model, scaler

model, scaler = load_models()

st.title("🌤️ نظام توقع درجة الحرارة")
st.write("أدخل بيانات الطقس التالية لتوقع درجة الحرارة بالدرجة المئوية:")

col1, col2 = st.columns(2)

with col1:
    precip = st.selectbox("نوع الهطول (Precip Type)", ["Rain (مطر)", "Snow (ثلج)"])
    precip_val = 0 if "Rain" in precip else 1
    humidity = st.slider("الرطوبة (Humidity)", 0.01, 1.0, 0.50)
    wind_speed = st.number_input("سرعة الرياح (km/h)", min_value=0.0, max_value=100.0, value=12.0)
    wind_bearing = st.number_input("اتجاه الرياح (Degrees)", min_value=0, max_value=359, value=180)

with col2:
    visibility = st.number_input("مدى الرؤية (km)", min_value=0.0, max_value=20.0, value=15.0)
    pressure = st.number_input("الضغط الجوي (millibars)", min_value=900.0, max_value=1100.0, value=1015.0)
    month = st.slider("الشهر (Month)", 1, 12, 7)
    hour = st.slider("الساعة (Hour)", 0, 23, 14)

if st.button("احسب درجة الحرارة المتوقعة", use_container_width=True):
    features = np.array([[precip_val, humidity, wind_speed, wind_bearing, visibility, pressure, month, hour]])
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)
    st.success(f"🌡️ درجة الحرارة المتوقعة هي: **{prediction[0]:.2f} °C**")
