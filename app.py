import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Sri Lanka Dengue Risk Predictor",
    page_icon="🦟",
    layout="centered"
)

@st.cache_resource
def load_assets():
    model = joblib.load("models/dengue_model.pkl")
    district_info = pd.read_csv("models/district_info.csv")
    return model, district_info

model, district_info = load_assets()

st.title("Sri Lanka Dengue Risk Predictor")
st.write(
    "Select a district, month, and monthly average weather conditions "
    "to estimate expected dengue cases and risk level."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    district_list = sorted(district_info["District"].tolist())
    district = st.selectbox("District", district_list)

    months = {
        1: "January", 2: "February", 3: "March", 4: "April",
        5: "May", 6: "June", 7: "July", 8: "August",
        9: "September", 10: "October", 11: "November", 12: "December"
    }
    month_name = st.selectbox("Month", list(months.values()))
    month = list(months.keys())[list(months.values()).index(month_name)]

with col2:
    temp_avg = st.slider("Average Temperature (°C)", 14.0, 33.0, 26.6, 0.1)
    precip_avg = st.slider("Average Precipitation (mm/day)", 0.0, 26.0, 5.3, 0.1)
    humidity_avg = st.slider("Average Humidity (%)", 60.0, 95.0, 80.4, 0.5)

row = district_info[district_info["District"] == district].iloc[0]

if st.button("Predict Dengue Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "District": district,
        "Month": month,
        "Latitude": row["Latitude"],
        "Longitude": row["Longitude"],
        "Elevation": row["Elevation"],
        "Temp_avg": temp_avg,
        "Precipitation_avg": precip_avg,
        "Humidity_avg": humidity_avg
    }])

    predicted_cases = max(0, round(model.predict(input_df)[0]))

    st.divider()
    st.subheader(f"Results for {district} — {month_name}")
    st.metric(label="Estimated Monthly Dengue Cases", value=predicted_cases)

    if predicted_cases < 50:
        st.success("Risk Level: LOW — Below typical monthly district levels.")
    elif predicted_cases < 165:
        st.warning("Risk Level: MEDIUM — Elevated cases expected. Monitor closely.")
    else:
        st.error("Risk Level: HIGH — Outbreak-level risk. Take preventive action.")

    with st.expander("View input details used by the model"):
        st.dataframe(input_df, hide_index=True)

st.caption(
    "Note: Predictions are based on historical Sri Lanka dengue & weather data (2019–2021) "
    
)