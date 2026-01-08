import streamlit as st
import pandas as pd
import plotly.express as px
from joblib import load

# ===============================
# STREAMLIT CONFIG
# ===============================
st.set_page_config(
    page_title="Aadhaar Pulse",
    page_icon="🇮🇳",
    layout="wide"
)

# Hide frontend noise during demo
st.set_option("client.showErrorDetails", False)

# ===============================
# LOAD DATA & MODEL
# ===============================
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/master.csv")

@st.cache_resource
def load_model():
    return load("model/risk_model.pkl")

df = load_data()
model = load_model()

# ===============================
# MAIN UI CONTAINER (CRITICAL FIX)
# ===============================
main = st.container()

with main:
    st.title("🇮🇳 Aadhaar Pulse")
    st.subheader("Predicting Aadhaar Exclusion Before It Happens")

    # ===============================
    # SIDEBAR FILTERS
    # ===============================
    district = st.sidebar.selectbox(
        "Select District",
        sorted(df["district"].dropna().unique())
    )

    age = st.sidebar.selectbox(
        "Select Age Group",
        sorted(df["age_group"].dropna().unique())
    )

    # ===============================
    # FILTER DATA (SAFE)
    # ===============================
    filtered = df[
        (df["district"] == district) &
        (df["age_group"] == age)
    ].copy()   # 🚨 important

    # ===============================
    # EMPTY DATA HANDLING (NO st.stop)
    # ===============================
    if filtered.empty:
        st.warning("⚠️ No data available for the selected district and age group.")
        st.info("Please choose a different combination from the sidebar.")
    else:
        # ===============================
        # MODEL PREDICTION (SAFE)
        # ===============================
        filtered.loc[:, "predicted_risk"] = model.predict(
            filtered[
                ["update_to_enrol_ratio", "failure_proxy", "enrolment_velocity"]
            ]
        )

        # ===============================
        # KPI CARDS
        # ===============================
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Avg Risk Score",
            round(filtered["predicted_risk"].mean(), 2)
        )

        col2.metric(
            "Peak Update Stress",
            round(filtered["failure_proxy"].max(), 2)
        )

        col3.metric(
            "Enrolment Velocity",
            round(filtered["enrolment_velocity"].mean(), 2)
        )

        # ===============================
        # TREND VISUAL (STABLE)
        # ===============================
        st.markdown("### 📊 Risk Trend Over Time")

        fig = px.line(
            filtered,
            x="date",
            y="predicted_risk",
            title="Exclusion Risk Forecast"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="risk_chart"   # 🚨 critical fix
        )

        # ===============================
        # PRESCRIPTION LAYER
        # ===============================
        st.markdown("## 🛠 Recommended Govt Intervention")

        risk = filtered["predicted_risk"].mean()

        if risk > 0.7:
            st.error("🚨 HIGH RISK ZONE")
            st.write("""
            • Deploy mobile Aadhaar vans  
            • Temporary biometric override  
            • SMS-based demographic update window  
            """)
        elif risk > 0.4:
            st.warning("⚠️ MODERATE RISK ZONE")
            st.write("""
            • Weekend update camps  
            • School & college-based update drives  
            """)
        else:
            st.success("✅ LOW RISK ZONE")
            st.write("""
            • Routine monitoring is sufficient  
            """)
