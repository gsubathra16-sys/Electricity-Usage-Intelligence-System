
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# Page settings
st.set_page_config(
    page_title="Electricity Usage Intelligence System",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Electricity Usage Intelligence System")
st.write("Analyse electricity consumption, estimate bills and explore predictions.")

# Load saved files
folder = os.path.dirname(os.path.abspath(__file__))

daily = pd.read_csv(os.path.join(folder, "daily_usage.csv"))
monthly = pd.read_csv(os.path.join(folder, "monthly_bill.csv"))
model = joblib.load(os.path.join(folder, "electricity_model.pkl"))

daily["Date"] = pd.to_datetime(daily["Date"])
monthly["Month"] = monthly["Month"].astype(str)

# Sidebar
st.sidebar.header("Dashboard Menu")
page = st.sidebar.selectbox(
    "Choose a section",
    ["Overview", "Monthly Analysis", "Bill Calculator", "Consumption Prediction"]
)

# Overview
if page == "Overview":
    st.header("Electricity Consumption Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Complete Days", len(daily))
    col2.metric(
        "Average Daily Usage",
        f"{daily['Daily_Consumption_kWh'].mean():.2f} kWh"
    )
    col3.metric(
        "Highest Daily Usage",
        f"{daily['Daily_Consumption_kWh'].max():.2f} kWh"
    )

    st.subheader("Daily Electricity Consumption")

    st.line_chart(
        daily.set_index("Date")["Daily_Consumption_kWh"]
    )

# Monthly Analysis
elif page == "Monthly Analysis":
    st.header("Monthly Electricity Analysis")

    st.line_chart(
        monthly.set_index("Month")["Monthly_Consumption_kWh"]
    )

    st.dataframe(monthly, use_container_width=True)

# Bill Calculator
elif page == "Bill Calculator":
    st.header("Electricity Bill Calculator")

    units = st.number_input(
        "Enter electricity consumption (kWh)",
        min_value=0.0,
        value=100.0
    )

    tariff = st.number_input(
        "Enter tariff per unit (₹)",
        min_value=0.0,
        value=8.0
    )

    if st.button("Calculate Bill"):
        bill = units * tariff
        st.success(f"Estimated Electricity Bill: ₹{bill:.2f}")

        st.caption(
            "Illustrative estimate only. Actual bills may include "
            "slab rates, fixed charges and other fees."
        )

# Consumption Prediction
elif page == "Consumption Prediction":
    st.header("Daily Electricity Consumption Prediction")

    st.info(
        "This demonstration uses the historical France household dataset. "
        "It is not a forecast for your current household."
    )

    last_date = daily["Date"].max()
    next_date = last_date + pd.Timedelta(days=1)

    previous_usage = daily["Daily_Consumption_kWh"].iloc[-1]
    previous_7_average = daily["Daily_Consumption_kWh"].tail(7).mean()

    prediction_input = pd.DataFrame([{
        "Year": next_date.year,
        "Month": next_date.month,
        "Day": next_date.day,
        "DayOfWeek": next_date.dayofweek,
        "Previous_Day_Usage": previous_usage,
        "Previous_7_Days_Average": previous_7_average
    }])

    if st.button("Predict Next Day Consumption"):
        prediction = model.predict(prediction_input)[0]

        st.success(
            f"Predicted Consumption: {prediction:.2f} kWh"
        )

        st.write("Prediction date:", next_date.date())

        st.caption(
            "This is an illustrative next-observation prediction "
            "using the dataset's final available date."
        )

st.sidebar.markdown("---")
st.sidebar.caption("Electricity Usage Intelligence System | Python Project")
