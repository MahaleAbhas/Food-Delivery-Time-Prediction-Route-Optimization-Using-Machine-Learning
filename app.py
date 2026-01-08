import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("xgb_delivery_model.pkl")

st.title("🚚 Food Delivery Route Efficiency Predictor")

# User inputs
distance = st.number_input("Distance (km)", min_value=0.0, step=0.1)
route_length = st.number_input("Route Length (km)", min_value=0.0, step=0.1)
traffic = st.selectbox("Traffic Level", ["High", "Medium", "Low"])
weather = st.selectbox("Weather", ["Clear", "Cloudy", "Rainy", "Windy"])
delivery_mode = st.selectbox("Delivery Mode", ["Bicycle", "Car", "Bike", "Scooter"])
hour = st.slider("Order Hour", 0, 23, 12)
restaurant_zone = st.selectbox("Restaurant Zone", ["South","West","Central","East","North"])
customer_zone   = st.selectbox("Customer Zone", ["South","West","Central","East","North"])
date = st.number_input("Order Day", min_value=1, max_value=31, step=1)
month = st.number_input("Order Month", min_value=1, max_value=12, step=1)
year = st.number_input("Order Year", min_value=2020, max_value=2030, step=1)



# Map categorical inputs same way as training
traffic_map = {"High":0, "Medium":1, "Low":2}
weather_map = {"Clear":0, "Cloudy":1, "Rainy":2, "Windy":3}
delivery_map = {"Bicycle":0, "Car":1, "Bike":2, "Scooter":3}
restaurant_map = {"South":0, "West":1, "Central":2, "East":3, "North":4}
customer_map   = {"South":0, "West":1, "Central":2, "East":3, "North":4}


input_data = pd.DataFrame({
    "distance_km":[distance],
    "route_length_km":[route_length],
    "traffic_level":[traffic_map[traffic]],
    "weather":[weather_map[weather]],
    "delivery_mode":[delivery_map[delivery_mode]],
    "restaurant_zone":[restaurant_map[restaurant_zone]],   # add this
    "customer_zone":[customer_map[customer_zone]],         # add this
    "Date":[date],                                         # add this
    "Month":[month],                                       # add this
    "Year":[year],                                         # add this
    "Time":[hour]
})


# Align columns with training set
input_data = input_data.reindex(columns=model.get_booster().feature_names, fill_value=0)

# Predict
if st.button("Predict Delivery Time"):
    prediction = model.predict(input_data)[0]
    st.success(f"⏱️ Estimated Delivery Time: {prediction:.2f} minutes")
