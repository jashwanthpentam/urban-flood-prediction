from flask import Flask, render_template, request
import joblib
import numpy as np
import requests
from datetime import datetime, timedelta

app = Flask(__name__)

model = joblib.load("model/flood_model.pkl")


# -------------------------------
# Fetch Rainfall + Coordinates
# -------------------------------
def fetch_rainfall(city):

    try:

        API_KEY = "3682b7564a774744ef6053e68a7f629d"

        # Step 1: Get coordinates of city
        geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={city}&limit=1&appid={API_KEY}"

        geo_res = requests.get(geo_url, timeout=5).json()

        if not geo_res:
            return 0, None, None, "City not found"

        lat = geo_res[0]["lat"]
        lon = geo_res[0]["lon"]

        # Step 2: Fetch past 5 days rainfall
        end_date = datetime.utcnow().date()
        start_date = end_date - timedelta(days=5)

        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat}&longitude={lon}"
            f"&start_date={start_date}&end_date={end_date}"
            f"&daily=precipitation_sum&timezone=auto"
        )

        r = requests.get(url, timeout=5)

        if r.status_code != 200:
            return 0, lat, lon, "Rainfall API Error"

        data = r.json()

        rainfall_total = sum(data.get("daily", {}).get("precipitation_sum", []))

        rainfall_total = round(rainfall_total, 2)

        return rainfall_total, lat, lon, "Open-Meteo Historical Rainfall"

    except:

        return 0, None, None, "Rainfall API Failed"


# -------------------------------
# Fetch Soil Moisture
# -------------------------------
def fetch_soil_moisture(lat, lon):

    try:

        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=soil_moisture_0_1cm"

        r = requests.get(url, timeout=5)

        if r.status_code != 200:
            return 18, "Soil API Error"

        data = r.json()

        soil_array = data.get("hourly", {}).get("soil_moisture_0_1cm", [])

        if not soil_array:
            return 18, "Soil API Missing Data"

        soil_raw = soil_array[0]

        # Convert API range (0–1) → model range (2–36)
        soil_scaled = 2 + soil_raw * (36 - 2)

        soil_scaled = round(soil_scaled, 2)

        soil_scaled = max(2, min(36, soil_scaled))

        return soil_scaled, "Open-Meteo Soil API"

    except:

        return 18, "Soil API Failed"


# -------------------------------
# Estimate River Discharge
# -------------------------------
def estimate_discharge(rain):

    runoff_factor = 35

    discharge = rain * runoff_factor

    discharge = round(discharge, 2)

    return discharge, "Rainfall-Runoff Estimate"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    use_auto = request.form.get("use_auto")

    source = "Manual"

    rain = discharge = soil = None
    rain_src = dis_src = soil_src = None


    # -------------------------------
    # Automatic Mode
    # -------------------------------
    if use_auto == "on":

        city = request.form.get("city")

        if not city:
            return render_template("index.html", error="Please enter a city for automatic mode.")

        rain, lat, lon, rain_src = fetch_rainfall(city)

        discharge, dis_src = estimate_discharge(rain)

        if lat is not None and lon is not None:
            soil, soil_src = fetch_soil_moisture(lat, lon)
        else:
            soil = 18
            soil_src = "Fallback"

        source = "Automatic"


    # -------------------------------
    # Manual Mode
    # -------------------------------
    else:

        rain = request.form.get("rain")
        discharge = request.form.get("discharge")
        soil = request.form.get("soil")


    try:

        rain = float(rain)
        discharge = float(discharge)
        soil = float(soil)

        data = np.array([[rain, discharge, soil]])

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        return render_template(
            "index.html",
            prediction=prediction,
            probability=round(probability * 100, 2),
            source=source,
            rain=rain,
            discharge=discharge,
            soil=soil,
            rain_src=rain_src,
            dis_src=dis_src,
            soil_src=soil_src
        )

    except:

        return render_template("index.html", error="Invalid Input")


if __name__ == "__main__":
    app.run(debug=True)