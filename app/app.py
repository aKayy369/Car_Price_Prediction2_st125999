import dash
from dash import html, dcc
from dash.dependencies import Input, Output, State
import joblib
import pandas as pd
import numpy as np
from pipeline import CarPricePipeline
from linear_model import LinearRegression

from regularization import NormalReg, LassoReg, RidgeReg, PolynomialReg 
# =====================================================
# Regularization Classes
# ==============
# =====================================================
pipeline = joblib.load("car_price_pipeline.pkl")

# =====================================================
# Dash App
# =====================================================
app = dash.Dash(__name__, suppress_callback_exceptions=True)
server = app.server

app.layout = html.Div([
    html.H1("🚗 Car Price Prediction (Custom Linear Regression Model)"),
    html.P("Enter your car details below to predict price."),

    html.Div([
        html.Label("Year:"),
        dcc.Input(id="year", type="number", placeholder="e.g. 2018"),

        html.Label("Fuel:"),
        dcc.Dropdown(
            id="fuel",
            options=[{"label": f, "value": f} for f in ["Petrol", "Diesel"]],
            placeholder="Select Fuel"
        ),

        html.Label("Brand:"),
        dcc.Input(id="brand", type="text", placeholder="e.g. Maruti"),

        html.Label("Transmission:"),
        dcc.Dropdown(
            id="transmission",
            options=[{"label": t, "value": t} for t in ["Manual", "Automatic"]],
            placeholder="Select Transmission"
        ),

        html.Label("Engine (CC):"),
        dcc.Input(id="engine", type="number", placeholder="e.g. 1498"),

        html.Label("Max Power (bhp):"),
        dcc.Input(id="max_power", type="number", step=0.1, placeholder="e.g. 103.5"),

        html.Label("Mileage (km/l):"),
        dcc.Input(id="mileage", type="number", step=0.1, placeholder="e.g. 18.9"),

        html.Br(), html.Br(),
        html.Button("Predict Price", id="submit-button", n_clicks=0,
                    style={"backgroundColor": "#007BFF", "color": "white", "padding": "10px 20px"}),
    ], style={
        "display": "grid",
        "grid-template-columns": "200px 300px",
        "gap": "12px",
        "margin-bottom": "20px"
    }),

    html.Div(id="output-box", style={"marginTop": "20px", "fontSize": 22, "color": "darkblue"})
])

# =====================================================
# Callback
# =====================================================
@app.callback(
    Output("output-box", "children"),
    Input("submit-button", "n_clicks"),
    State("year", "value"),
    State("fuel", "value"),
    State("brand", "value"),
    State("transmission", "value"),
    State("engine", "value"),
    State("max_power", "value"),
    State("mileage", "value"),
)
def predict_price(n_clicks, year, fuel, brand, transmission, engine, max_power, mileage):
    if n_clicks > 0:
        # 🚫 Block if any field is empty
        if any(v is None or v == "" for v in [year, fuel, brand, transmission, engine, max_power, mileage]):
            return "⚠️ Please fill all fields before predicting."

        try:
            # Always feed km_driven=12 (hidden from UI)
            data = {
                "year": year,
                "km_driven": 12,
                "fuel": fuel,
                "brand": brand,
                "transmission": transmission,
                "engine": engine,
                "max_power": max_power,
                "mileage": mileage
            }
            input_df = pd.DataFrame([data])
            prediction = pipeline.predict(input_df)[0]

            if prediction <= 50000:
                return "⚠️ Prediction seems unrealistic (too low). Please check inputs."
            return f"✅ Predicted Price: ₹{round(prediction, 2):,}"
        except Exception as e:
            return f"⚠️ Error: {str(e)}"
    return ""

# =====================================================
# Run App
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
