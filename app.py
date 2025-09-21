from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model and scaler
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get inputs from form and convert to float
        features = [float(request.form[x]) for x in [
            'MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude'
        ]]
        features = np.array([features])

        # Scale features
        scaled_features = scaler.transform(features)

        # Predict
        predicted_price = model.predict(scaled_features)[0] * 100000  # convert to dollars
        predicted_price = round(predicted_price, 2)

        return render_template("index.html", prediction=predicted_price)
    except:
        return render_template("index.html", prediction="Invalid input!")

if __name__ == "__main__":
    app.run(debug=True)
