from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# ==============================
# Load trained model + scaler
# ==============================
try:
    with open("mode.pkl", "rb") as f:
        model, scaler = pickle.load(f)
except Exception as e:
    print("Error loading model:", e)


# ==============================
# Home Route
# ==============================
@app.route("/")
def home():
    return "Diabetes Prediction API Running 🚀"


# ==============================
# Prediction Route
# ==============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Required fields
        required_fields = [
            "Pregnancies", "Glucose", "BloodPressure",
            "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"
        ]

        # Validate input
        for field in required_fields:
            if field not in data:
                return jsonify({
                    "error": f"{field} is missing"
                })

        # Convert input to numpy array
        input_data = np.array([
            float(data["Pregnancies"]),
            float(data["Glucose"]),
            float(data["BloodPressure"]),
            float(data["SkinThickness"]),
            float(data["Insulin"]),
            float(data["BMI"]),
            float(data["DiabetesPedigreeFunction"]),
            float(data["Age"])
        ]).reshape(1, -1)

        # Apply scaling
        input_scaled = scaler.transform(input_data)

        # Prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        result = "Diabetic" if prediction == 1 else "Not Diabetic"

        return jsonify({
            "prediction": result,
            "confidence": f"{round(probability * 100, 2)}%"
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })


# ==============================
# Run App
# ==============================
if __name__ == "__main__":
    app.run(debug=True)