from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("student_performance_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([[
        data["studytime"],
        data["failures"],
        data["absences"],
        data["G1"],
        data["G2"]
    ]])

    prediction = model.predict(features)[0]

    labels = ["AtRisk", "Average", "High"]

    return jsonify({"result": labels[prediction]})

if __name__ == "__main__":
    app.run()
