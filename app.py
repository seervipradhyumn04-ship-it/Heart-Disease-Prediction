print("HEART DISEASE PROJECT RUNNING")
from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

print("Template Folder:", app.template_folder)
print("Current Directory:", os.getcwd())

app = Flask(__name__)

# Load trained model
model = joblib.load("heart_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    features = [[
        float(request.form["age"]),
        float(request.form["sex"]),
        float(request.form["cp"]),
        float(request.form["rbp"]),
        float(request.form["chol"]),
        float(request.form["fbs"]),
        float(request.form["recg"]),
        float(request.form["mhr"]),
        float(request.form["ea"]),
        float(request.form["oldpeak"]),
        float(request.form["stslope"])
    ]]

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "❤️ Heart Disease Detected"
    else:
        result = "✅ No Heart Disease"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)