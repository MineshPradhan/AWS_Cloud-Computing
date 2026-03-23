from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get inputs
        cgpa = float(request.form["cgpa"])
        iq = float(request.form["iq"])
        profile_score = float(request.form["profile_score"])

        # Correct order (VERY IMPORTANT)
        data = np.array([[cgpa, iq, profile_score]])

        # Prediction
        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        # Result message
        if prediction == 1:
            result = f"🎉 Placed (Confidence: {probability:.2f})"
        else:
            result = f"❌ Not Placed (Confidence: {1 - probability:.2f})"

        return render_template("index.html", result=result)

    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")

# For AWS change this line
if __name__ == "__main__":
    app.run(debug=True)
    # app.run(host='0.0.0.0', port=8080)