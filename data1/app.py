from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib

app = Flask(__name__)

# Load model & dataset info
model = joblib.load("scripts/fraud_model.pkl")
data = pd.read_csv("data1/insurance_fraud_claims(1).csv")
categorical_cols = data.select_dtypes(include='object').columns.drop("fraud_reported")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    inputs = []

    # Encode categorical
    for col in categorical_cols:
        value = request.form[col]
        le = LabelEncoder()
        le.fit(data[col])
        inputs.append(le.transform([value])[0])

    # Numeric columns
    for col in data.select_dtypes(include='number').columns.drop("fraud_reported"):
        inputs.append(float(request.form[col]))

    prediction = model.predict([inputs])[0]
    result = "Fraud" if prediction == 1 else "Not Fraud"
    return render_template('index.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)