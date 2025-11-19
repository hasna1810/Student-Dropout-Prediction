"""
Student Dropout Prediction System
Flask Application - app.py

Place this file in the root directory of your project.
Make sure xgboost_model.pkl is in the same directory.
"""

from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load your trained XGBoost model
model = joblib.load('xgboost_model.pkl')

@app.route('/')
def home():
    """Render the main prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission and make prediction"""
    try:
        # Collect form data
        data = {
            'Marital status': [int(request.form['marital_status'])],
            'Gender': [int(request.form['gender'])],
            'Age at enrollment': [float(request.form['age'])],
            'Scholarship holder': [int(request.form['scholarship'])],
            'Previous qualification': [int(request.form['prev_qual'])],
            "Mother's qualification": [int(request.form['mother_qual'])],
            'Course': [int(request.form['course'])],
            'Curricular units 1st sem (approved)': [float(request.form['units1'])],
            'Curricular units 2nd sem (approved)': [float(request.form['units2'])]
        }

        # Create DataFrame
        df = pd.DataFrame(data)

        # One-hot encode categorical features (like training)
        df = pd.get_dummies(df)

        # Add missing columns with 0 (columns present in training but missing here)
        for col in model.feature_names_in_:
            if col not in df.columns:
                df[col] = 0

        # Ensure the column order matches training
        df = df[model.feature_names_in_]

        # Make prediction
        prediction = model.predict(df)[0]
        result = "Graduate" if prediction == 1 else "Dropout"

        return render_template('result.html', prediction=result)
    
    except Exception as e:
        return f"An error occurred: {str(e)}", 500

if __name__ == '__main__':
    app.run(debug=True)