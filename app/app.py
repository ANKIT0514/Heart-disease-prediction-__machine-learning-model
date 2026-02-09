from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model and scaler
MODEL_PATH = os.path.join('models', 'xgboost_model.pkl')
SCALER_PATH = os.path.join('models', 'scaler.pkl')

if not os.path.exists(MODEL_PATH):
    # Fallback to RF if XGBoost not found
    MODEL_PATH = os.path.join('models', 'rf_model.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract features from form
            features = {
                'age': int(request.form['age']),
                'sex': int(request.form['sex']),
                'cp': int(request.form['cp']),
                'trestbps': int(request.form['trestbps']),
                'chol': int(request.form['chol']),
                'fbs': int(request.form['fbs']),
                'restecg': int(request.form['restecg']),
                'thalach': int(request.form['thalach']),
                'exang': int(request.form['exang']),
                'oldpeak': float(request.form['oldpeak']),
                'slope': int(request.form['slope']),
                'ca': int(request.form['ca']),
                'thal': int(request.form['thal'])
            }
            
            # Create DataFrame with correct column order
            columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                       'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
            input_df = pd.DataFrame([features], columns=columns)
            
            # Scale features
            input_scaled = scaler.transform(input_df)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]
            
            result = "Positive (Risk)" if prediction == 1 else "Negative (No Risk)"
            
            return render_template('result.html', result=result, probability=round(probability * 100, 2))
        
        except Exception as e:
            return render_template('index.html', error=str(e))

# -- Symptom Checker Logic --
SYMPTOM_MODEL_PATH = os.path.join('models', 'symptom_model.pkl')
SYMPTOM_COLS_PATH = os.path.join('models', 'symptom_columns.pkl')

if os.path.exists(SYMPTOM_MODEL_PATH):
    symptom_model = joblib.load(SYMPTOM_MODEL_PATH)
    symptom_columns = joblib.load(SYMPTOM_COLS_PATH)
else:
    symptom_model = None
    symptom_columns = []

@app.route('/symptoms')
def symptoms():
    return render_template('symptoms.html', symptoms=symptom_columns)

@app.route('/check_symptoms', methods=['POST'])
def check_symptoms():
    if not symptom_model:
        return "Symptom model not found.", 500
        
    selected_symptoms = request.form.getlist('symptoms')
    
    # Create input vector
    input_data = {s: 0 for s in symptom_columns}
    for s in selected_symptoms:
        if s in input_data:
            input_data[s] = 1
            
    input_df = pd.DataFrame([input_data])
    
    # Predict
    prediction = symptom_model.predict(input_df)[0]
    probabilities = symptom_model.predict_proba(input_df)[0]
    confidence = max(probabilities)
    
    return render_template('result.html', result=f"Potential Diagnosis: {prediction}", probability=round(confidence * 100, 2))


if __name__ == '__main__':
    app.run(debug=True)
