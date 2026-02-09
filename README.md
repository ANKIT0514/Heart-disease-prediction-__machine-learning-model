# Disease Prediction System

## Project Overview
This project is an end-to-end Machine Learning system designed to predict the likelihood of disease (specifically Heart Disease) based on structured patient data. It utilizes a powerful ensemble of models including Random Forest and XGBoost to achieve high accuracy. The model is deployed via a user-friendly Flask web application.

## Key Features
- **End-to-End ML Pipeline**: From data ingestion and preprocessing to model training and evaluation.
- **Exploratory Data Analysis (EDA)**: Detailed analysis of feature distributions and correlations.
- **Advanced Models**: Implementation of Random Forest and XGBoost classifiers.
- **Model Tuning**: Hyperparameter optimization for best performance.
- **Web Interface**: Interactive Flask application for real-time predictions.

## Tech Stack
- **Language**: Python
- **Libraries**: Scikit-learn, Pandas, NumPy, XGBoost
- **Web Framework**: Flask
- **Frontend**: HTML5, CSS3, Bootstrap

## Setup Instructions
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the training pipeline (optional, pre-trained models included):
   ```bash
   python src/train_model.py
   ```
4. Start the Flask application:
   ```bash
   python app/app.py
   ```
5. Open browser at `http://127.0.0.1:5000`.

## Model Performance
- **Random Forest Accuracy**: ~88-92%
- **XGBoost Accuracy**: ~89-93%
