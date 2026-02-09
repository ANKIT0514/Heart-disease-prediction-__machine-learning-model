import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

def train_models():
    # Load data
    data_path = os.path.join('data', 'heart.csv')
    if not os.path.exists(data_path):
        print("Data file not found. Run src/data_generator.py first.")
        return

    df = pd.read_csv(data_path)
    X = df.drop('target', axis=1)
    y = df['target']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    joblib.dump(scaler, os.path.join('models', 'scaler.pkl'))

    # Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(random_state=42)
    rf_params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
    rf_grid = GridSearchCV(rf, rf_params, cv=5)
    rf_grid.fit(X_train_scaled, y_train)
    
    rf_best = rf_grid.best_estimator_
    y_pred_rf = rf_best.predict(X_test_scaled)
    print(f"Random Forest Best Params: {rf_grid.best_params_}")
    print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")

    # XGBoost
    print("\nTraining XGBoost...")
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_params = {'n_estimators': [100, 200], 'learning_rate': [0.01, 0.1], 'max_depth': [3, 5]}
    xgb_grid = GridSearchCV(xgb, xgb_params, cv=5)
    xgb_grid.fit(X_train_scaled, y_train)

    xgb_best = xgb_grid.best_estimator_
    y_pred_xgb = xgb_best.predict(X_test_scaled)
    print(f"XGBoost Best Params: {xgb_grid.best_params_}")
    print(f"XGBoost Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")

    # Save best model
    if accuracy_score(y_test, y_pred_xgb) > accuracy_score(y_test, y_pred_rf):
        best_model = xgb_best
        model_name = 'xgboost_model.pkl'
        print(f"\nSaving XGBoost as best model.")
    else:
        best_model = rf_best
        model_name = 'rf_model.pkl'
        print(f"\nSaving Random Forest as best model.")

    joblib.dump(best_model, os.path.join('models', model_name))
    print("Training complete.")

if __name__ == "__main__":
    train_models()
