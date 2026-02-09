import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def generate_symptom_data(num_samples=2000):
    np.random.seed(42)
    
    # Symptoms List
    symptoms = ['fever', 'cough', 'fatigue', 'headache', 'nausea', 'vomiting', 'diarrhea', 'muscle_pain', 'sore_throat', 'rash']
    diseases = ['Flu', 'Common Cold', 'Malaria', 'Typhoid', 'Dengue', 'Food Poisoning']
    
    data = []
    
    for _ in range(num_samples):
        disease = np.random.choice(diseases)
        sample = {s: 0 for s in symptoms}
        sample['disease'] = disease
        
        # Probabilistic symptom assignment based on disease
        if disease == 'Flu':
            if np.random.rand() > 0.1: sample['fever'] = 1
            if np.random.rand() > 0.2: sample['cough'] = 1
            if np.random.rand() > 0.3: sample['fatigue'] = 1
            if np.random.rand() > 0.3: sample['muscle_pain'] = 1
        elif disease == 'Common Cold':
            if np.random.rand() > 0.2: sample['cough'] = 1
            if np.random.rand() > 0.3: sample['sore_throat'] = 1
            if np.random.rand() > 0.5: sample['headache'] = 1
            if np.random.rand() > 0.8: sample['fever'] = 1 # Rare for cold
        elif disease == 'Malaria':
            if np.random.rand() > 0.1: sample['fever'] = 1
            if np.random.rand() > 0.2: sample['headache'] = 1
            if np.random.rand() > 0.2: sample['nausea'] = 1
            if np.random.rand() > 0.3: sample['vomiting'] = 1
        elif disease == 'Typhoid':
            if np.random.rand() > 0.1: sample['fever'] = 1
            if np.random.rand() > 0.3: sample['headache'] = 1
            if np.random.rand() > 0.3: sample['diarrhea'] = 1
            if np.random.rand() > 0.4: sample['muscle_pain'] = 1
        elif disease == 'Dengue':
            if np.random.rand() > 0.05: sample['fever'] = 1
            if np.random.rand() > 0.1: sample['rash'] = 1
            if np.random.rand() > 0.1: sample['muscle_pain'] = 1
            if np.random.rand() > 0.2: sample['headache'] = 1
        elif disease == 'Food Poisoning':
            if np.random.rand() > 0.1: sample['vomiting'] = 1
            if np.random.rand() > 0.1: sample['diarrhea'] = 1
            if np.random.rand() > 0.2: sample['nausea'] = 1
            if np.random.rand() > 0.3: sample['headache'] = 1

        data.append(sample)
        
    return pd.DataFrame(data)

def train_symptom_model():
    print("Generating symptom dataset...")
    df = generate_symptom_data()
    
    # Save dataset
    if not os.path.exists('data'):
        os.makedirs('data')
    df.to_csv(os.path.join('data', 'symptoms.csv'), index=False)
    
    X = df.drop('disease', axis=1)
    y = df['disease']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Symptom Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")
    
    # Save model
    if not os.path.exists('models'):
        os.makedirs('models')
    
    joblib.dump(model, os.path.join('models', 'symptom_model.pkl'))
    joblib.dump(list(X.columns), os.path.join('models', 'symptom_columns.pkl'))
    print("Symptom model saved.")

if __name__ == "__main__":
    train_symptom_model()
