import pandas as pd
import numpy as np
import os

def generate_data(num_samples=1000):
    np.random.seed(42)
    
    # Feature ranges based on typical Heart Disease dataset
    age = np.random.randint(29, 78, num_samples)
    sex = np.random.randint(0, 2, num_samples)
    cp = np.random.randint(0, 4, num_samples)
    trestbps = np.random.randint(94, 201, num_samples)
    chol = np.random.randint(126, 565, num_samples)
    fbs = np.random.randint(0, 2, num_samples)
    restecg = np.random.randint(0, 3, num_samples)
    thalach = np.random.randint(71, 203, num_samples)
    exang = np.random.randint(0, 2, num_samples)
    oldpeak = np.round(np.random.uniform(0, 6.2, num_samples), 1)
    slope = np.random.randint(0, 3, num_samples)
    ca = np.random.randint(0, 5, num_samples)
    thal = np.random.randint(0, 4, num_samples)
    
    # Generate target with some correlation to features for realistic model training
    # Simplified logic: older people with higher cholesterol/bps/thalach are more likely to have heart disease
    target_prob = (
        (age > 50).astype(int) * 0.2 +
        (sex == 1).astype(int) * 0.1 +
        (cp > 0).astype(int) * 0.2 +
        (thalach > 150).astype(int) * 0.15 +
        (oldpeak > 1.5).astype(int) * 0.15 +
        np.random.normal(0, 0.1, num_samples)
    )
    target = (target_prob > 0.5).astype(int)
    
    data = pd.DataFrame({
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg,
        'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak,
        'slope': slope, 'ca': ca, 'thal': thal, 'target': target
    })
    
    return data

if __name__ == "__main__":
    print("Generating synthetic dataset...")
    df = generate_data()
    output_path = os.path.join('data', 'heart.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(df.head())
    print(f"\nShape: {df.shape}")
