import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

def train_models(data_path='data/sensor_data.csv', model_dir='models/'):
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Feature Engineering
    # We will use sensor_type and reading to predict anomalies
    X = df[['sensor_type', 'reading']]
    y = df['is_anomaly']
    
    # Preprocessing Pipeline
    numeric_features = ['reading']
    numeric_transformer = StandardScaler()
    
    categorical_features = ['sensor_type']
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # --- 1. Anomaly Detection (Unsupervised approach) ---
    print("\nTraining Isolation Forest (Anomaly Detection)...")
    # For Isolation forest, we train primarily on normal data to find outliers, but here we just fit on all
    iso_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', IsolationForest(contamination=0.05, random_state=42))])
    
    iso_pipeline.fit(X)
    df['iso_pred'] = iso_pipeline.predict(X)
    df['iso_pred'] = df['iso_pred'].map({1: 0, -1: 1}) # Mapping 1 to Normal(0), -1 to Anomaly(1)
    
    print("Isolation Forest Results (Unsupervised):")
    print(classification_report(y, df['iso_pred']))
    
    # --- 2. Threat Classification (Supervised approach) ---
    print("\nTraining Random Forest Classifier...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))])
    
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)
    
    print("Random Forest Results (Supervised):")
    print(classification_report(y_test, rf_preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, rf_preds))
    
    # Save Models
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(iso_pipeline, os.path.join(model_dir, 'isolation_forest.joblib'))
    joblib.dump(rf_pipeline, os.path.join(model_dir, 'random_forest.joblib'))
    print(f"\nModels saved to {model_dir}")

if __name__ == '__main__':
    train_models()
