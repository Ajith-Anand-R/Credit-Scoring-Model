import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

# Set relative imports or append current path if executed directly
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import CreditFeaturePipeline
from src.utils import calculate_metrics

def train_and_evaluate_models():
    """
    Core script to load data, engineer features, split, tune and train 3 models,
    evaluate performance, and save the models & pipeline binaries.
    """
    print("=" * 60)
    print("         CREDIT SCORING MODEL TRAINING PIPELINE         ")
    print("=" * 60)
    
    # 1. Load data
    data_path = os.path.join('data', 'credit_data.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded raw dataset with shape: {df.shape}")
    
    # Separate Features and Target
    X = df.drop(columns=['Creditworthy'])
    y = df['Creditworthy']
    
    # 2. Stratified Train-Test Split (80/20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train_raw.shape}, Testing set shape: {X_test_raw.shape}")
    
    # 3. Fit and Apply Preprocessing & Feature Engineering Pipeline
    print("\nRunning feature engineering and scaling pipeline...")
    pipeline = CreditFeaturePipeline()
    X_train = pipeline.fit_transform(X_train_raw)
    X_test = pipeline.transform(X_test_raw)
    
    # Save fitted pipeline
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    pipeline_path = os.path.join(models_dir, 'feature_pipeline.joblib')
    pipeline.save(pipeline_path)
    print(f"Feature engineering pipeline saved to {pipeline_path}")
    print(f"Preprocessed features shape: {X_train.shape}")
    print(f"Engineered feature names: {list(X_train.columns)}")
    
    # 4. Hyperparameter Tuning & Training
    models_to_train = {
        'Logistic_Regression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'solver': ['lbfgs', 'saga']
            }
        },
        'Decision_Tree': {
            'model': DecisionTreeClassifier(random_state=42),
            'params': {
                'max_depth': [3, 5, 8, 12, None],
                'min_samples_split': [2, 5, 10]
            }
        },
        'Random_Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 150],
                'max_depth': [5, 8, 12, None],
                'min_samples_split': [2, 5, 10]
            }
        }
    }
    
    trained_models = {}
    performance_summary = {}
    
    for name, config in models_to_train.items():
        print(f"\n--- Tuning & Training {name.replace('_', ' ')} ---")
        grid = GridSearchCV(
            estimator=config['model'],
            param_grid=config['params'],
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0
        )
        
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_
        
        # Save model
        model_path = os.path.join(models_dir, f"{name.lower()}.joblib")
        joblib.dump(best_model, model_path)
        print(f"Best parameters: {grid.best_params_}")
        print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")
        print(f"Saved model to {model_path}")
        
        # Evaluate on Test Set
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None
        
        metrics = calculate_metrics(y_test, y_pred, y_prob)
        print(f"Test Evaluation Metrics:")
        for metric_name, val in metrics.items():
            print(f"  - {metric_name}: {val:.4f}")
            
        trained_models[name] = best_model
        performance_summary[name] = {
            'best_params': grid.best_params_,
            'cv_roc_auc': float(grid.best_score_),
            'test_metrics': {k: float(v) for k, v in metrics.items()}
        }
        
    # Write metrics to a summary JSON for dashboard consumption
    summary_path = os.path.join(models_dir, 'model_performance_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(performance_summary, f, indent=4)
    print(f"\nSaved performance summary JSON to: {summary_path}")
    
    print("\n" + "=" * 60)
    print("         TRAINING PIPELINE COMPLETED SUCCESSFULLY        ")
    print("=" * 60)

if __name__ == '__main__':
    train_and_evaluate_models()
