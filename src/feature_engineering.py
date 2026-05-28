import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

class CreditFeaturePipeline:
    """
    A professional feature engineering pipeline for credit scoring.
    Handles calculation of financial ratios, categorical encoding,
    and numerical scaling for both training and inference time.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.numerical_cols = [
            'Age', 'Annual_Income', 'Credit_History_Length_Yrs',
            'Credit_Card_Limit', 'Credit_Card_Balance', 'Total_Outstanding_Debt',
            'Savings_Balance', 'Missed_Payments_2Yr', 'Previous_Defaults',
            'Debt_to_Income_Ratio', 'Credit_Card_Utilization', 
            'Savings_to_Income_Ratio', 'Savings_to_Debt_Ratio',
            'Payment_Delinquency_Ratio', 'Income_per_Age'
        ]
        self.categorical_cols = ['Employment_Status', 'Home_Ownership']
        self.all_encoded_cols = []
        self.is_fitted = False

    def _engineer_features(self, df):
        """
        Creates advanced financial features from raw columns.
        """
        # Avoid modifying the original dataframe
        df_out = df.copy()
        
        # 1. Debt-to-Income (DTI) Ratio
        df_out['Debt_to_Income_Ratio'] = df_out['Total_Outstanding_Debt'] / df_out['Annual_Income']
        
        # 2. Credit Card Utilization Rate
        # Prevent division by zero if limit is zero
        df_out['Credit_Card_Utilization'] = np.where(
            df_out['Credit_Card_Limit'] > 0,
            df_out['Credit_Card_Balance'] / df_out['Credit_Card_Limit'],
            0.0
        )
        
        # 3. Savings-to-Income Ratio
        df_out['Savings_to_Income_Ratio'] = df_out['Savings_Balance'] / df_out['Annual_Income']
        
        # 4. Savings-to-Debt Ratio
        df_out['Savings_to_Debt_Ratio'] = df_out['Savings_Balance'] / (df_out['Total_Outstanding_Debt'] + 1.0)
        
        # 5. Payment Delinquency Ratio (Missed payments adjusted by credit history length)
        df_out['Payment_Delinquency_Ratio'] = df_out['Missed_Payments_2Yr'] / (df_out['Credit_History_Length_Yrs'] + 1.0)
        
        # 6. Income per Age (affluence index)
        df_out['Income_per_Age'] = df_out['Annual_Income'] / df_out['Age']
        
        return df_out

    def fit(self, X):
        """
        Fits the scaler and records categorical levels.
        X should be a pandas DataFrame containing raw features.
        """
        # 1. Engineer features
        X_engineered = self._engineer_features(X)
        
        # 2. Get one-hot encoded structure of categorical features
        X_encoded = pd.get_dummies(X_engineered, columns=self.categorical_cols)
        
        # Record all column headers to align test/inference data later
        self.all_encoded_cols = [c for c in X_encoded.columns if c not in ['CustomerID', 'Creditworthy']]
        
        # Extract numerical features for scaling
        # Ensure they exist in the columns
        num_feats = [col for col in self.numerical_cols if col in X_encoded.columns]
        
        # Fit scaler on numerical features
        self.scaler.fit(X_encoded[num_feats])
        
        self.is_fitted = True
        return self

    def transform(self, X):
        """
        Applies feature engineering, categorical encoding, and scaling to X.
        """
        if not self.is_fitted:
            raise ValueError("Pipeline has not been fitted yet! Call fit() before transform().")
            
        # 1. Engineer features
        X_engineered = self._engineer_features(X)
        
        # 2. One-hot encoding
        X_encoded = pd.get_dummies(X_engineered, columns=self.categorical_cols)
        
        # 3. Align columns to match the fitted columns (adds missing dummy columns with 0, drops extra)
        # This is critical for inference!
        X_aligned = pd.DataFrame(index=X_encoded.index)
        for col in self.all_encoded_cols:
            if col in X_encoded.columns:
                X_aligned[col] = X_encoded[col]
            else:
                # Add missing categorical levels (e.g. if one status was missing in a test row)
                X_aligned[col] = 0
        
        # Re-cast booleans to float/int if created by pd.get_dummies
        bool_cols = X_aligned.select_dtypes(include=['bool']).columns
        X_aligned[bool_cols] = X_aligned[bool_cols].astype(int)
        
        # 4. Scale numerical features
        num_feats = [col for col in self.numerical_cols if col in X_aligned.columns]
        X_aligned[num_feats] = self.scaler.transform(X_aligned[num_feats])
        
        return X_aligned

    def fit_transform(self, X):
        """
        Fits and transforms in a single call.
        """
        self.fit(X)
        return self.transform(X)

    def save(self, filepath):
        """
        Saves the fitted pipeline to a file.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"Pipeline successfully saved to {filepath}")

    @staticmethod
    def load(filepath):
        """
        Loads a pre-fitted pipeline from a file.
        """
        return joblib.load(filepath)
