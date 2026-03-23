"""Loan Default Prediction - Refactored Code

This script refactors the original Jupyter Notebook into a clean,
production-ready Python code with proper pipeline architecture.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# -----------------------------------------------------------------------------
# Custom Transformers
# -----------------------------------------------------------------------------

class PercentageConverter(BaseEstimator, TransformerMixin):
    """Convert percentage string columns (e.g., '10.5%' to float (e.g., 0.105))."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.columns is not None:
            for col in self.columns:
                X[col] = X[col].astype(str).str.rstrip('%').astype('float') / 100.0
        return X


class EmploymentLengthMapper(BaseEstimator, TransformerMixin):
    """Map employment length strings to numerical values."""

    def __init__(self, column='emp_length'):
        self.column = column
        self.mapping = {
            '10+ years': 10,
            '9 years': 9,
            '8 years': 8,
            '7 years': 7,
            '6 years': 6,
            '5 years': 5,
            '4 years': 4,
            '3 years': 3,
            '2 years': 2,
            '1 year': 1,
            '< 1 year': 0,
            'n/a': np.nan
        }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X[self.column] = X[self.column].map(self.mapping)
        return X


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Select specific columns from DataFrame."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.columns is None:
            return X
        return X[self.columns].copy()


# -----------------------------------------------------------------------------
# Data Loading and Preprocessing
# -----------------------------------------------------------------------------

def load_data(file_path):
    """
    Load and perform initial data cleaning.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame with loaded and cleaned loan data
    """
    loan_data = pd.read_csv(file_path, low_memory=False, skiprows=1)
    
    print(f"The loan dataset has {loan_data.shape[0]} samples with {loan_data.shape[1]} features.")
    
    # Drop columns with more than 50% missing values
    half_count = len(loan_data) / 2
    loan_data = loan_data.dropna(thresh=half_count, axis=1)
    
    # Drop irrelevant columns
    irrelevant_cols = ['desc', 'url', 'id', 'member_id', 'grade', 'sub_grade', 
                  'emp_title', 'title', 'zip_code', 'issue_d']
    
    existing_cols = [col for col in irrelevant_cols if col in loan_data.columns]
    loan_data = loan_data.drop(existing_cols, axis=1)
    
    # Keep only relevant loan statuses
    loan_data = loan_data[(loan_data['loan_status'] == 'Fully Paid') | 
                          (loan_data['loan_status'] == 'Charged Off')]
    
    # Convert target variable to binary
    loan_data['loan_status'] = loan_data['loan_status'].replace({
        'Fully Paid': 1,
        'Charged Off': 0
    })
    
    return loan_data


# -----------------------------------------------------------------------------
# Feature Engineering Pipeline
# -----------------------------------------------------------------------------

def build_feature_pipeline():
    """
    Build a complete feature engineering pipeline.
    
    Returns:
        ColumnTransformer with all preprocessing steps
    """
    percentage_cols = ['int_rate', 'revol_util']
    
    numeric_features = [
        'loan_amnt', 'funded_amnt', 'funded_amnt_inv', 'int_rate',
        'installment', 'annual_inc', 'dti', 'delinq_2yrs', 'inq_last_6mths',
        'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc',
        'out_prncp', 'out_prncp_inv', 'total_pymnt', 'total_pymnt_inv',
        'total_rec_prncp', 'total_rec_int', 'total_rec_late_fee', 'recoveries',
        'collection_recovery_fee', 'last_pymnt_amnt',
        'collections_12_mths_ex_med', 'policy_code', 'acc_now_delinq',
        'chargeoff_within_12_mths', 'delinq_amnt', 'tax_liens',
        'emp_length'  # 将被EmploymentLengthMapper转换后成为数值特征
    ]
    
    categorical_features = [
        'term', 'home_ownership', 'verification_status',
        'pymnt_plan', 'purpose', 'initial_list_status',
        'application_type'
    ]
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    full_pipeline = Pipeline(steps=[
        # 自定义转换器：处理百分比字符串（如"10.65%" -> 0.1065）
        ('percent_converter', PercentageConverter(columns=percentage_cols)),
        # 自定义转换器：将工作年限文本映射为数值（如"10+ years" -> 10）
        ('emp_length_mapper', EmploymentLengthMapper(column='emp_length')),
        # 标准预处理流水线
        ('preprocessor', preprocessor),
        # 过滤方差为0的常数列
        ('variance_threshold', VarianceThreshold(threshold=0.0))
    ])
    
    return full_pipeline, numeric_features + categorical_features


# -----------------------------------------------------------------------------
# Model Evaluation
# -----------------------------------------------------------------------------

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Evaluate model performance using sklearn metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model for display
        
    Returns:
        Dictionary of metrics
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\n{model_name} Performance Metrics:")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1 Score: {f1:.6f}")
    print("\nConfusion Matrix:")
    print(f"True Positives (TP): {tp}")
    print(f"True Negatives (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print("=" * 50)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }


def train_and_evaluate(X, y, model, model_name="Model"):
    """
    Train and evaluate a model using cross-validation.
    
    Args:
        X: Features
        y: Target
        model: Model to train
        model_name: Name of the model
        
    Returns:
        Trained model and predictions
    """
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    predictions = cross_val_predict(model, X, y, cv=kf)
    predictions = pd.Series(predictions, index=y.index)
    
    evaluate_model(y, predictions, model_name)
    
    return model, predictions


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------

def main():
    """Main execution function."""
    print("=" * 60)
    print("Loan Default Prediction - Refactored")
    print("=" * 60)
    
    # Load data
    file_path = "LoanStats3a.csv"
    loan_data = load_data(file_path)
    
    # Separate features and target
    target = loan_data['loan_status']
    features = loan_data.drop('loan_status', axis=1)
    
    print(f"\nTarget distribution:\n{target.value_counts()}")
    print(f"\nFinal features shape: {features.shape}")
    
    # Build and apply feature pipeline
    pipeline, selected_features = build_feature_pipeline()
    
    print("\nApplying feature engineering pipeline...")
    X_processed = pipeline.fit_transform(features)
    print(f"Processed features shape: {X_processed.shape}")
    
    # Train Logistic Regression model
    print("\n" + "=" * 60)
    print("Training Logistic Regression (balanced class weights)")
    print("=" * 60)
    
    lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    lr_model, lr_preds = train_and_evaluate(X_processed, target, lr_model, "Logistic Regression")
    
    print("\n" + "=" * 60)
    print("Training Logistic Regression (default parameters)")
    print("=" * 60)
    
    lr_model_default = LogisticRegression(max_iter=1000, random_state=42)
    _, _ = train_and_evaluate(X_processed, target, lr_model_default, "Logistic Regression (Default)")
    
    print("\n" + "=" * 60)
    print("Training Random Forest Classifier")
    print("=" * 60)
    
    rf_model = RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)
    _, _ = train_and_evaluate(X_processed, target, rf_model, "Random Forest")
    
    print("\nRefactoring completed successfully!")


if __name__ == "__main__":
    main()
