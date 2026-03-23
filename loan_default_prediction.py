"""
Loan Default Prediction - Refactored Machine Learning Pipeline

This module provides a clean, production-ready implementation for predicting
loan defaults using scikit-learn pipelines and custom transformers.

All data preprocessing and feature engineering steps are integrated into
a unified sklearn Pipeline for consistent training and inference.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


COLUMNS_TO_DROP_INITIAL = ['desc', 'url']
COLUMNS_TO_DROP_FEATURE_LEAKAGE = [
    'id', 'member_id', 'funded_amnt', 'funded_amnt_inv',
    'grade', 'sub_grade', 'emp_title'
]
COLUMNS_TO_DROP_IRRELEVANT = ['issue_d', 'zip_code']
COLUMNS_TO_DROP_POST_PAYMENT = [
    'out_prncp', 'out_prncp_inv', 'total_pymnt', 'total_pymnt_inv',
    'total_rec_prncp', 'total_rec_int', 'total_rec_late_fee'
]
COLUMNS_TO_DROP_RECOVERY = [
    'recoveries', 'collection_recovery_fee', 'last_pymnt_d', 'last_pymnt_amnt'
]
COLUMNS_TO_DROP_FINAL = ['last_credit_pull_d', 'earliest_cr_line', 'addr_state']

EMP_LENGTH_MAPPING = {
    "10+ years": 10, "9 years": 9, "8 years": 8, "7 years": 7,
    "6 years": 6, "5 years": 5, "4 years": 4, "3 years": 3,
    "2 years": 2, "1 year": 1, "< 1 year": 0, "n/a": 0
}

LOAN_STATUS_MAPPING = {"Fully Paid": 1, "Charged Off": 0}

CATEGORICAL_COLUMNS = ["home_ownership", "verification_status", "emp_length", "purpose", "term"]
PERCENTAGE_COLUMNS = ["int_rate", "revol_util"]


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop specified columns from the DataFrame.

    This transformer is compatible with sklearn Pipeline and can be used
    to remove unnecessary columns as part of the feature engineering pipeline.
    """

    def __init__(self, columns=None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.drop(columns=self.columns, errors='ignore')
        return X


class PercentageTransformer(BaseEstimator, TransformerMixin):
    """Transform percentage strings to float values.

    Converts columns containing percentage strings (e.g., '10.65%') to
    float values by stripping the '%' character.

    This transformer is compatible with sklearn Pipeline.
    """

    def __init__(self, columns=None):
        self.columns = columns or PERCENTAGE_COLUMNS

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.columns:
            if col in X.columns:
                X[col] = X[col].astype(str).str.rstrip('%').astype(float)
        return X


class EmpLengthTransformer(BaseEstimator, TransformerMixin):
    """Transform employment length strings to numeric values.

    Converts employment length strings (e.g., '10+ years', '< 1 year')
    to numeric values using a predefined mapping.

    This transformer is compatible with sklearn Pipeline.
    """

    def __init__(self, mapping=None, column='emp_length'):
        self.mapping = mapping or EMP_LENGTH_MAPPING
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.column in X.columns:
            X[self.column] = X[self.column].map(self.mapping).fillna(0)
        return X


class DataFrameFunctionTransformer(BaseEstimator, TransformerMixin):
    """Apply a custom function to a DataFrame within a Pipeline.

    This is a generic transformer that wraps any function for use
    in sklearn Pipeline.
    """

    def __init__(self, func):
        self.func = func

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.func(X)


def build_feature_engineering_pipeline():
    """Build the feature engineering pipeline with custom transformers.

    This pipeline includes:
    1. PercentageTransformer - converts percentage strings to floats
    2. EmpLengthTransformer - maps employment length to numeric values
    3. ColumnDropper - removes unnecessary columns

    Returns
    -------
    Pipeline
        Feature engineering pipeline.
    """
    pipeline = Pipeline([
        ('percentage_transformer', PercentageTransformer(columns=PERCENTAGE_COLUMNS)),
        ('emp_length_transformer', EmpLengthTransformer(mapping=EMP_LENGTH_MAPPING)),
        ('column_dropper', ColumnDropper(columns=COLUMNS_TO_DROP_FINAL))
    ])
    return pipeline


def build_column_transformer(numerical_columns, categorical_columns):
    """Build a ColumnTransformer for feature preprocessing.

    Uses sklearn's ColumnTransformer to apply different transformations
    to numerical and categorical columns:
    - Numerical: SimpleImputer (median) + StandardScaler
    - Categorical: SimpleImputer (constant) + OneHotEncoder

    Parameters
    ----------
    numerical_columns : list
        List of numerical column names.
    categorical_columns : list
        List of categorical column names.

    Returns
    -------
    ColumnTransformer
        Configured preprocessor.
    """
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_columns),
            ('cat', categorical_transformer, categorical_columns)
        ],
        remainder='drop'
    )

    return preprocessor


def build_full_pipeline(numerical_columns, categorical_columns, classifier):
    """Build a complete ML pipeline with all preprocessing steps.

    The pipeline integrates:
    1. Feature engineering (custom transformers)
    2. ColumnTransformer (numerical scaling + categorical encoding)
    3. VarianceThreshold (remove constant features)
    4. Classifier

    Parameters
    ----------
    numerical_columns : list
        List of numerical column names.
    categorical_columns : list
        List of categorical column names.
    classifier : estimator
        Classifier to use.

    Returns
    -------
    Pipeline
        Complete ML pipeline ready for training.
    """
    feature_engineering = build_feature_engineering_pipeline()
    preprocessor = build_column_transformer(numerical_columns, categorical_columns)

    pipeline = Pipeline(steps=[
        ('feature_engineering', feature_engineering),
        ('preprocessor', preprocessor),
        ('variance_threshold', VarianceThreshold(threshold=0.0)),
        ('classifier', classifier)
    ])
    return pipeline


def evaluate_model(y_true, y_pred, model_name="Model"):
    """Evaluate model performance using sklearn metrics.

    Uses sklearn.metrics functions instead of manual calculations:
    - accuracy_score, precision_score, recall_score, f1_score
    - confusion_matrix for TP/TN/FP/FN

    Parameters
    ----------
    y_true : array-like
        True labels.
    y_pred : array-like
        Predicted labels.
    model_name : str, optional
        Name of the model for display.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n{'=' * 50}")
    print(f"{model_name} Evaluation Results")
    print(f"{'=' * 50}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {tn}, FP: {fp}")
    print(f"  FN: {fn}, TP: {tp}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Charged Off', 'Fully Paid']))

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'true_positive': tp,
        'true_negative': tn,
        'false_positive': fp,
        'false_negative': fn
    }


def train_and_evaluate_model(pipeline, X, y, cv=5, model_name="Model"):
    """Train model using cross-validation and evaluate performance.

    Uses sklearn.model_selection.KFold and cross_val_predict
    instead of deprecated sklearn.cross_validation.

    Parameters
    ----------
    pipeline : Pipeline
        ML pipeline to train.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    cv : int, optional
        Number of cross-validation folds.
    model_name : str, optional
        Name of the model for display.

    Returns
    -------
    dict
        Evaluation metrics.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    predictions = cross_val_predict(pipeline, X, y, cv=kf)

    return evaluate_model(y, predictions, model_name)


def get_column_types(features, categorical_columns):
    """Identify numerical and categorical columns.

    Only returns columns that actually exist in the features DataFrame.
    Uses dtype to properly identify numeric columns.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix.
    categorical_columns : list
        List of known categorical column names.

    Returns
    -------
    tuple
        (numerical_columns, categorical_columns_present)
    """
    available_cols = set(features.columns)
    cat_cols = [col for col in categorical_columns if col in available_cols]

    num_cols = []
    for col in features.columns:
        if col not in cat_cols:
            if pd.api.types.is_numeric_dtype(features[col]):
                num_cols.append(col)
            else:
                cat_cols.append(col)

    return num_cols, cat_cols


def load_data(filepath, low_memory=False, skiprows=1):
    """Load loan data from CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    low_memory : bool, optional
        Whether to use low memory mode for pandas.
    skiprows : int, optional
        Number of rows to skip at the beginning.

    Returns
    -------
    pd.DataFrame
        Loaded loan data.
    """
    try:
        data = pd.read_csv(filepath, low_memory=low_memory, skiprows=skiprows)
        print(f"Loaded dataset with {data.shape[0]} samples and {data.shape[1]} features.")
        return data
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None


def clean_data(data):
    """Apply data cleaning steps that affect row count.

    These steps must be done before Pipeline because they change
    the number of samples, which would cause index mismatch with y.

    Steps include:
    1. Drop initial columns (desc, url)
    2. Drop high-null columns (>50% missing)
    3. Drop duplicates
    4. Drop feature leakage columns
    5. Drop irrelevant columns
    6. Drop post-payment columns
    7. Drop recovery columns
    8. Filter loan status and convert to binary
    9. Drop single-value columns
    10. Drop rows with null values

    Parameters
    ----------
    data : pd.DataFrame
        Raw loan data.

    Returns
    -------
    pd.DataFrame
        Cleaned data with features and target.
    """
    data = data.drop(columns=COLUMNS_TO_DROP_INITIAL, errors='ignore')

    half_point = len(data) / 2
    data = data.dropna(thresh=half_point, axis=1)

    data = data.drop_duplicates()

    data = data.drop(columns=COLUMNS_TO_DROP_FEATURE_LEAKAGE, errors='ignore')
    data = data.drop(columns=COLUMNS_TO_DROP_IRRELEVANT, errors='ignore')
    data = data.drop(columns=COLUMNS_TO_DROP_POST_PAYMENT, errors='ignore')
    data = data.drop(columns=COLUMNS_TO_DROP_RECOVERY, errors='ignore')

    valid_statuses = list(LOAN_STATUS_MAPPING.keys())
    data = data[data['loan_status'].isin(valid_statuses)].copy()
    data['loan_status'] = data['loan_status'].map(LOAN_STATUS_MAPPING)

    drop_cols = []
    for col in data.columns:
        unique_vals = data[col].dropna().unique()
        if len(unique_vals) == 1:
            drop_cols.append(col)
    data = data.drop(columns=drop_cols)

    data = data.drop(columns=['pub_rec_bankruptcies'], errors='ignore')
    data = data.dropna(axis=0)

    data = data.drop(columns=COLUMNS_TO_DROP_FINAL, errors='ignore')

    return data


def main():
    """Main entry point for the loan default prediction pipeline."""
    import zipfile
    import os

    zip_path = "LoanStats3a.csv.zip"
    fallback_path = "loans_2007.csv"

    print("=" * 60)
    print("Loan Default Prediction Pipeline")
    print("=" * 60)

    print("\n[Step 1] Loading data...")
    data = None

    if os.path.exists(zip_path):
        with zipfile.ZipFile(zip_path, 'r') as zf:
            csv_files = [f for f in zf.namelist() if f.endswith('.csv')]
            if csv_files:
                with zf.open(csv_files[0]) as f:
                    data = pd.read_csv(f, low_memory=False, skiprows=1)
                print(f"Loaded dataset with {data.shape[0]} samples and {data.shape[1]} features.")
    elif os.path.exists(fallback_path):
        data = load_data(fallback_path, skiprows=0)
    else:
        print("Error: No data file found.")
        return

    if data is None:
        return

    print("\n[Step 2] Cleaning data (row-affecting operations)...")
    data = clean_data(data)
    print(f"Dataset shape after cleaning: {data.shape}")

    print("\n[Step 3] Separating features and target...")
    target = data['loan_status']
    features = data.drop(columns=['loan_status'])
    print(f"Features shape: {features.shape}")
    print(f"Target distribution:\n{target.value_counts()}")

    print("\n[Step 4] Identifying column types...")
    numerical_cols, categorical_cols = get_column_types(features, CATEGORICAL_COLUMNS)
    print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

    print("\n[Step 5] Building and training models...")
    print("-" * 60)

    models = {
        "Logistic Regression (Default)": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Logistic Regression (Custom Weights)": LogisticRegression(
            max_iter=1000, class_weight={0: 10, 1: 1}, random_state=42
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            class_weight="balanced", random_state=42, n_estimators=100
        )
    }

    results = {}
    for model_name, classifier in models.items():
        print(f"\n>>> Training {model_name}...")
        pipeline = build_full_pipeline(numerical_cols, categorical_cols, classifier)
        results[model_name] = train_and_evaluate_model(
            pipeline, features, target, cv=5, model_name=model_name
        )

    print("\n" + "=" * 60)
    print("Summary of All Models")
    print("=" * 60)
    summary_df = pd.DataFrame(results).T
    print(summary_df[['accuracy', 'precision', 'recall', 'f1']].round(4))


if __name__ == '__main__':
    main()
