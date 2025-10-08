# pyright: basic

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Get list of categorical columns to encode"""
    categorical_cols = ["aircraft_type", "flight_phase"]

    if "flight_id" in df.columns:
        categorical_cols.append("flight_id")

    # Handle any other object-type columns
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in object_cols:
        if col not in categorical_cols and col not in ["idx", "fuel_kg"]:
            categorical_cols.append(col)

    return categorical_cols


def encode_categorical_features(
    df: pd.DataFrame, le_dict: Dict[str, LabelEncoder] | None = None, fit_encoders: bool = True
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """Encode categorical features using LabelEncoder

    Args:
        df: DataFrame to encode
        le_dict: Existing label encoders (for prediction)
        fit_encoders: Whether to fit new encoders (True for training, False for prediction)

    Returns:
        Tuple of (encoded_df, label_encoders_dict)
    """
    df = df.copy()
    categorical_cols = get_categorical_columns(df)

    if le_dict is None:
        le_dict = {}

    # Encode categorical variables
    for col in categorical_cols:
        if col in df.columns:
            if fit_encoders:
                # Training: fit new encoder
                le = LabelEncoder()
                df[col + "_encoded"] = le.fit_transform(df[col].fillna("unknown").astype(str))
                le_dict[col] = le
            else:
                # Prediction: use existing encoder
                if col in le_dict:
                    le = le_dict[col]

                    def safe_transform(x):
                        if pd.isna(x):
                            return (
                                le.transform(["unknown"])[0]  # pyright: ignore[reportIndexIssue]
                                if "unknown" in le.classes_
                                else 0
                            )
                        str_x = str(x)
                        if str_x in le.classes_:
                            return le.transform([str_x])[0]  # pyright: ignore[reportIndexIssue]
                        else:
                            # For unseen categories, assign to 'unknown' if it exists, otherwise use 0
                            return (
                                le.transform(["unknown"])[0]  # pyright: ignore[reportIndexIssue]
                                if "unknown" in le.classes_
                                else 0
                            )

                    df[col + "_encoded"] = df[col].apply(
                        safe_transform  # pyright: ignore[reportCallIssue, reportArgumentType]
                    )

    return df, le_dict


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get list of feature columns (excluding target and metadata)"""
    exclude_cols = {
        "idx",  # Index column
        "fuel_kg",  # Target variable
        "flight_id",  # Use encoded version instead
        "aircraft_type",  # Use encoded version instead
        "flight_phase",  # Use encoded version instead
    }

    # Add any other object columns to exclude list (we use encoded versions)
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()
    exclude_cols.update(object_cols)

    # Select feature columns (everything except excluded columns)
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    return feature_cols


def apply_scaling(
    X: pd.DataFrame, scaler: StandardScaler | None = None, fit_scaler: bool = True
) -> Tuple[pd.DataFrame, StandardScaler | None]:
    """Apply scaling to numerical features

    Args:
        X: Feature matrix
        scaler: Existing scaler (for prediction)
        fit_scaler: Whether to fit new scaler (True for training, False for prediction)

    Returns:
        Tuple of (scaled_X, scaler)
    """
    X = X.copy()
    numerical_cols = X.select_dtypes(include=[np.number]).columns

    # Identify numerical columns (excluding encoded categorical)
    numerical_feature_cols = [col for col in numerical_cols if not col.endswith("_encoded")]

    if not numerical_feature_cols:
        return X, scaler

    if fit_scaler:
        # Training: fit new scaler
        if scaler is None:
            scaler = StandardScaler()
        X[numerical_feature_cols] = scaler.fit_transform(X[numerical_feature_cols])
    else:
        # Prediction: use existing scaler
        if scaler is not None:
            X[numerical_feature_cols] = scaler.transform(X[numerical_feature_cols])

    return X, scaler


def prepare_features_pipeline(
    df: pd.DataFrame,
    le_dict: Dict[str, LabelEncoder] | None = None,
    scaler: StandardScaler | None = None,
    feature_cols: list[str] | None = None,
    use_scaling: bool = True,
    fit_preprocessing: bool = True,
) -> Tuple[pd.DataFrame, pd.Series | None, Dict[str, LabelEncoder], StandardScaler | None, list[str]]:
    """Complete feature preparation pipeline

    Args:
        df: Input DataFrame
        le_dict: Existing label encoders (for prediction)
        scaler: Existing scaler (for prediction)
        feature_cols: Expected feature columns (for prediction)
        use_scaling: Whether to apply scaling
        fit_preprocessing: True for training, False for prediction

    Returns:
        Tuple of (X, y, le_dict, scaler, feature_cols)
    """
    df = df.copy()

    # Encode categorical features
    df, le_dict = encode_categorical_features(df, le_dict, fit_preprocessing)

    # Get feature columns
    if feature_cols is None:
        feature_cols = get_feature_columns(df)
    else:
        # For prediction: ensure all expected features are present
        missing_features = [col for col in feature_cols if col not in df.columns]
        if missing_features:
            print(f"Warning: Missing features in data: {missing_features}")
            # Add missing features with default values
            for col in missing_features:
                df[col] = 0

    # Prepare feature matrix
    X = df[feature_cols].copy()

    # Fill missing values
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    X[numerical_cols] = X[numerical_cols].fillna(X[numerical_cols].median() if fit_preprocessing else 0)
    X = X.fillna(0)

    # Apply scaling if requested
    if use_scaling:
        X, scaler = apply_scaling(X, scaler, fit_preprocessing)

    # Get target variable
    y = df["fuel_kg"] if "fuel_kg" in df.columns else None

    return X, y, le_dict, scaler, feature_cols
