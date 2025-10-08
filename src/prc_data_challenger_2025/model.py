# pyright: basic

from pathlib import Path
from typing import Any, Dict, NamedTuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

from .dataset import create_training_dataset
from .preprocessing import prepare_features_pipeline
from .source import DATA_DIR


class FeatureInfo(NamedTuple):
    """Container for feature preparation results"""

    feature_cols: list[str]
    le_dict: Dict[str, LabelEncoder]
    scaler: StandardScaler | None
    X: pd.DataFrame
    y: pd.Series | None


def prepare_features(df: pd.DataFrame, use_scaling: bool = True) -> FeatureInfo:
    """Prepare features for training"""

    X, y, le_dict, scaler, feature_cols = prepare_features_pipeline(
        df=df, use_scaling=use_scaling, fit_preprocessing=True
    )

    print(f"Selected {len(feature_cols)} features:")
    print(f"Categorical features encoded: {list(le_dict.keys())}")

    return FeatureInfo(feature_cols, le_dict, scaler, X, y)


def train_models(X: pd.DataFrame, y: pd.Series | None) -> Dict[str, Dict[str, Any]]:
    """Train multiple models and compare performance"""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42
        ),
        "XGBoost": xgb.XGBRegressor(n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42, n_jobs=-1),
    }

    results: Dict[str, Dict[str, Any]] = {}

    for name, model in tqdm(models.items(), desc="Training models", total=len(models)):
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")

        results[name] = {
            "model": model,
            "rmse": rmse,
            "mae": mae,
            "cv_rmse": -cv_scores.mean(),
            "cv_std": cv_scores.std(),
        }

        print(f"{name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, CV RMSE: {-cv_scores.mean():.2f}±{cv_scores.std():.2f}")

    return results


def save_model_artifacts(results: Dict[str, Dict[str, Any]], feature_info: FeatureInfo, output_dir: str = ".") -> str:
    """Save the best model and associated artifacts"""
    import os

    # Find best model
    best_model_name = min(results.keys(), key=lambda k: results[k]["rmse"])
    best_model = results[best_model_name]["model"]

    # Save model and preprocessing info
    joblib.dump(best_model, os.path.join(output_dir, "best_fuel_model.pkl"))
    joblib.dump(feature_info.feature_cols, os.path.join(output_dir, "feature_cols.pkl"))
    joblib.dump(feature_info.le_dict, os.path.join(output_dir, "label_encoders.pkl"))

    # Save scaler if used
    if feature_info.scaler is not None:
        joblib.dump(feature_info.scaler, os.path.join(output_dir, "feature_scaler.pkl"))

    print(f"Best model: {best_model_name}")
    print(f"Best RMSE: {results[best_model_name]['rmse']:.2f}")
    print(f"Model artifacts saved to {output_dir}")

    return best_model_name
