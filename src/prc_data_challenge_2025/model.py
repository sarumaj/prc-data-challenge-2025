# pyright: basic

from pathlib import Path
from typing import Any, Dict, NamedTuple, TypeAlias

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

from . import preprocessing


class FeatureInfo(NamedTuple):
    """Container for feature preparation results"""

    feature_cols: list[str]
    le_dict: Dict[str, LabelEncoder]
    scaler: StandardScaler | None
    X: pd.DataFrame
    y: pd.Series | None


class ModelResult(NamedTuple):
    """Container for model training results"""

    model_name: str
    model: Any
    rmse: float
    mae: float
    cv_rmse: float
    cv_std: float
    best_params: Dict[str, Any]
    feature_importances: np.ndarray | None


TrainingInfo: TypeAlias = Dict[str, ModelResult]


def prepare_features(df: pd.DataFrame, use_scaling: bool = True) -> FeatureInfo:
    """Prepare features for training"""

    X, y, le_dict, scaler, feature_cols = preprocessing.prepare_features_pipeline(
        df=df, use_scaling=use_scaling, fit_preprocessing=True
    )

    print(f"Selected {len(feature_cols)} features: {feature_cols}")
    print(f"Categorical features encoded: {list(le_dict.keys())}")

    return FeatureInfo(feature_cols, le_dict, scaler, X, y)


def train_models(X: pd.DataFrame, y: pd.Series | None) -> TrainingInfo:
    """Train multiple models and compare performance

    Args:
        X: Feature matrix
        y: Target variable

    Returns:
        TrainingInfo: Dictionary of model results keyed by model name
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "RandomForest": RandomForestRegressor(random_state=42, n_jobs=-1, criterion="friedman_mse"),
        "GradientBoosting": GradientBoostingRegressor(
            random_state=42,
            n_iter_no_change=10,
            criterion="friedman_mse",
            loss="squared_error",
        ),
        "XGBoost": xgb.XGBRegressor(
            random_state=42,
            n_jobs=-1,
            eval_metric="rmse",
        ),
    }

    param_grids = {
        "RandomForest": {
            "n_estimators": [50, 100],
            "max_depth": [10, 15],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        },
        "GradientBoosting": {
            "n_estimators": [50, 100],
            "max_depth": [5, 8],
            "learning_rate": [0.1],
        },
        "XGBoost": {
            "n_estimators": [50, 100],
            "max_depth": [5, 8],
            "learning_rate": [0.1],
        },
    }

    results: TrainingInfo = {}

    for name, model in tqdm(models.items(), desc="Training models", total=len(models)):
        grid = GridSearchCV(
            model,
            param_grids[name],
            cv=TimeSeriesSplit(n_splits=3),
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            verbose=2,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        # Predictions
        y_pred = best_model.predict(X_test)

        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error")

        results[name] = ModelResult(
            model_name=name,
            model=best_model,
            rmse=rmse,
            mae=mae,
            cv_rmse=-cv_scores.mean(),
            cv_std=cv_scores.std(),
            best_params=grid.best_params_,
            feature_importances=best_model.feature_importances_,
        )
        print(
            f"{name} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, "
            f"CV RMSE: {-cv_scores.mean():.2f}±{cv_scores.std():.2f}, "
            f"Best Params: {grid.best_params_}, ",
            end="",
        )

        feature_importance_dict = dict(zip(X.columns, best_model.feature_importances_))
        sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
        print(f"Top 5 Features: {dict(sorted_features[:5]) }")

    return results


def save_model_artifacts(results: TrainingInfo, feature_info: FeatureInfo, output_dir: Path) -> str:
    """Save the best model and associated artifacts

    Args:
        results: TrainingInfo containing model results
        feature_info: FeatureInfo containing feature preparation details
        output_dir: Directory to save model artifacts
    """

    # Find best model
    best_model_name = min(results.keys(), key=lambda k: results[k].rmse)
    best_model = results[best_model_name].model

    # Save model and preprocessing info
    joblib.dump(best_model, output_dir / "best_fuel_model.pkl")
    joblib.dump(feature_info.feature_cols, output_dir / "feature_cols.pkl")
    joblib.dump(feature_info.le_dict, output_dir / "label_encoders.pkl")

    # Save scaler if used
    if feature_info.scaler is not None:
        joblib.dump(feature_info.scaler, output_dir / "feature_scaler.pkl")

    print(f"Best model: {best_model_name}")
    print(f"Best RMSE: {results[best_model_name].rmse:.2f}")
    print(
        "Model artifacts saved to {paths}".format(
            paths=", ".join((str(p.relative_to(output_dir.parent)) for p in output_dir.glob("*.pkl")))
        )
    )

    return best_model_name
