"""Functions for generating predictions for submission."""

# pyright: basic

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd

from . import config, feature_extraction, preprocessing


def generate_predictions(
    eval_df: pd.DataFrame,
    flightlist_eval_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    trajectory_df_func: Callable[[str], pd.DataFrame | None],
    conf: config.ModelConfig,
) -> Path:
    """Generate predictions for submission

    Args:
        eval_df (pd.DataFrame): Evaluation dataframe with flight info
        flightlist_eval_df (pd.DataFrame): Flight list dataframe for evaluation
        airports_df (pd.DataFrame): Airports dataframe
        trajectory_df_func (Callable[[str], pd.DataFrame | None]): Function to get trajectory data
        submission_version (int): Version number for the submission file

    Returns:
        Path to the generated submission file
    """
    conf.io.submission_dir.mkdir(parents=True, exist_ok=True)
    model_dir = conf.io.submission_dir / f"model_v{conf.io.model_version}"

    # Load trained model and preprocessing info
    model = joblib.load(model_dir / "best_fuel_model.pkl")
    feature_cols = joblib.load(model_dir / "feature_cols.pkl")
    le_dict = joblib.load(model_dir / "label_encoders.pkl")

    # Try to load scaler (might not exist if scaling wasn't used)
    try:
        scaler = joblib.load(model_dir / "feature_scaler.pkl")
        use_scaling = True
    except FileNotFoundError:
        if conf.features.use_scaling:
            raise

        scaler = None
        use_scaling = False
        print("No feature scaler found - assuming no scaling was used")

    print("Creating features for submission data...")
    # Create features using the same pipeline as training
    submission_features = feature_extraction.create_features_from_dataframe(
        eval_df,
        flightlist_df=flightlist_eval_df,
        airports_df=airports_df,
        trajectory_df_func=trajectory_df_func,
        outlier_validation_df=None,
        include_target=False,
        desc="Creating submission features",
        conf=conf,
    )

    print(f"Created features for {len(submission_features)} records")
    print(f"Feature columns in submission: {submission_features.columns.tolist()}")

    print("Applying preprocessing...")
    # Apply same preprocessing as training using shared pipeline
    X_submission, _, _, _, _ = preprocessing.prepare_features_pipeline(
        df=submission_features,
        le_dict=le_dict,
        scaler=scaler,
        feature_cols=feature_cols,
        use_scaling=use_scaling,
        fit_preprocessing=False,  # Don't fit, just transform
    )

    print(f"Final feature matrix shape: {X_submission.shape}")
    print(f"Expected features: {len(feature_cols)}")

    print("Generating predictions...")
    # Generate predictions
    predictions = model.predict(X_submission)

    # Try to load minimum positive target value if available
    target_min_positive = None
    try:
        target_min_positive = joblib.load(model_dir / "target_min_positive.pkl")
        print(f"Loaded minimum positive target value: {target_min_positive}")
    except Exception as e:
        print(f"Failed to  minimum positive target value: {e}")

    # Load target transform metadata (if any) and inverse-transform predictions
    target_transform = "none"
    try:
        target_transform = joblib.load(model_dir / "target_transform.pkl")
        print(f"Loaded target transform metadata: {target_transform}")
    except Exception as e:
        print(f"Failed to load target transform metadata: {e}")

    # If model was trained on transformed target, inverse-transform predictions
    if target_transform == "log1p":
        try:
            predictions = np.expm1(predictions)
        except Exception as e:
            print(f"Failed to inverse-transform predictions: {e}")

    print("Creating submission file...")
    # Create submission file
    result_df = eval_df.copy()

    # Map predictions back to original indices
    if len(submission_features) > 0:
        prediction_map = dict(zip(submission_features.index, predictions))
        result_df["fuel_kg"] = result_df.index.map(prediction_map).fillna(predictions.mean())
    else:
        print("Warning: No features were created. Setting all predictions to 0.")
        result_df["fuel_kg"] = 0

    if target_min_positive is not None:
        result_df["fuel_kg"] = np.maximum(result_df["fuel_kg"], target_min_positive)

    # Save submission
    if conf.io.save_predictions:
        submission_file = conf.io.submission_dir / f"zestful-volcano_v{conf.io.model_version}.parquet"
        result_df.to_parquet(submission_file, index=False)

        print(f"Predictions generated!")
        print(f"Average fuel prediction: {result_df['fuel_kg'].mean():.2f} kg")
        print(f"Min fuel prediction: {result_df['fuel_kg'].min():.2f} kg")
        print(f"Max fuel prediction: {result_df['fuel_kg'].max():.2f} kg")
        print(f"Submission saved as {submission_file.relative_to(conf.io.submission_dir.parent)}")

    return submission_file
