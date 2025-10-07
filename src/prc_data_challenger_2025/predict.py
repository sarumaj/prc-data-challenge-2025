# pyright: basic

from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from .source import AIRPORTS_FILE, DATA_DIR, FLIGHTLIST_RANK_FILE, FUEL_RANK_SUBMISSION_FILE, read_parquet
from .dataset import create_prediction_dataset
from .preprocessing import prepare_features_pipeline


def generate_predictions(submission_version: int = 1) -> str:
    """Generate predictions for submission

    Args:
        submission_version: Version number for the submission file

    Returns:
        Path to the generated submission file
    """
    print("Loading submission data...")
    # Load submission template and related data
    submission_df = read_parquet(FUEL_RANK_SUBMISSION_FILE)
    flightlist_rank = read_parquet(FLIGHTLIST_RANK_FILE)
    airports = read_parquet(AIRPORTS_FILE)

    # Ensure datetime columns are properly typed
    flightlist_rank["takeoff"] = pd.to_datetime(flightlist_rank["takeoff"])
    flightlist_rank["landed"] = pd.to_datetime(flightlist_rank["landed"])

    print("Loading trained model and artifacts...")
    # Load trained model and preprocessing info
    try:
        model = joblib.load(DATA_DIR / "best_fuel_model.pkl")
        feature_cols = joblib.load(DATA_DIR / "feature_cols.pkl")
        le_dict = joblib.load(DATA_DIR / "label_encoders.pkl")

        # Try to load scaler (might not exist if scaling wasn't used)
        try:
            scaler = joblib.load(DATA_DIR / "feature_scaler.pkl")
            print("Loaded feature scaler")
            use_scaling = True
        except FileNotFoundError:
            scaler = None
            use_scaling = False
            print("No feature scaler found - assuming no scaling was used")

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Model artifacts not found. Please train the model first. Error: {e}")

    print("Creating features for submission data...")
    # Create features using the same pipeline as training
    submission_features = create_prediction_dataset(
        submission_df,
        flightlist_df=flightlist_rank,
        airports_df=airports,
    )

    print(f"Created features for {len(submission_features)} records")
    print(f"Feature columns in submission: {submission_features.columns.tolist()}")

    print("Applying preprocessing...")
    # Apply same preprocessing as training using shared pipeline
    X_submission, _, _, _, _ = prepare_features_pipeline(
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

    print("Creating submission file...")
    # Create submission file
    result_df = submission_df.copy()

    # Map predictions back to original indices
    if len(submission_features) > 0:
        prediction_map = dict(zip(submission_features["idx"], predictions))
        result_df["fuel_kg"] = result_df["idx"].map(prediction_map).fillna(0)
    else:
        print("Warning: No features were created. Setting all predictions to 0.")
        result_df["fuel_kg"] = 0

    # Ensure non-negative predictions
    result_df["fuel_kg"] = np.maximum(result_df["fuel_kg"], 0)

    # Save submission
    submission_file = DATA_DIR / f"submission_v{submission_version}.parquet"
    result_df.to_parquet(submission_file, index=False)

    print(f"Predictions generated!")
    print(f"Average fuel prediction: {result_df['fuel_kg'].mean():.2f} kg")
    print(f"Min fuel prediction: {result_df['fuel_kg'].min():.2f} kg")
    print(f"Max fuel prediction: {result_df['fuel_kg'].max():.2f} kg")
    print(f"Submission saved as {submission_file}")

    return str(submission_file)


if __name__ == "__main__":
    generate_predictions()
