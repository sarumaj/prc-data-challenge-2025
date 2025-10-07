# pyright: basic

from typing import Any, Dict, List

import pandas as pd
from tqdm import tqdm

from .source import AIRPORTS_FILE, FLIGHTLIST_TRAIN_FILE, FUEL_TRAIN_FILE, read_parquet
from .feature_extraction import (
    extract_flight_features,
    extract_segment_features,
    extract_trajectory_features,
    find_matching_flight,
    load_trajectory_data,
)


def extract_features_for_segment(
    flight_id: str,
    segment_start: pd.Timestamp,
    segment_end: pd.Timestamp,
    flightlist_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    idx: int | None = None,
    fuel_kg: float | None = None,
) -> Dict[str, Any]:
    """Extract all features for a single flight segment."""
    # Start with metadata
    features = {}
    if idx is not None:
        features["idx"] = idx
    if fuel_kg is not None:
        features["fuel_kg"] = fuel_kg

    # Extract segment features
    segment_features = extract_segment_features(segment_start, segment_end)
    features.update(segment_features)

    # Find matching flight
    flight_row = find_matching_flight(flight_id, segment_start, segment_end, flightlist_df)
    if flight_row is None:
        return features  # Return only segment features if no flight found

    # Extract flight features
    flight_features = extract_flight_features(flight_row, airports_df)
    features.update(flight_features)

    # Extract trajectory features
    trajectory_df = load_trajectory_data(flight_id)
    trajectory_features = extract_trajectory_features(trajectory_df, segment_start, segment_end)
    features.update(trajectory_features)

    return features


def create_features_from_dataframe(
    df: pd.DataFrame,
    flightlist_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    include_target: bool = True,
    desc: str = "Creating features",
) -> pd.DataFrame:
    """Create features from a DataFrame of flight segments."""
    features_list: List[Dict[str, Any]] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        flight_id = row["flight_id"]
        segment_start = pd.to_datetime(row["start"])
        segment_end = pd.to_datetime(row["end"])

        # Extract features
        features = extract_features_for_segment(
            flight_id=flight_id,
            segment_start=segment_start,
            segment_end=segment_end,
            flightlist_df=flightlist_df,
            airports_df=airports_df,
            idx=row.get("idx"),
            fuel_kg=row.get("fuel_kg") if include_target else None,
        )

        features_list.append(features)

    return pd.DataFrame(features_list)


def create_training_dataset() -> pd.DataFrame:
    """Create a feature dataset from training data."""
    # Load raw data
    fuel_train = read_parquet(FUEL_TRAIN_FILE)
    flightlist_train = read_parquet(FLIGHTLIST_TRAIN_FILE)
    airports = read_parquet(AIRPORTS_FILE)

    # Ensure datetime columns are properly typed
    fuel_train["start"] = pd.to_datetime(fuel_train["start"])
    fuel_train["end"] = pd.to_datetime(fuel_train["end"])
    flightlist_train["takeoff"] = pd.to_datetime(flightlist_train["takeoff"])
    flightlist_train["landed"] = pd.to_datetime(flightlist_train["landed"])

    return create_features_from_dataframe(
        df=fuel_train,
        flightlist_df=flightlist_train,
        airports_df=airports,
        include_target=True,
        desc="Creating training features",
    )


def create_prediction_dataset(
    submission_df: pd.DataFrame, flightlist_df: pd.DataFrame, airports_df: pd.DataFrame
) -> pd.DataFrame:
    """Create a feature dataset for prediction."""
    return create_features_from_dataframe(
        df=submission_df,
        flightlist_df=flightlist_df,
        airports_df=airports_df,
        include_target=False,
        desc="Creating prediction features",
    )
