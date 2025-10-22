"""Feature extraction utilities for flight data analysis."""

# pyright: basic
import warnings
from typing import Any, Callable, Dict, List, NamedTuple

import numpy as np
import pandas as pd
from geopy.distance import Distance, great_circle
from openap import prop
from tqdm import tqdm

from . import config, icao_methodology

warnings.filterwarnings("ignore", category=RuntimeWarning, module="pandas", message="All-NaN slice encountered.*")


class DistanceFeatures(NamedTuple):
    """Container for distance calculation results"""

    actual_flight_distance: float
    altitude_change: float
    ground_distance: float
    average_altitude: float


def calculate_gcd(latitude: pd.Series, longitude: pd.Series, altitude: pd.Series) -> DistanceFeatures:
    """Calculate the actual flight distance from trajectory data.

    Args:
        latitude (pd.Series): Latitude points
        longitude (pd.Series): Longitude points
        altitude (pd.Series): Altitude points in feet

    Returns:
        DistanceFeatures: Calculated distance features
    """

    tmp_df = pd.DataFrame({"latitude": latitude, "longitude": longitude, "altitude": altitude})
    tmp_df = (
        tmp_df[
            tmp_df["latitude"].between(-90, 90, inclusive="both")
            & tmp_df["longitude"].between(-180, 180, inclusive="both")
        ]
        .dropna()
        .reset_index(drop=True)
    )
    latitude = tmp_df["latitude"]
    longitude = tmp_df["longitude"]
    altitude = tmp_df["altitude"]

    if len(latitude) < 2 or len(longitude) < 2 or len(altitude) < 2:
        return DistanceFeatures(
            actual_flight_distance=np.nan,
            altitude_change=np.nan,
            ground_distance=np.nan,
            average_altitude=np.nan,
        )

    total_ground_distance = sum(
        great_circle((latitude.iloc[i - 1], longitude.iloc[i - 1]), (latitude.iloc[i], longitude.iloc[i])).nautical
        for i in range(1, min(len(latitude), len(longitude)))
    )
    total_altitude_change = sum((abs(altitude.iloc[i] - altitude.iloc[i - 1]) for i in range(1, len(altitude))))

    return DistanceFeatures(
        actual_flight_distance=np.float64(
            icao_methodology.calculate_gcd_correction_factor(Distance(nautical=total_ground_distance))
            * total_ground_distance
        ),
        altitude_change=np.float64(total_altitude_change),
        ground_distance=np.float64(total_ground_distance),
        average_altitude=np.float64(altitude.mean()),
    )


def create_features_from_dataframe(
    df: pd.DataFrame,
    flightlist_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    conf: config.ModelConfig,
    trajectory_df_func: Callable[[str], pd.DataFrame | None] | None,
    outlier_validation_df: pd.DataFrame | None,
    include_target: bool = True,
    desc: str = "Creating features",
) -> pd.DataFrame:
    """Create features from a DataFrame of flight segments."""
    features_list: List[Dict[str, Any]] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        features = extract_features_for_segment(
            flight_id=row["flight_id"],
            segment_start=pd.to_datetime(row["start"]),
            segment_end=pd.to_datetime(row["end"]),
            flightlist_df=flightlist_df,
            airports_df=airports_df,
            trajectory_df=trajectory_df_func(row["flight_id"]) if trajectory_df_func else None,
            outlier_validation_df=outlier_validation_df,
            fuel_kg=row.get("fuel_kg") if include_target else None,
            conf=conf,
        )

        features_list.append(features)

    return pd.DataFrame(features_list)


def extract_features_for_segment(
    flight_id: str,
    segment_start: pd.Timestamp,
    segment_end: pd.Timestamp,
    flightlist_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    trajectory_df: pd.DataFrame | None,
    outlier_validation_df: pd.DataFrame | None,
    fuel_kg: float | None,
    conf: config.ModelConfig,
) -> Dict[str, Any]:
    """Extract all features for a single flight segment.

    Args:
        flight_id (str): Flight identifier
        segment_start (pd.Timestamp): Start time of the segment
        segment_end (pd.Timestamp): End time of the segment
        flightlist_df (pd.DataFrame): DataFrame containing flight information
        airports_df (pd.DataFrame): DataFrame containing airport information
        trajectory_df (pd.DataFrame | None): DataFrame containing trajectory data
        outlier_validation_df (pd.DataFrame | None): DataFrame for outlier validation (if available)
        fuel_kg (float | None): Fuel consumption for the segment (if available)
        conf (config.ModelConfig): Configuration for feature extraction

    Returns:
        Dict[str, Any]: Extracted features
    """
    # Start with metadata
    features: Dict[str, Any] = {"outlier": False}
    if fuel_kg is not None:
        features["fuel_kg"] = fuel_kg

    common_features = {"flight_duration": (segment_end - segment_start).total_seconds()}
    features.update(common_features)

    # Find matching flight
    flight_row = find_matching_flight(flight_id, segment_start, segment_end, flightlist_df)
    if flight_row is None:
        return features  # Return only segment features if no flight found

    # Extract flight features
    flight_features = extract_flight_features(flight_row, airports_df)
    features.update(flight_features)

    # Extract aircraft properties
    aircraft_features = extract_aircraft_properties(flight_row)
    features.update(aircraft_features)

    # Extract trajectory features
    trajectory_features = extract_trajectory_features(
        trajectory_df,
        segment_start,
        segment_end,
        conf.features.consider_acars_data,
    )
    features.update(trajectory_features)

    if (
        fuel_kg is not None
        and "segment_actual_flight_distance" in trajectory_features
        and trajectory_features["segment_actual_flight_distance"] > 0
    ):
        fuel_burn_ratio_per_nm = (
            fuel_kg / trajectory_features["segment_actual_flight_distance"]
            if trajectory_features["segment_actual_flight_distance"] > 0
            else np.inf
        )
        fuel_burn_ratio_per_second = fuel_kg / (
            features["flight_duration"] if features["flight_duration"] > 0 else np.inf
        )
        features["fuel_kg_per_nm"] = fuel_burn_ratio_per_nm
        features["fuel_kg_per_second"] = fuel_burn_ratio_per_second
        if conf.features.outlier_detection and outlier_validation_df is not None and "aircraft_type" in features:
            features["outlier"] = icao_methodology.is_outlier(
                aircraft_type=features["aircraft_type"],
                fuel_kg_per_nm=np.float64(fuel_burn_ratio_per_nm),
                validation_df=outlier_validation_df,
                threshold=conf.features.outlier_threshold,
            )

    if not conf.features.use_flight_features:
        for key in flight_features:
            features.pop(key, None)
            if key in common_features:
                features.update({key: common_features[key]})
            if key in aircraft_features and conf.features.use_aircraft_features:
                features.update({key: aircraft_features[key]})
            if key in trajectory_features:
                features.update({key: trajectory_features[key]})

    if not conf.features.use_aircraft_features:
        for key in aircraft_features:
            features.pop(key, None)
            if key in common_features:
                features.update({key: common_features[key]})
            if key in flight_features and conf.features.use_flight_features:
                features.update({key: flight_features[key]})
            if key in trajectory_features:
                features.update({key: trajectory_features[key]})

    return features


def extract_flight_features(flight_row: pd.Series, airports_df: pd.DataFrame) -> Dict[str, Any]:
    """Extract features from flight information and airport data.

    Args:
        flight_row (pd.Series): A row from the flightlist DataFrame
        airports_df (pd.DataFrame): DataFrame containing airport information

    Returns:
        Dict[str, Any]: Extracted flight features
    """
    features: Dict[str, Any] = {}

    # Basic flight info
    features["aircraft_type"] = flight_row["aircraft_type"]
    features["flight_duration"] = (
        pd.to_datetime(flight_row["landed"]) - pd.to_datetime(flight_row["takeoff"])
    ).total_seconds()

    # Airport information
    origin_info = airports_df[airports_df["icao"] == flight_row["origin_icao"]]
    dest_info = airports_df[airports_df["icao"] == flight_row["destination_icao"]]

    if not origin_info.empty and not dest_info.empty:
        features["origin"] = flight_row["origin_icao"]
        features["destination"] = flight_row["destination_icao"]
        distance_features = calculate_gcd(
            pd.Series([origin_info.iloc[0]["latitude"], dest_info.iloc[0]["latitude"]]),
            pd.Series([origin_info.iloc[0]["longitude"], dest_info.iloc[0]["longitude"]]),
            pd.Series([origin_info.iloc[0]["elevation"], dest_info.iloc[0]["elevation"]]),
        )
        features["total_distance"] = distance_features.actual_flight_distance
        features["total_elevation_change"] = distance_features.altitude_change
        features["total_ground_distance"] = distance_features.ground_distance

    return features


def extract_aircraft_properties(flight_row: pd.Series) -> Dict[str, Any]:
    """Add aircraft properties to the features dictionary.

    Args:
        flight_row (pd.Series): A row from the flightlist DataFrame

    Returns:
        Dict[str, Any]: Extracted aircraft properties
    """
    features: Dict[str, Any] = {}

    properties = prop.aircraft(ac=flight_row["aircraft_type"], use_synonym=True)
    if properties is None or not isinstance(properties, dict):
        return features

    features["maximum_takeoff_weight_kg"] = properties.get("mtow", np.nan)
    features["operating_empty_weight_kg"] = properties.get("oew", np.nan)
    features["maximum_landing_weight_kg"] = properties.get("mlw", np.nan)
    features["maximum_fuel_capacity_kg"] = properties.get("mfc", np.nan) * 0.8025  # L to kg conversion

    return features


def extract_trajectory_features(
    trajectory_df: pd.DataFrame | None,
    segment_start: pd.Timestamp,
    segment_end: pd.Timestamp,
    consider_acars_data: bool,
) -> Dict[str, Any]:
    """Extract features from trajectory data for a specific time segment.

    Args:
        trajectory_df (pd.DataFrame | None): DataFrame containing trajectory data
        segment_start (pd.Timestamp): Start time of the segment
        segment_end (pd.Timestamp): End time of the segment

    Returns:
        Dict[str, Any]: Extracted trajectory features
    """

    if trajectory_df is None or trajectory_df.empty:
        return {}

    trajectory_df = trajectory_df.copy()

    # Remove ACARS data if present due to its poor reliability
    if not consider_acars_data and "source" in trajectory_df.columns:
        trajectory_df.drop(index=trajectory_df[trajectory_df["source"] == "acars"].index, inplace=True)

    if not isinstance(trajectory_df.index, pd.DatetimeIndex):
        if "timestamp" in trajectory_df.columns:
            trajectory_df["timestamp"] = pd.to_datetime(trajectory_df["timestamp"])
            trajectory_df = trajectory_df.sort_values("timestamp").drop_duplicates("timestamp", keep="first")
            trajectory_df = trajectory_df.set_index("timestamp", drop=True)
        else:
            return {}

    idx_tz = trajectory_df.index.tz  # pyright: ignore[reportAttributeAccessIssue]
    if idx_tz is not None:
        segment_start = segment_start.tz_convert(idx_tz) if segment_start.tzinfo else segment_start.tz_localize(idx_tz)
        segment_end = segment_end.tz_convert(idx_tz) if segment_end.tzinfo else segment_end.tz_localize(idx_tz)
    else:
        segment_start = segment_start.tz_localize(None)
        segment_end = segment_end.tz_localize(None)

    # Construct a time index that includes segment boundaries
    all_times_index = trajectory_df.index.union(pd.DatetimeIndex([segment_start, segment_end]))
    segment_trajectory = trajectory_df.reindex(all_times_index).sort_index()

    # Interpolate numeric columns (latitude, longitude, altitude)
    segment_trajectory[["latitude", "longitude", "altitude"]] = segment_trajectory[
        ["latitude", "longitude", "altitude"]
    ].interpolate(method="time")

    # Select only the segment range
    segment_trajectory = segment_trajectory.loc[segment_start:segment_end].reset_index(names="timestamp")
    if segment_trajectory.empty:
        return {}

    features = {
        "aircraft_type": trajectory_df["typecode"].mode()[0],
        "flight_duration": (
            segment_trajectory["timestamp"].max() - segment_trajectory["timestamp"].min()
        ).total_seconds(),
    }
    distance_features = calculate_gcd(
        segment_trajectory["latitude"], segment_trajectory["longitude"], segment_trajectory["altitude"]
    )
    features["segment_average_altitude"] = distance_features.average_altitude
    features["segment_ground_distance"] = distance_features.ground_distance
    features["segment_altitude_change"] = distance_features.altitude_change
    features["segment_actual_flight_distance"] = distance_features.actual_flight_distance
    return features


def find_matching_flight(
    flight_id: str, segment_start: pd.Timestamp, segment_end: pd.Timestamp, flightlist_df: pd.DataFrame
) -> pd.Series | None:
    """Find the matching flight for a given flight_id and time segment.

    Args:
        flight_id (str): Flight identifier
        segment_start (pd.Timestamp): Start time of the segment
        segment_end (pd.Timestamp): End time of the segment
        flightlist_df (pd.DataFrame): DataFrame containing flight information

    Returns:
        pd.Series | None: Matching flight row or None if not found
    """
    flight_info = flightlist_df[flightlist_df["flight_id"] == flight_id]
    if flight_info.empty:
        return None

    # Check if there are multiple flights with the same ID
    if len(flight_info) > 1:
        # Try to find the flight that matches the time window
        matching_flights = flight_info[
            (flight_info["takeoff"].dt.round("min", nonexistent="shift_backward") <= segment_end.round("min"))
            & (flight_info["landed"].dt.round("min", nonexistent="shift_forward") >= segment_start.round("min"))
        ]

        if not matching_flights.empty:
            return matching_flights.iloc[0]

        # Fallback to closest flight by takeoff time
        return flight_info.loc[
            (pd.to_datetime(flight_info["takeoff"]) - segment_start).abs().idxmin()
        ]  # pyright: ignore[reportReturnType]

    return flight_info.iloc[0]
