# pyright: basic

from typing import Any, Callable, Dict, List, NamedTuple

import numpy as np
import pandas as pd
from tqdm import tqdm


class DistanceFeatures(NamedTuple):
    """Container for distance-related features"""

    ground_distance: np.float64
    altitude_change: np.float64
    actual_flight_distance: np.float64


def calculate_actual_flight_distance(
    latitude: pd.Series, longitude: pd.Series, altitude: pd.Series
) -> DistanceFeatures:
    """Calculate the actual flight distance from trajectory data.

    Args:
        latitude (pd.Series): Latitude points
        longitude (pd.Series): Longitude points
        altitude (pd.Series): Altitude points in feet

    Returns:
        DistanceFeatures: Named tuple with ground distance, altitude change, and actual flight distance
    """
    # Convert lat/lon to radians
    lat = np.radians(latitude.to_numpy())
    lon = np.radians(longitude.to_numpy())
    alt = altitude.to_numpy()  # feet

    # Earth radius in meters
    R = 6371000

    # Compute 3D distances between consecutive points
    d_lat = lat[1:] - lat[:-1]
    d_lon = lon[1:] - lon[:-1]
    d_alt = (alt[1:] - alt[:-1]) * 0.3048  # convert feet to meters

    a = np.sin(d_lat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(d_lon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    ground_dist = R * c  # meters

    # 3D distance: sqrt(ground_dist^2 + d_alt^2)
    dist3d = np.sqrt(ground_dist**2 + d_alt**2)
    total_distance = dist3d.sum(dtype=np.float64)

    return DistanceFeatures(
        ground_distance=ground_dist.sum(dtype=np.float64),
        altitude_change=d_alt.sum(dtype=np.float64),
        actual_flight_distance=total_distance,
    )


def create_features_from_dataframe(
    df: pd.DataFrame,
    flightlist_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    trajectory_df_func: Callable[[str], pd.DataFrame | None] | None,
    include_target: bool = True,
    desc: str = "Creating features",
) -> pd.DataFrame:
    """Create features from a DataFrame of flight segments."""
    features_list: List[Dict[str, Any]] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        # Extract features
        features = extract_features_for_segment(
            flight_id=row["flight_id"],
            segment_start=pd.to_datetime(row["start"]),
            segment_end=pd.to_datetime(row["end"]),
            flightlist_df=flightlist_df,
            airports_df=airports_df,
            trajectory_df=trajectory_df_func(row["flight_id"]) if trajectory_df_func else None,
            fuel_kg=row.get("fuel_kg") if include_target else None,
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
    fuel_kg: float | None = None,
) -> Dict[str, Any]:
    """Extract all features for a single flight segment.

    Args:
        flight_id (str): Flight identifier
        segment_start (pd.Timestamp): Start time of the segment
        segment_end (pd.Timestamp): End time of the segment
        flightlist_df (pd.DataFrame): DataFrame containing flight information
        airports_df (pd.DataFrame): DataFrame containing airport information
        trajectory_df (pd.DataFrame | None): DataFrame containing trajectory data
        fuel_kg (float | None): Fuel consumption for the segment (if available)

    Returns:
        Dict[str, Any]: Extracted features
    """
    # Start with metadata
    features = {}
    if fuel_kg is not None:
        features["fuel_kg"] = fuel_kg

    features["flight_duration"] = (segment_end - segment_start).total_seconds()

    # Find matching flight
    flight_row = find_matching_flight(flight_id, segment_start, segment_end, flightlist_df)
    if flight_row is None:
        return features  # Return only segment features if no flight found

    # Extract flight features
    flight_features = extract_flight_features(flight_row, airports_df)
    features.update(flight_features)

    # Extract trajectory features
    trajectory_features = extract_trajectory_features(trajectory_df, segment_start, segment_end)
    features.update(trajectory_features)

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
        distance_features = calculate_actual_flight_distance(
            pd.Series([origin_info.iloc[0]["latitude"], dest_info.iloc[0]["latitude"]]),
            pd.Series([origin_info.iloc[0]["longitude"], dest_info.iloc[0]["longitude"]]),
            pd.Series([origin_info.iloc[0]["elevation"], dest_info.iloc[0]["elevation"]]),
        )
        features["total_distance"] = distance_features.actual_flight_distance
        features["total_elevation_change"] = distance_features.altitude_change
        features["total_ground_distance"] = distance_features.ground_distance

    return features


def extract_trajectory_features(
    trajectory_df: pd.DataFrame | None, segment_start: pd.Timestamp, segment_end: pd.Timestamp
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

    # Filter data within the segment time range
    # segment_trajectory = trajectory_df[
    #    (trajectory_df["timestamp"].dt.round("min", nonexistent="shift_forward") >= segment_start.round("min"))
    #    & (trajectory_df["timestamp"].dt.round("min", nonexistent="shift_backward") <= segment_end.round("min"))
    # ]
    # segment_trajectory = segment_trajectory.dropna(subset=["latitude", "longitude", "altitude"], ignore_index=True)

    if segment_trajectory.empty:
        return {}

    features = {
        "flight_duration": (
            segment_trajectory["timestamp"].max() - segment_trajectory["timestamp"].min()
        ).total_seconds()
    }
    distance_features = calculate_actual_flight_distance(
        segment_trajectory["latitude"], segment_trajectory["longitude"], segment_trajectory["altitude"]
    )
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
