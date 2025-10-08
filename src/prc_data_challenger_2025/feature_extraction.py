# pyright: basic

from typing import Any, Dict

import numpy as np
import pandas as pd

from . import source


def calculate_actual_flight_distance(latitude: pd.Series, longitude: pd.Series, altitude: pd.Series) -> float:
    """Calculate the actual flight distance from trajectory data.

    Args:
        latitude (pd.Series): Latitude points
        longitude (pd.Series): Longitude points
        altitude (pd.Series): Altitude points in feet

    Returns:
        float: Total flight distance in kilometers
    """
    # Convert lat/lon to radians
    lat = np.radians(latitude.to_numpy())
    lon = np.radians(longitude.to_numpy())
    alt = altitude.to_numpy()  # meters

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
    total_distance_km = dist3d.sum() / 1000  # convert to km

    return total_distance_km


def load_trajectory_data(flight_id: str) -> pd.DataFrame | None:
    """Load trajectory data for a specific flight"""
    return (
        source.read_parquet(source.TRAJECTORY_DATA_FILES[flight_id])
        if flight_id in source.TRAJECTORY_DATA_FILES
        else None
    )


def find_matching_flight(
    flight_id: str, segment_start: pd.Timestamp, segment_end: pd.Timestamp, flightlist_df: pd.DataFrame
) -> pd.Series | None:
    """Find the matching flight for a given flight_id and time segment."""
    flight_info = flightlist_df[flightlist_df["flight_id"] == flight_id]
    if flight_info.empty:
        return None

    # Check if there are multiple flights with the same ID
    if len(flight_info) > 1:
        # Try to find the flight that matches the time window
        matching_flights = flight_info[
            (flight_info["takeoff"] <= segment_end) & (flight_info["landed"] >= segment_start)
        ]

        if not matching_flights.empty:
            return matching_flights.iloc[0]
        else:
            # Fallback to closest flight by takeoff time
            takeoff_times = pd.to_datetime(flight_info["takeoff"])
            time_diffs = (takeoff_times - segment_start).abs()
            closest_idx = time_diffs.idxmin()
            return flight_info.loc[closest_idx]  # pyright: ignore[reportReturnType]

    return flight_info.iloc[0]


def extract_flight_features(flight_row: pd.Series, airports_df: pd.DataFrame) -> Dict[str, Any]:
    """Extract features from flight information and airport data."""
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
        distance_km = calculate_actual_flight_distance(
            pd.concat(
                [origin_info["latitude"], dest_info["latitude"]], ignore_index=True
            ),  # pyright: ignore[reportArgumentType]
            pd.concat(
                [origin_info["longitude"], dest_info["longitude"]], ignore_index=True
            ),  # pyright: ignore[reportArgumentType]
            pd.concat(
                [origin_info["elevation"], dest_info["elevation"]], ignore_index=True
            ),  # pyright: ignore[reportArgumentType]
        )
        if not np.isnan(distance_km):
            features["direct_distance_km"] = distance_km

    return features


def extract_trajectory_features(
    trajectory_df: pd.DataFrame | None, segment_start: pd.Timestamp, segment_end: pd.Timestamp
) -> Dict[str, Any]:
    """Extract features from trajectory data for a specific time segment."""
    if trajectory_df is None:
        return {}

    trajectory_df = trajectory_df.copy()

    # Ensure timestamp column is datetime
    trajectory_df["timestamp"] = pd.to_datetime(trajectory_df["timestamp"])

    # Filter data within the segment time range
    segment_trajectory = trajectory_df[
        (trajectory_df["timestamp"] >= segment_start) & (trajectory_df["timestamp"] <= segment_end)
    ]
    segment_trajectory = segment_trajectory.dropna(subset=["latitude", "longitude", "altitude"], ignore_index=True)

    if segment_trajectory.empty or len(segment_trajectory) < 2:
        return {}

    features = {
        "flight_duration": (
            segment_trajectory["timestamp"].max() - segment_trajectory["timestamp"].min()
        ).total_seconds()
    }
    distance_km = calculate_actual_flight_distance(
        segment_trajectory["latitude"], segment_trajectory["longitude"], segment_trajectory["altitude"]
    )
    if not np.isnan(distance_km):
        features["trajectory_distance_km"] = distance_km

    return features
