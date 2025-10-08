# pyright: basic

from enum import Enum
from typing import Any, Dict

import numpy as np
import pandas as pd

from .source import TRAJECTORY_DATA_FILES, read_parquet


class FlightPhase(Enum):
    """Enum representing different flight phases."""

    CLIMB = "climb"
    DESCENT = "descent"
    TAXI = "taxi"
    CRUISE = "cruise"

    @classmethod
    def estimate(cls, altitude_change: float, avg_altitude: float) -> "FlightPhase":
        """Estimate flight phase based on altitude change and average altitude."""
        if avg_altitude < 10000:
            if altitude_change > 100:
                return cls.CLIMB
            if altitude_change < -100:
                return cls.DESCENT
            return cls.TAXI
        return cls.CRUISE


def load_trajectory_data(flight_id: str) -> pd.DataFrame | None:
    """Load trajectory data for a specific flight"""
    return read_parquet(TRAJECTORY_DATA_FILES[flight_id]) if flight_id in TRAJECTORY_DATA_FILES else None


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


def extract_segment_features(
    segment_start: pd.Timestamp,
    segment_end: pd.Timestamp,
) -> Dict[str, Any]:
    """Extract time-based features from flight segment."""
    features = {}

    # Segment features
    segment_time_delta = segment_end - segment_start
    features["segment_duration"] = segment_time_delta.total_seconds() / 60  # minutes
    features["segment_start_hour"] = segment_start.hour
    features["segment_start_day_of_week"] = segment_start.dayofweek
    features["segment_start_month"] = segment_start.month

    return features


def extract_flight_features(flight_row: pd.Series, airports_df: pd.DataFrame) -> Dict[str, Any]:
    """Extract features from flight information and airport data."""
    features: Dict[str, Any] = {}

    # Basic flight info
    features["aircraft_type"] = flight_row["aircraft_type"]
    features["flight_duration"] = pd.Timedelta(flight_row["landed"] - flight_row["takeoff"]).total_seconds() / 3600

    # Airport information
    origin_info = airports_df[airports_df["icao"] == flight_row["origin_icao"]]
    dest_info = airports_df[airports_df["icao"] == flight_row["destination_icao"]]

    if not origin_info.empty and not dest_info.empty:
        # Calculate haversine distance
        lat1, lon1 = np.radians(origin_info.iloc[0]["latitude"]), np.radians(origin_info.iloc[0]["longitude"])
        lat2, lon2 = np.radians(dest_info.iloc[0]["latitude"]), np.radians(dest_info.iloc[0]["longitude"])

        delta_lat = lat2 - lat1
        delta_lon = lon2 - lon1
        squared_half_chord_length = (
            np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
        )
        features["distance_km"] = 2 * 6371 * np.arcsin(np.sqrt(squared_half_chord_length))

        # Elevation features
        features["elevation_diff"] = dest_info.iloc[0]["elevation"] - origin_info.iloc[0]["elevation"]
        features["origin_elevation"] = origin_info.iloc[0]["elevation"]
        features["dest_elevation"] = dest_info.iloc[0]["elevation"]

    # Time features
    takeoff_time = pd.to_datetime(flight_row["takeoff"])
    features["hour_of_day"] = takeoff_time.hour
    features["day_of_week"] = takeoff_time.dayofweek
    features["month"] = takeoff_time.month

    return features


def extract_trajectory_features(
    trajectory_df: pd.DataFrame | None, segment_start: pd.Timestamp, segment_end: pd.Timestamp
) -> Dict[str, Any]:
    """Extract features from trajectory data for a specific time segment."""
    if trajectory_df is None:
        return {}

    # Ensure timestamp column is datetime
    trajectory_df = trajectory_df.copy()
    trajectory_df["timestamp"] = pd.to_datetime(trajectory_df["timestamp"])

    # Filter data within the segment time range
    segment_trajectory = trajectory_df[
        (trajectory_df["timestamp"] >= segment_start) & (trajectory_df["timestamp"] <= segment_end)
    ]

    if segment_trajectory.empty:
        return {}

    features: Dict[str, Any] = {}

    # Altitude features
    features["avg_altitude"] = segment_trajectory["altitude"].mean()
    features["max_altitude"] = segment_trajectory["altitude"].max()
    features["min_altitude"] = segment_trajectory["altitude"].min()
    features["altitude_change"] = segment_trajectory["altitude"].iloc[-1] - segment_trajectory["altitude"].iloc[0]
    features["altitude_std"] = segment_trajectory["altitude"].std()

    # Speed features
    features["avg_groundspeed"] = segment_trajectory["groundspeed"].mean()
    features["max_groundspeed"] = segment_trajectory["groundspeed"].max()
    features["groundspeed_std"] = segment_trajectory["groundspeed"].std()

    # Vertical rate features
    features["avg_vertical_rate"] = segment_trajectory["vertical_rate"].mean()
    features["max_climb_rate"] = segment_trajectory["vertical_rate"].max()
    features["max_descent_rate"] = segment_trajectory["vertical_rate"].min()

    # Flight phase detection
    features["flight_phase"] = FlightPhase.estimate(features["altitude_change"], features["avg_altitude"]).value

    # ACARS features (if available)
    acars_data = segment_trajectory[segment_trajectory["source"] == "acars"]
    if not acars_data.empty:
        features["avg_mach"] = acars_data["mach"].mean()
        features["avg_tas"] = acars_data["TAS"].mean()
        features["avg_cas"] = acars_data["CAS"].mean()

    return features
