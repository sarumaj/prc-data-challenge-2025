# pyright: basic
from __future__ import annotations

import contextlib
import warnings
from typing import Any, Dict, Generator, List, NamedTuple, Tuple

import airportsdata
import numpy as np
import pandas as pd
from geopy import Point
from geopy.distance import geodesic
from openap.fuel import FuelFlow
from openap.gen import FlightGenerator
from openap.mass import from_range
from openap.prop import available_aircraft
from tqdm import tqdm

from . import config

warnings.filterwarnings("ignore", category=UserWarning, module="openap", message=".*: using synonym .* for .*")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="openap", message="(overflow|invalid value) .*")


class DataBlob(NamedTuple):
    """Container for generated flight data."""

    trajectory_df: pd.DataFrame
    flight_record: pd.Series[Any]
    fuel_df: pd.DataFrame


class DataMaker:
    """Class to generate synthetic flight data for testing purposes."""

    def __init__(self, conf: config.ModelConfig):
        """Initialize DataMaker with random seed and airport data.

        Args:
            random_seed: Seed for random number generator.
        """
        self.conf = conf
        self.training_state = self.conf.training.random_state
        self.airport_info: Dict[str, airportsdata.Airport] = {
            k.strip("_").upper(): v for k, v in airportsdata.load().items()
        }
        self.available_aircraft = np.array(list({ac for ac in available_aircraft(use_synonym=True)}))

    def generate_data(self) -> Generator[DataBlob, None, None]:
        """Generate synthetic flight data for a specified number of flights.

        Args:
            num_flights: Number of synthetic flights to generate.

        Yields:
            DataBlob containing trajectory DataFrame, flight record Series, and fuel DataFrame.
        """
        for flight_idx in tqdm(
            range(self.conf.selection.aircraft_performance_records),
            desc="Generating synthetic flight data",
            total=self.conf.selection.aircraft_performance_records,
        ):
            self.training_state += flight_idx
            with self._temp_seed():
                ac_type = np.random.choice(self.available_aircraft, None)
                source_airport, target_airport = self._select_airports()
                trajectory_df = self._generate_flight_trajectory(
                    aircraft_type=ac_type,
                    source_airport=source_airport,
                    target_airport=target_airport,
                )
                record = self._convert_to_flight_record(trajectory_df)
                fuel_df = self._generate_fuel_data(trajectory_df)
                yield DataBlob(trajectory_df, record, fuel_df)

    def _convert_to_flight_record(self, trajectory_df: pd.DataFrame) -> pd.Series:
        """Convert a DataFrame to a flight record Series with attributes.

        Args:
            trajectory_df: DataFrame containing flight data.

        Returns:
            Series containing flight record information.
        """
        return pd.Series(
            {
                "flight_date": trajectory_df["timestamp"].dt.date.iloc[0],
                "aircraft_type": trajectory_df["typecode"].mode()[0],
                "takeoff": trajectory_df["timestamp"].min(),
                "landed": trajectory_df["timestamp"].max(),
                "origin_icao": trajectory_df.attrs["source_airport"],
                "origin_name": (
                    self.airport_info.get(trajectory_df.attrs.get("source_airport", "none").strip("_").upper()) or {}
                ).get("name"),
                "destination_icao": trajectory_df.attrs["target_airport"],
                "destination_name": (
                    self.airport_info.get(trajectory_df.attrs.get("target_airport", "none").strip("_").upper()) or {}
                ).get("name"),
                "flight_id": trajectory_df.attrs["flight_id"],
            }
        )

    def _interpolate_trajectory(
        self,
        source_point: Point,
        target_point: Point,
        distances: np.ndarray,
        total_distance: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Interpolate realistic trajectory points between source and destination using geopy great circle.

        Args:
            source_point: Source point (latitude, longitude).
            target_point: Target point (latitude, longitude).
            distances: Array of distances along the path to interpolate points for (in meters).
            total_distance: Total distance between source and target points (in meters).

        Returns:
            Tuple of (latitudes, longitudes) arrays.
        """

        # Calculate bearing using numpy (initial bearing from source to target)
        lat1, lon1 = np.radians(source_point.latitude), np.radians(source_point.longitude)
        lat2, lon2 = np.radians(target_point.latitude), np.radians(target_point.longitude)

        dlon = lon2 - lon1
        bearing_rad = np.arctan2(
            np.sin(dlon) * np.cos(lat2),
            np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon),
        )
        bearing = np.degrees(bearing_rad)

        points: List[Point] = []
        for dist in distances:
            if dist <= 0:
                # Starting point
                points.append(source_point)
            elif dist >= total_distance:
                # End point
                points.append(target_point)
            else:
                # Find point along the great circle path at the given distance
                intermediate_point = geodesic(meters=dist).destination(source_point, bearing)
                points.append(intermediate_point)

        return np.array([p.latitude for p in points]), np.array([p.longitude for p in points])

    def _generate_flight_trajectory(
        self,
        aircraft_type: str,
        source_airport: pd.Series,
        target_airport: pd.Series,
    ) -> pd.DataFrame:
        """Generate synthetic flight data for testing purposes.

        Args:
            aircraft_type: Type of aircraft for the synthetic data.
            source_airport: Series containing source airport information.
            target_airport: Series containing target airport information.

        Returns:
            DataFrame containing synthetic flight data.
        """
        with self._temp_seed():
            gen = FlightGenerator(ac=aircraft_type, random_seed=self.training_state, use_synonym=True)
            gen.enable_noise()
            flight_df = gen.complete(dt=1, random=True)

            total_distance = geodesic(
                (source_airport["lat"], source_airport["lon"]),
                (target_airport["lat"], target_airport["lon"]),
            )

            flight_id = f"gen{np.random.randint(1000000, 9999999)}"
            current_timestamp = pd.Timestamp.utcnow()

            timestamps = [
                current_timestamp + pd.Timedelta(milliseconds=(i + 1) * np.random.normal(500, 100))
                for i in range(len(flight_df))
            ]

            flight_distances = np.array(flight_df["s"].tolist())
            flight_distances = np.cumsum(np.abs(np.diff(np.concatenate([[0], flight_distances]))))
            max_flight_distance = np.max(flight_distances)
            if max_flight_distance > 0:
                scaled_distances = (flight_distances / max_flight_distance) * total_distance.meters
            else:
                scaled_distances = np.linspace(0, total_distance.meters, len(flight_df))

            latitudes, longitudes = self._interpolate_trajectory(
                Point(source_airport["lat"], source_airport["lon"]),
                Point(target_airport["lat"], target_airport["lon"]),
                scaled_distances,
                total_distance.meters,
            )

            standard_df = pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "flight_id": [flight_id] * len(flight_df),
                    "typecode": [aircraft_type] * len(flight_df),
                    "latitude": latitudes,
                    "longitude": longitudes,
                    "altitude": np.array(flight_df["altitude"].tolist()),
                    "groundspeed": np.array(flight_df["groundspeed"].tolist()),
                    "track": np.full(len(flight_df), np.nan),
                    "vertical_rate": np.array(flight_df["vertical_rate"].tolist()),
                    "mach": np.full(len(flight_df), np.nan),
                    "TAS": np.full(len(flight_df), np.nan),
                    "CAS": np.full(len(flight_df), np.nan),
                    "source": ["openap"] * len(flight_df),
                }
            )
            standard_df.attrs["flight_id"] = flight_id
            standard_df.attrs["source_airport"] = source_airport["icao"]
            standard_df.attrs["target_airport"] = target_airport["icao"]

            return standard_df

    def _generate_fuel_data(self, trajectory_df: pd.DataFrame) -> pd.DataFrame:
        """Generate fuel consumption data for flight trajectory segments.

        Args:
            trajectory_df: DataFrame containing flight trajectory data with columns:
                           timestamp, typecode, altitude, groundspeed, vertical_rate, etc.

        Returns:
            DataFrame with columns: idx, flight_id, start, end, fuel_kg
            where start and end are timestamps that can span multiple samples.
        """
        if len(trajectory_df) <= 1:
            return pd.DataFrame(columns=["idx", "flight_id", "start", "end", "fuel_kg"])

        with self._temp_seed():
            aircraft_type = trajectory_df["typecode"].iloc[0]
            flight_id = trajectory_df["flight_id"].iloc[0]

            fuel_flow = FuelFlow(ac=aircraft_type, use_synonym=True)

            total_distance = geodesic(
                (trajectory_df["latitude"].iloc[0], trajectory_df["longitude"].iloc[0]),
                (trajectory_df["latitude"].iloc[-1], trajectory_df["longitude"].iloc[-1]),
            ).nautical

            estimated_take_off_mass = from_range(aircraft_type, total_distance, use_synonym=True)
            estimated_mass = estimated_take_off_mass

            segment_size = np.random.randint(30, 60)  # 30 to 60 samples per segment
            fuel_segments = []

            for i in range(0, len(trajectory_df), segment_size):
                end_idx = min(i + segment_size, len(trajectory_df))
                segment_df = trajectory_df.iloc[i:end_idx]
                if len(segment_df) <= 1:
                    continue

                start_time = segment_df["timestamp"].iloc[0]
                end_time = segment_df["timestamp"].iloc[-1]

                # Calculate average conditions for the segment
                avg_altitude = segment_df["altitude"].mean()
                avg_speed = segment_df["groundspeed"].mean()
                avg_vs = segment_df["vertical_rate"].mean()

                duration_seconds = abs((end_time - start_time).total_seconds())

                # Calculate fuel flow rate (kg/s)
                try:
                    fuel_flow_rate = fuel_flow.enroute(
                        mass=estimated_mass, tas=avg_speed, alt=avg_altitude, vs=int(avg_vs)
                    )
                except Exception:
                    fuel_flow_rate = np.nan

                if np.isnan(fuel_flow_rate) or fuel_flow_rate < 0:
                    continue

                fuel_kg = fuel_flow_rate * duration_seconds
                estimated_mass -= fuel_kg  # Update estimated mass
                fuel_kg *= np.random.normal(1.0, 0.05)  # ±5% variation

                fuel_segments.append(
                    {
                        "idx": len(fuel_segments),
                        "flight_id": flight_id,
                        "start": start_time,
                        "end": end_time,
                        "fuel_kg": fuel_kg,
                    }
                )

            df = pd.DataFrame(fuel_segments)
            df.attrs["flight_id"] = flight_id
            df.attrs["take_off_mass"] = estimated_take_off_mass
            return df

    def _select_airports(self) -> Tuple[pd.Series, pd.Series]:
        """Select two different airports from the airport DataFrame.

        Returns:
            Tuple of (source_airport, target_airport).
        """

        airports = np.array(list(self.airport_info.keys()))
        source_airport = pd.Series(self.airport_info[np.random.choice(airports, size=1, replace=False)[0]])
        while True:
            target_airport = pd.Series(self.airport_info[np.random.choice(airports, size=1, replace=False)[0]])
            if target_airport["icao"] != source_airport["icao"]:
                break
        return source_airport, target_airport

    @contextlib.contextmanager
    def _temp_seed(self):
        """Context manager to temporarily set the random seed."""
        state = np.random.get_state()
        np.random.seed(self.training_state)
        try:
            yield
        finally:
            np.random.set_state(state)


if __name__ == "__main__":
    airport_data = pd.DataFrame(
        {
            # cspell: disable-next-line
            "icao": ["KJFK", "KLAX", "EGLL", "LFPG"],
            "latitude": [40.6413, 33.9416, 51.4700, 49.0097],
            "longitude": [-73.7781, -118.4085, -0.4543, 2.5479],
        }
    )

    conf = config.ModelConfig(selection=config.SelectionConfig(aircraft_performance_records=2))
    data_maker = DataMaker(conf)
    for data_blob in data_maker.generate_data():
        trajectory_df, flight_record, fuel_df = data_blob
        print("Trajectory DataFrame:")
        print(trajectory_df.describe())
        print(trajectory_df, end="\n\n")
        print("\nFlight Record:")
        print(flight_record.describe())
        print(flight_record, end="\n\n")
        print("\nFuel DataFrame:")
        print(fuel_df.describe())
        print(fuel_df, end="\n\n")
        print("\n" + "=" * 50 + "\n")
