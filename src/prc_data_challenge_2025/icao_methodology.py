"""Utility functions for ICAO fuel consumption methodology and PDF extraction."""

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pymupdf  # pyright: ignore[reportMissingTypeStubs]
from geopy.distance import Distance  # pyright: ignore[reportMissingTypeStubs]


def calculate_gcd_correction_factor(distance: Distance) -> float:
    """
    Calculate the Great Circle Distance (GCD) correction factor.

    Args:
        distance_nm (float): The original distance in nautical miles.

    Returns:
        float: The correction factor to be applied to the distance in the range [1.0, 2.0).
    """
    distance_km = float(distance.kilometers)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    distance_nm = float(distance.nautical)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    if distance_km <= 0:
        return 1.0

    if distance_km <= 500:
        return 1.0 + 50 / distance_km

    if distance_km <= 1000:
        return 1.0 + 100 / distance_km

    if distance_km <= 2000:
        return 1.0 + 125 / distance_km

    return distance_nm * 1.01


def extract_validation_methodology_from_pdf(path: Path) -> pd.DataFrame:
    """
    Extracts the validation methodology section from a PDF document.

    Args:
        path (str): Path to the PDF file.

    Returns:
        pd.DataFrame: DataFrame containing the extracted text.
    """

    mapping: Dict[str, Dict[int, int | None]] = {}
    alt_code: Dict[str, str | None] = {}

    doc = pymupdf.open(path)
    for page in doc:  # pyright: ignore[reportUnknownVariableType]
        for (
            table  # pyright: ignore[reportUnknownVariableType]
        ) in page.find_tables().tables:  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
            data: List[List[str]] = (  # pyright: ignore[reportUnknownVariableType]
                table.extract()  # pyright: ignore[reportUnknownMemberType]
            )
            if data and len(data) > 2 and len(data[0]) > 1:  # pyright: ignore[reportUnknownArgumentType]
                if all(
                    header in data[0]
                    for header in ("Equivalent\nAircraft\nCode", "Flight Distance (nm) / Fuel Consumption (kg)")
                ):
                    distances = [
                        int(f"{d}")
                        for d in data[1]  # pyright: ignore[reportUnknownVariableType]
                        if d and all(c.isdigit() for c in f"{d}")
                    ]
                    for row in data[2:]:  # pyright: ignore[reportUnknownVariableType]
                        if not row[0]:
                            continue

                        values = [
                            int(f"{d}")
                            for d in row[1:]  # pyright: ignore[reportUnknownVariableType]
                            if d and all(c.isdigit() for c in f"{d}")
                        ]
                        values += [None] * (len(distances) - len(values))
                        mapping[row[0].strip()] = dict(  # pyright: ignore[reportUnknownMemberType]
                            zip(distances, values)
                        )

                if all(header in data[0] for header in ("Aircraft", "Equivalent")):
                    for row in data[1:]:  # pyright: ignore[reportUnknownVariableType]
                        if not row[0]:
                            continue

                        alt_code[row[0].strip()] = (  # pyright: ignore[reportUnknownMemberType]
                            next(filter(None, row[1:]), "").strip()  # pyright: ignore[reportUnknownArgumentType]
                            or None
                        )
    doc.close()

    return pd.DataFrame(
        [
            {
                "aircraft_type": name,
                "alternative_aircraft_type": alt_code.get(name, name),
                "fuel_kg_per_nm_mean": np.mean(data),
                "fuel_kg_per_nm_std": np.std(data),
                "fuel_kg_per_nm_min": np.min(data),
                "fuel_kg_per_nm_max": np.max(data),
            }
            for name, distances in mapping.items()
            for data in ([v / d for d, v in distances.items() if v is not None and d > 0],)
        ]
    )


def is_outlier(
    aircraft_type: str,
    fuel_kg_per_nm: np.float64,
    validation_df: pd.DataFrame,
    threshold: float = 2.0,
) -> bool:
    """
    Check if a given fuel consumption value is an outlier for the specified aircraft type.

    Args:
        aircraft_type (str): The aircraft type code.
        fuel_kg_per_nm (np.float64): The fuel consumption value in kg per nautical mile.
        validation_df (pd.DataFrame): DataFrame containing the validation methodology data.

    Returns:
        bool: True if the value is an outlier, False otherwise.
    """
    row = validation_df[
        (validation_df["aircraft_type"] == aircraft_type)
        | (validation_df["alternative_aircraft_type"] == aircraft_type)
        | (validation_df["aircraft_type"] == aircraft_type[1:])
        | (validation_df["alternative_aircraft_type"] == aircraft_type[1:])
    ]

    if row.empty:
        return False

    mean = row["fuel_kg_per_nm_mean"].values[0]  # pyright: ignore[reportUnknownMemberType]
    std = row["fuel_kg_per_nm_std"].values[0]  # pyright: ignore[reportUnknownMemberType]

    if pd.isna(std) or std == 0:
        return False

    return abs(fuel_kg_per_nm - mean) > threshold * std
