from pathlib import Path
from typing import Mapping

import pandas as pd

DATA_DIR = Path.cwd() / "data"

AIRPORTS_FILE = DATA_DIR / "apt.parquet"
FUEL_TRAIN_FILE = DATA_DIR / "fuel_train.parquet"
FLIGHTLIST_TRAIN_FILE = DATA_DIR / "flightlist_train.parquet"

TRAJECTORY_DATA_FILES: Mapping[str, Path] = {p.stem: p for p in (DATA_DIR / "flights_train").glob("*.parquet")}

FLIGHTLIST_RANK_FILE = DATA_DIR / "flight_list_rank.parquet"
FUEL_RANK_SUBMISSION_FILE = DATA_DIR / "fuel_rank_submission.parquet"


def read_parquet(file_path: Path) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame

    Args:
        file_path (Path): Path to the Parquet file

    Returns:
        pd.DataFrame: DataFrame containing the data from the Parquet file
    """
    return pd.read_parquet(file_path)  # pyright: ignore[reportUnknownMemberType]
