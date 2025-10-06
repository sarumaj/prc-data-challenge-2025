"""Utilities for reading and processing Apache Parquet files."""

from typing import Optional

import pandas as pd
import pyarrow.parquet as pq


def read_parquet(file_path: str, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """
    Read a Parquet file into a pandas DataFrame.

    Args:
        file_path: Path to the Parquet file
        columns: Optional list of columns to read

    Returns:
        pandas DataFrame containing the data
    """
    return pd.read_parquet(file_path, columns=columns)


def write_parquet(df: pd.DataFrame, file_path: str, compression: str = "snappy") -> None:
    """
    Write a pandas DataFrame to a Parquet file.

    Args:
        df: DataFrame to write
        file_path: Path where to save the Parquet file
        compression: Compression algorithm (snappy, gzip, brotli, etc.)
    """
    df.to_parquet(file_path, compression=compression, index=False)


def get_parquet_schema(file_path: str) -> dict:
    """
    Get the schema of a Parquet file.

    Args:
        file_path: Path to the Parquet file

    Returns:
        Dictionary with schema information
    """
    parquet_file = pq.ParquetFile(file_path)
    schema = parquet_file.schema
    return {
        "columns": [field.name for field in schema],
        "types": {field.name: str(field.type) for field in schema},
        "num_rows": parquet_file.metadata.num_rows,
    }
