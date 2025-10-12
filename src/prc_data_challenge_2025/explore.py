"""Utility functions for exploring and inspecting pandas DataFrames."""

# pyright: basic
from typing import Any, List

import pandas as pd
from IPython.display import DisplayHandle, display  # pyright: ignore[reportUnknownVariableType]


def inspect_df(df: pd.DataFrame) -> DisplayHandle | None:
    """Inspect a DataFrame and print its shape, columns, dtypes, missing values, memory usage, and head."""
    print(f"DataFrame shape: {df.shape}", end="\n\n")
    print(f"DataFrame columns: {df.columns.tolist()}", end="\n\n")
    print(f"DataFrame dtypes:\n{df.dtypes}", end="\n\n")
    print(f"DataFrame missing values:\n{df.isnull().sum()}", end="\n\n")
    print(f"DataFrame memory usage:\n{df.memory_usage(deep=True)}", end="\n\n")
    numerical_cols = df.select_dtypes(include=["number"]).columns
    displays: List[Any] = []
    if len(numerical_cols) > 1:
        displays.append(df.loc[:, [*numerical_cols]].corr().style.background_gradient(cmap="coolwarm"))
    displays.append(df.head())
    return display(*displays)
