from __future__ import annotations

import pandas as pd


def remove_starting_trailing_nan(df: pd.DataFrame, remove: bool = False) -> pd.DataFrame:
    if "Time" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'Time' column")

    data_cols = [c for c in df.columns if c != "Time"]
    if not data_cols:
        raise ValueError("Input DataFrame has no data columns besides 'Time'")

    values = df[data_cols]
    valid_rows = ~values.isna().all(axis=1)

    if not valid_rows.any():
        raise ValueError("All rows are NaN in data columns")

    first_valid_index = valid_rows.idxmax()
    last_valid_index = valid_rows.iloc[::-1].idxmax()

    trimmed = df.loc[first_valid_index:last_valid_index].copy()
    trimmed_values = trimmed[data_cols]

    middle_nan_indices = trimmed.index[trimmed_values.isna().all(axis=1)].tolist()
    if remove:
        trimmed = trimmed.drop(index=middle_nan_indices)
    elif middle_nan_indices:
        raise ValueError(f"Only NaN in following middle rows: {middle_nan_indices}")

    nan_indices = trimmed.index[trimmed[data_cols].isna().any(axis=1)].tolist()
    if nan_indices:
        raise ValueError(f"There are NaNs in the data rows: {nan_indices}")

    return trimmed.reset_index(drop=True)
