import os

import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """
    Read a CSV file and return its contents as a DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    return pd.read_csv(file_path)
