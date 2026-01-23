import pandas as pd
from pathlib import Path
from setup_logger import setup_logger
from typing_extensions import Literal
import numpy as np


logger = setup_logger("standardise")


def standardise_data(
    filepath: str | Path, targetdir: str | Path, type_: Literal["train", "validation"]
) -> None:
    targetdir = Path(targetdir)
    date_format = "%d-%m-%Y"
    df = pd.read_csv(filepath, parse_dates=["Sample Date"], date_format=date_format)

    # Change col name
    new_col_names = [col.lower().replace(" ", "_") for col in df.columns]
    df.columns = new_col_names

    # Make yr_mo groupper
    df["yr_mo"] = df["sample_date"].dt.to_period("M")
    df["period_start"] = df.yr_mo.dt.start_time.dt.date
    df["period_end"] = df.yr_mo.dt.end_time.dt.date

    df["grid_long"] = np.floor(df.longitude)
    df["grid_lat"] = np.floor(df.latitude)

    targetdir.mkdir(parents=True, exist_ok=True)
    targetpath = targetdir / f"clean_{type_}.parquet"
    df.to_parquet(targetpath, index=False)
    logger.info(f"Standardised and saved file to: {targetpath.as_posix()!r}")
    return


if __name__ == "__main__":
    targetdir = r"E:\ey-data-challenge-2026\data\cleaned"
    files = [
        {
            "filepath": r"E:\ey-data-challenge-2026\data\water_quality_training_dataset.csv",
            "targetdir": targetdir,
            "type_": "train",
        },
        {
            "filepath": r"E:\ey-data-challenge-2026\data\submission_template.csv",
            "targetdir": targetdir,
            "type_": "validation",
        },
    ]
    for item in files:
        standardise_data(**item)
