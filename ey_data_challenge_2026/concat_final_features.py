import geopandas as gpd
from pathlib import Path
import pandas as pd
from setup_logger import setup_logger
import numpy as np
from typing_extensions import Literal

logger = setup_logger("concat_features")

def assign_season_south_africa(month: int) -> int:
        if month in (9, 10, 11):
            return 0 # spring
        elif month in(12, 1, 2):
            return 1 # summer
        elif month in(3, 4, 5):
            return 2 # autumn
        else:
            return 3 # winter

def concat_files(filepaths: list[Path]) -> None:
    try:
        gdfs = [gpd.read_parquet(path) for path in filepaths]
        crs = gdfs[0].crs
        gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=crs)
    except Exception as e:
        gdfs = [pd.read_parquet(path) for path in filepaths]
        gdf = pd.concat(gdfs, ignore_index=True)
    gdf.idx = gdf.idx.astype(np.int32)
    return gdf

def search_and_concat_dir(
    filedir: str | Path | None = None,
    glob_pattern: str | None = None,
    **kwargs
) -> gpd.GeoDataFrame | pd.DataFrame:
    if glob_pattern is None and filedir is not None:
        msg = "Must provide glob_pattern and filedir!"
        logger.error(msg)
        raise ValueError(msg)

    filepaths = sorted(Path(filedir).glob(glob_pattern))
    gdf = concat_files(filepaths)
    return gdf


def add_landsat_features(df: pd.DataFrame | gpd.GeoDataFrame):
    eps = 1e-6

    df["ndvi"] = (df.nir08 - df.red) / (df.nir08 + df.red + eps)
    df["gndvi"] = (df.nir08 - df.green) / (df.nir08 + df.green + eps)
    df["ndmi"] = (df.nir08 - df.swir16) / (df.nir08 + df.swir16 + eps)
    df["ndbi"] = (df.swir16 - df.nir08) / (df.swir16 + df.nir08 + eps)
    df["nbr"]  = (df.nir08 - df.swir22) / (df.nir08 + df.swir22 + eps)
    df["bsi"]  = (
        (df.swir16 + df.red - df.nir08 - df.blue) /
        (df.swir16 + df.red + df.nir08 + df.blue + eps)
    )
    df["landsat_time_year"] = df["time"].dt.year
    df["landsat_time_quarter"] = df["time"].dt.quarter
    df["landsat_time_day"] = df["time"].dt.day
    df["landsat_time_weekday"] = df["time"].dt.weekday
    df["landsat_time_day_of_year"] = df["time"].dt.day_of_year

    df['landsat_time_month'] = df['time'].dt.month

        
    df["landsat_time_season"] = df["landsat_time_month"].apply(assign_season_south_africa)

    day_period = 365
    df['landsat_time_day_sin'] = np.sin(df['landsat_time_day'] * (2. * np.pi / day_period))
    df['landsat_time_day_cos'] = np.cos(df['landsat_time_day'] * (2. * np.pi / day_period))
    
    weekday_period = 6
    df['landsat_time_weekday_sin'] = np.sin(df['landsat_time_weekday'] * (2. * np.pi / weekday_period))
    df['landsat_time_weekday_cos'] = np.cos(df['landsat_time_weekday'] * (2. * np.pi / day_period))

    month_period = 12
    df['landsat_time_month_sin'] = np.sin(df['landsat_time_month'] * (2. * np.pi / month_period))
    df['landsat_time_month_cos'] = np.cos(df['landsat_time_month'] * (2. * np.pi / month_period))
    df = df.rename(columns={"time": "landsat_time"})
    return df

def main():
    outputdir = Path("data/ready_to_join")
    filedir = Path("data/cache")

    for type_ in ["train", "validation"]:
        kwargs = [
            {
                "type_": type_,
                "feature_type": "landsat",
                "drop": [
                    'blue', 'green', 'red', 'nir08', 'swir16', 'swir22', 
                    # 'time', 
                    'qa_pixel', 'spatial_ref', 
                ],
                "output_path": outputdir / f"{type_}_landsat.parquet",
                "filepath": filedir / f"{type_}_features_landsat.parquet",
                "filedir": filedir,
                "glob_pattern": f"{type_}_landsat*.parquet"
            },
        ]
        for kwarg in kwargs:
            gdf = search_and_concat_dir(**kwarg)
            output_path = kwarg["output_path"]
            drop = kwarg["drop"]

            output_path = Path(output_path)
            if output_path.exists():
                logger.warning(f"{output_path.as_posix()!r}. Overwriting...")

            if kwarg["feature_type"] == "landsat":
                gdf = add_landsat_features(gdf)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            gdf = gdf.drop(columns=drop, errors="ignore")
            gdf.to_parquet(output_path)
            logger.info(f"Saved file to {output_path.as_posix()!r}")
        

if __name__ == "__main__":
    main()