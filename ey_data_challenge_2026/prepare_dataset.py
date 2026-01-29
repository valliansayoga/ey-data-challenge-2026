import geopandas as gpd
from typing_extensions import Literal
from pathlib import Path
import pandas as pd
import numpy as np


TARGETS = ["total_alkalinity", "electrical_conductance", "dissolved_reactive_phosphorus"]
"""
1. Load base data -> Load with suffix train / validation
2. Load features -> Scan a dir with suffix
3. Merge base to features one by one
4. Return data
"""

def merge_features(
    base_data: gpd.GeoDataFrame, 
    feature_gdfs: list[gpd.GeoDataFrame],
) -> gpd.GeoDataFrame:
    final_data = base_data.copy()
    for feature in feature_gdfs:
        final_data = final_data.merge(feature, on="idx", how="left")
    return final_data.drop("idx", axis=1)

def process_data(type_: Literal["train", "validation"]) -> gpd.GeoDataFrame:
    BASE_DATA_DIR = Path("data/cleaned")
    READY_TO_TRAIN_DIR = Path("data/cooked_features")
    feature_paths = sorted(READY_TO_TRAIN_DIR.glob(f"{type_}*.parquet"))
    feature_gdfs = [pd.read_parquet(path) for path in feature_paths]
    base_data = gpd.read_parquet(BASE_DATA_DIR / f"spatial_{type_}.parquet")
    
    final_data = merge_features(base_data, feature_gdfs)
    final_data["year"] = final_data["sample_date"].dt.year
    final_data["quarter"] = final_data["sample_date"].dt.quarter
    final_data["day"] = final_data["sample_date"].dt.day
    final_data["weekday"] = final_data["sample_date"].dt.weekday
    final_data["day_of_year"] = final_data["sample_date"].dt.day_of_year

    final_data['month'] = final_data['sample_date'].dt.month

    # summer (Dec-Feb) is hot with rain, Autumn (Mar-May) is mild, Winter (Jun-Aug) is dry and cool, and Spring (Sep-Nov) is warm and windy
    def assign_season_south_africa(month: int) -> int:
        if month in (9, 10, 11):
            return 0 # spring
        elif month in(12, 1, 2):
            return 1 # summer
        elif month in(3, 4, 5):
            return 2 # autumn
        else:
            return 3 # winter
        
    final_data["season"] = final_data["month"].apply(assign_season_south_africa)

    day_period = 365
    final_data['day_sin'] = np.sin(final_data['day'] * (2. * np.pi / day_period))
    final_data['day_cos'] = np.cos(final_data['day'] * (2. * np.pi / day_period))
    
    weekday_period = 6
    final_data['weekday_sin'] = np.sin(final_data['weekday'] * (2. * np.pi / weekday_period))
    final_data['weekday_cos'] = np.cos(final_data['weekday'] * (2. * np.pi / day_period))

    month_period = 12
    final_data['month_sin'] = np.sin(final_data['month'] * (2. * np.pi / month_period))
    final_data['month_cos'] = np.cos(final_data['month'] * (2. * np.pi / month_period))

    for time in ["month", "day", "weekday"]:
        final_data[f"ndvi_x_{time}_sin"] = final_data["ndvi"] * final_data[f"{time}_sin"]
        final_data[f"ndvi_x_{time}_cos"] = final_data["ndvi"] * final_data[f"{time}_cos"]

    drop = ["latitude", "longitude", "sample_date", "geometry", "bbox", "roi_geometry"]
    final_data = final_data.drop(columns=drop)
    return final_data.drop(columns=TARGETS), final_data[TARGETS]