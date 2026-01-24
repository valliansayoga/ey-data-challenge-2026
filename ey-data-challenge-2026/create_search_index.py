from pathlib import Path
import geopandas as gpd
import pandas as pd
from setup_logger import setup_logger


logger = setup_logger("search_index")


def load_periods(filepath: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(filepath, columns=["period_start", "period_end"])
    df.info()
    return df

def attach_periods_to_points(gdf: gpd.GeoDataFrame, periods_df: pd.DataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.reset_index(drop=True)
    periods_df = periods_df.reset_index(drop=True)
    gdf[["period_start", "period_end"]] = periods_df[["period_start", "period_end"]]
    return gdf

def create_search_index(points_gdf: gpd.GeoDataFrame, tiles_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    index_df = points_gdf.groupby(
        ["tile_id", "period_start", "period_end"]
    ).size().reset_index(name="counts").drop(columns=["counts"])
    tiles_gdf = tiles_gdf.merge(
        index_df,
        on="tile_id",
        how="left"
    )
    return tiles_gdf

if __name__ == "__main__":
    files = [
        {
            "points_filepath": "./data/tilings/points_train.parquet",
            "periods_filepath": "./data/cleaned/clean_train.parquet",
            "output_index_filepath": Path("./data/search_index/search_index_train.parquet"),
            "tiles_filepath": "./data/tilings/tiles_train.parquet",
        },
        {
            "points_filepath": "./data/tilings/points_validation.parquet",
            "periods_filepath": "./data/cleaned/clean_validation.parquet",
            "output_index_filepath": Path("./data/search_index/search_index_validation.parquet"),
            "tiles_filepath": "./data/tilings/tiles_validation.parquet",
        }
    ]
    for items in files:
        points_gdf = gpd.read_parquet(items["points_filepath"])
        periods_df = load_periods(items["periods_filepath"])
        points_gdf = attach_periods_to_points(points_gdf, periods_df)
        tiles_gdf = gpd.read_parquet(items["tiles_filepath"])
        search_index_df = create_search_index(points_gdf, tiles_gdf)

        items["output_index_filepath"].parent.mkdir(parents=True, exist_ok=True)
        logger.debug(search_index_df.head())
        search_index_df.to_parquet(items["output_index_filepath"], index=False)