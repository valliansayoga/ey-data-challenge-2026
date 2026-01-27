import geopandas as gpd
from setup_logger import setup_logger

logger = setup_logger("split_spatial_train")


def main():
    step = 1000
    gdf = gpd.read_parquet("data/cleaned/spatial_train.parquet")
    slicing_indices = list(range(step, gdf.shape[0] + step, step))
    logger.info(f"Slicing {len(slicing_indices)} slices")

    for enum, i in enumerate(slicing_indices, start=1):
        start = i - step
        end = i
        path = f"data/cleaned/spatial_train_split_{enum}.parquet"
        gdf.iloc[start:end].to_parquet(path, index=True)
        logger.info(f"Saved {path}")


if __name__ == "__main__":
    main()
