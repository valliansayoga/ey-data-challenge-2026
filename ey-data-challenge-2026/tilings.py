import pandas as pd
import geopandas as gpd
from shapely.geometry import box
import numpy as np
from pathlib import Path
from typing_extensions import Literal
import logging
from setup_logger import setup_logger

logger = setup_logger()

TARGET_CRS = "EPSG:6933"  # equal-area, safe default
CONTEXT_M = 128  # meters
RES_M = 10
TILE_PIXELS = 256
TILE_SIZE_M = RES_M * TILE_PIXELS  # 2560 m


def create_df_tiles(
        filepath: str | Path, 
        targetdir: str | Path,
        type_: Literal["train", "validation"]
    ) -> None:

    filepath = Path(filepath)
    targetdir = Path(targetdir)

    df = pd.read_parquet(filepath)
    logger.info(f"Loaded file: {filepath.as_posix()!r} for {type_!r}")
    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.longitude, df.latitude),
        crs="EPSG:4326",
    ).to_crs(TARGET_CRS)
    minx, miny, maxx, maxy = points.total_bounds
    
    minx -= CONTEXT_M
    miny -= CONTEXT_M
    maxx += CONTEXT_M
    maxy += CONTEXT_M

    tiles = arange_tiles(minx, miny, maxx, maxy)
    logger.info("Created tiles")
    tiles = tiles[tiles.intersects(points.union_all("unary"))]
    points = gpd.sjoin(points, tiles[["tile_id", "geometry"]], predicate="within")
    
    targetdir.mkdir(parents=True, exist_ok=True)
    tilespath = targetdir / f"tiles_{type_}.parquet"
    pointspath = targetdir / f"points_{type_}.parquet"

    tiles[["tile_id", "geometry"]].to_parquet(tilespath)
    logger.info(f"Saved tiles into: {tilespath.as_posix()!r}")
    points[["tile_id", "geometry"]].to_parquet(pointspath)
    logger.info(f"Saved points into: {pointspath.as_posix()!r}")
    return


def arange_tiles(minx, miny, maxx, maxy):
    xs = np.arange(minx, maxx, TILE_SIZE_M)
    ys = np.arange(miny, maxy, TILE_SIZE_M)

    tiles = []
    tile_id = 0

    for x in xs:
        for y in ys:
            geom = box(x, y, x + TILE_SIZE_M, y + TILE_SIZE_M)
            tiles.append({"tile_id": tile_id, "geometry": geom})
            tile_id += 1

    tiles = gpd.GeoDataFrame(tiles, crs=TARGET_CRS)
    return tiles

if __name__ == "__main__":
    targetdir = r"E:\ey-data-challenge-2026\data\tilings"
    files = [
        {
            "filepath": r"E:\ey-data-challenge-2026\data\cleaned\clean_train.parquet",
            "targetdir": targetdir,
            "type_": "train"
        },
        {
            "filepath": r"E:\ey-data-challenge-2026\data\cleaned\clean_validation.parquet",
            "targetdir": targetdir,
            "type_": "validation"
        },
    ]
    for item in files:
        try:
            create_df_tiles(**item)
        except Exception as e:
            logger.error(f"Error processing item:\n{item}")