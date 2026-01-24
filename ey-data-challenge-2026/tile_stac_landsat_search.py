from typing_extensions import Literal
from pathlib import Path
import geopandas as gpd
import pandas as pd
import pystac_client
import planetary_computer as pc
import truststore
from setup_logger import setup_logger
from tqdm import tqdm
import time
import cloudpickle

logger = setup_logger("tile_stac_search")
URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def search_items(periods: str, bbox: list[float]):
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=periods,
        query={
            "platform": {"in": ["landsat-7", "landsat-8"]},
            "eo:cloud_cover": {"lt": 10},
        },
        max_items=10,
    )
    return list(search.items())


def search_periods(
    periods: list[tuple[str, str, str, str]],
    targetdir: str | Path,
    bbox: list[float],
    type_: Literal["train", "validation"],
) -> None:
    targetdir = Path(targetdir)
    records = []

    for i, (tile_id, period_id, start, end, bounds) in tqdm(
        enumerate(periods), total=len(periods), leave=False
    ):
        if i % 25 == 0 and i > 0:
            time.sleep(5)

        search_window = f"{start}/{end}"
        items = search_items(search_window, bbox=bbox)
        if not items:
            logger.info(f"No item found for {period_id = } {start}/{end}")
            continue

        records.append(
            {
                "tile_id": tile_id,
                "period": period_id,
                "items": items,
            }
        )
    
    targetdir.mkdir(parents=True, exist_ok=True)
    targetpath = targetdir / f"{type_}_tile_stac_search.pkl"

    with open(targetpath.with_suffix(".pkl"), "wb") as f:
        cloudpickle.dump(records, f)
    
    logger.info(records)
    logger.info("Saved search index to {targetpath}")


def map_file(
    tilepath: str | Path,
    targetdir: str | Path,
    type_: Literal["train", "validation"],
) -> None:
    tiles = gpd.read_parquet(tilepath)
    tile_4326 = tiles.to_crs("EPSG:4326")

    bounds = tile_4326.total_bounds
    logger.debug(f"Total bounds of tiles: {bounds}")
    box_size_deg = 0.15 # Surrounding box in degrees
    minx, miny, maxx, maxy = bounds
    bounds = [
        minx - box_size_deg/2,
        miny - box_size_deg/2,
        maxx + box_size_deg/2,
        maxy + box_size_deg/2,
    ]

    periods = [  # TILE_ID, PERIOD, START, END, BOUNDS
        [
            tile_id, 
            start.strftime("%Y-%m"), 
            start.strftime("%Y-%m-%d"), 
            end.strftime("%Y-%m-%d"), 
            series.total_bounds
        ]
        for (tile_id, start, end), series in tile_4326.groupby(
            ["tile_id", "period_start", "period_end"]
        )
    ]

    logger.debug(len(periods))
    logger.debug(f"Periods sample: {periods[:2]}")
    search_periods(
        periods=periods,
        targetdir=targetdir,
        type_=type_,
        bbox=bounds,
    )


if __name__ == "__main__":
    truststore.inject_into_ssl()

    catalog = pystac_client.Client.open(
        url=URL,
        modifier=pc.sign_inplace,
    )
    logger.info("Catalog created")
    map_file(
        tilepath="./data/search_index/search_index_train.parquet",
        targetdir="./data/stac_search",
        type_="train",
    )
    map_file(
        tilepath="./data/search_index/search_index_validation.parquet",
        targetdir="./data/stac_search",
        type_="validation",
    )
