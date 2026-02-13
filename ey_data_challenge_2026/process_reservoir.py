"""
Plans
1. Get point
2. Expand point to bbox
3. Get time range
4. Search for items in bbox and time range
5. Select item with least cloud cover
6. Store result to cache
7. Load from cache if exists
8. odc stac load
9. Mask pixels
10. Extract band values


Since parallelism is achieved:
1. Use whole points bounding box
2. Search for each month
3. For each point, for each sample date, find the closest and lowest eo cover
4. use delayed task
"""

import fsspec
import requests
import asyncio
import xarray as xr
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from tqdm.auto import tqdm
from pathlib import Path
from setup_logger import setup_logger
import pandas as pd
import truststore
from pystac_client import Client, ItemSearch
import planetary_computer as pc
from dask.distributed import Client as DaskClient
from dask import delayed
import os
from dotenv import load_dotenv
import dask


tqdm.pandas()
load_dotenv()
truststore.inject_into_ssl()
logger = setup_logger("reservoir")
COMPUTER_NAME = os.getenv("COMPUTERNAME", "NONAME")
logger.info(f"Running with hostname: {COMPUTER_NAME}")

SPLIT_STEP = 500
STAC_CONCURRENCY = 8
stac_semaphore = asyncio.Semaphore(STAC_CONCURRENCY)
CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BANDS = ["red", "green", "blue", "nir08", "swir16", "swir22", "qa_pixel"]
SCALE = 30 / 111320.0  # degrees per pixel for CRS:4326
BUFFER = 2  # degrees
BAD_BITS = (
    (1 << 0)  # fill
    | (1 << 1)  # dilated cloud
    | (1 << 2)  # cirrus
    | (1 << 3)  # cloud
    | (1 << 4)  # cloud shadow
    | (1 << 5)  # snow
)
CHUNKSIZE = 1 << 11
WORKERS = 4
THREADS = 4


def expand_bbox(point, buffer=BUFFER):
    """Expand point to bounding box with buffer."""
    if isinstance(point, np.ndarray):
        return box(
            point[0] - buffer, point[1] - buffer, point[2] + buffer, point[3] + buffer
        )
    return box(point.x - buffer, point.y - buffer, point.x + buffer, point.y + buffer)


def get_reservoir_ds():
    item = catalog.get_collection("deltares-water-availability").get_item("ERA5")
    href = item.assets["index"].href
    response = requests.get(href)
    logger.info(f"HREF: {href}")
    logger.info(response.status_code)
    index = pc.sign(response.json())
    store = fsspec.get_mapper("reference://", fo=index)
    ds = xr.open_dataset(
        store,
        engine="zarr",
        consolidated=False,
        chunks={"x": CHUNKSIZE, "y": CHUNKSIZE},
    )
    ds = ds.sortby(["GrandID", "time"])
    return ds


def get_reservoir_locations(ds: xr.Dataset) -> pd.DataFrame:
    df_reservoirs = ds[["latitude", "longitude"]].to_dataframe().reset_index()
    df_reservoirs = df_reservoirs[
        ["GrandID", "latitude", "longitude"]
    ].drop_duplicates()
    return df_reservoirs


def get_closest_reservoir(df_reservoir_loc, df_long_lat) -> pd.DataFrame:
    from scipy.spatial import cKDTree

    df_out = df_long_lat[["latitude", "longitude"]].copy()
    tree = cKDTree(df_reservoir_loc[["latitude", "longitude"]])
    distances, indices = tree.query(df_out)

    df_out["nearest_GrandID"] = df_reservoir_loc.iloc[indices]["GrandID"].values
    df_out["dist_to_res_km"] = distances * 111
    return df_out[["nearest_GrandID", "dist_to_res_km"]]


def process_group(gid, group, ds):
    sub_ds = ds.sel(GrandID=gid)
    times = xr.DataArray(
        group["sample_date"].values,
        dims="points"
    )

    data = (
        sub_ds.sel(time=times, method="nearest")
        .mean(dim="ksathorfrac")
    )

    data = data.compute()

    return pd.DataFrame({
        "idx": group.index.values,
        "res_inflow": data.Qin_res.values,
        "res_storage": data.S_res.values,
        "res_frac_full": data.FracFull.values,
        "res_temp": data.Temp.values,
    })

def compute_reservoir_features(gdf, df_closest, ds):

    df = gdf.copy()
    df["nearest_GrandID"] = df_closest["nearest_GrandID"].values

    g = df.groupby("nearest_GrandID")
    n_group = len(list(g))
    logger.info(f"Processing {n_group} GrandID")

    tasks = [process_group(gid, group, ds) for gid, group in g]
    result = dask.compute(*tasks)

    return pd.concat(result, ignore_index=True)


if __name__ == "__main__":
    # type_ = "validation"
    type_ = "train"

    dt_fmt = "%Y-%m-%d"
    logger.info("Creating catalog")
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace
    )
    gdf = gpd.read_parquet(f"data/cleaned/spatial_{type_}.parquet").reset_index()

    gdf.sample_date = gdf.sample_date.dt.tz_localize("UTC")

    item_cache_path = CACHE_DIR / "reservoir_items" / f"{type_}_reservoir_items.pkl"
    item_cache_path.parent.mkdir(parents=True, exist_ok=True)
    ds = get_reservoir_ds()

    with DaskClient(
        processes=True,
        n_workers=WORKERS,
        threads_per_worker=THREADS,
        memory_limit="3GiB",
    ) as client:
        logger.info(f"Dask client created with dashboard link: {client.dashboard_link}")
        df_reservoir_loc = get_reservoir_locations(ds)
        df_closest = get_closest_reservoir(df_reservoir_loc, gdf)
        df_closest["sample_date"] = gdf.sample_date

        g = df_closest.groupby("nearest_GrandID")
        n_group = len(list(g))
        logger.info(f"Processing {n_group} GrandID")

        for gid, group in g:
            output_path = CACHE_DIR / f"{type_}_reservoir_{int(gid)}.parquet"
            if output_path.is_file():
                logger.info(f"{output_path!r} exists. Skipping.")
                continue
            result = process_group(gid, group, ds)
            result.to_parquet(output_path, index=False)
            logger.info(f"Saved {output_path!r}")
