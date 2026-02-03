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

import sys
import xarray as xr
from datetime import datetime
import geopandas as gpd
import numpy as np
from shapely.geometry import box
from tqdm.auto import tqdm
from odc.stac import load
from pathlib import Path
from setup_logger import setup_logger
import pandas as pd
import truststore
from pystac_client import Client
import planetary_computer as pc
from dask.distributed import Client as DaskClient
from dask import delayed
import os
from dotenv import load_dotenv


tqdm.pandas()
load_dotenv()
logger = setup_logger("redo_mapping")
COMPUTER_NAME = os.getenv("COMPUTERNAME", "NONAME")
logger.info(f"Running with hostname: {COMPUTER_NAME}")

# if "MDT" in COMPUTER_NAME:
#     proxy = os.getenv("PROXY", "NO_PROXY")
#     logger.info(f"Setting proxies with: {proxy}")
#     keys = ["https_proxy", "http_proxy"]
#     for key in keys:
#         os.environ[key] = proxy
#         os.environ[key.upper()] = proxy


CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BANDS = ["red", "green", "blue", "nir08", "swir16", "swir22", "qa_pixel"]
SCALE = 30 / 111320.0  # degrees per pixel for CRS:4326
BUFFER = 0.15  # degrees
BAD_BITS = (
    (1 << 0)  # fill
    | (1 << 1)  # dilated cloud
    | (1 << 2)  # cirrus
    | (1 << 3)  # cloud
    | (1 << 4)  # cloud shadow
    | (1 << 5)  # snow
)
CHUNKSIZE = 1 << 11
WORKERS = 2
THREADS = 2

def get_eo_cover(item):
    """Get cloud cover percentage from STAC item."""
    if item is None:
        return None
    properties = item.properties
    cloud_cover = properties.get("eo:cloud_cover")
    if cloud_cover is None:
        return 100.0
    else:
        return float(cloud_cover)


def expand_bbox(point, buffer=BUFFER):
    """Expand point to bounding box with buffer."""
    return box(point.x - buffer, point.y - buffer, point.x + buffer, point.y + buffer)


def expand_time_range(date: datetime, delta_days: int = 7):
    """Expand date to start and end date with delta days."""
    start_date = date - pd.Timedelta(days=delta_days)
    end_date = date + pd.Timedelta(days=delta_days)
    time_format = "%Y-%m-%d"
    new_time_range = (
        f"{start_date.strftime(time_format)}/{end_date.strftime(time_format)}"
    )
    return new_time_range


def search_stac_items(bbox, time_range):
    """Search for STAC items in bounding box and time range."""
    items = catalog.search(
        bbox=bbox.bounds,
        datetime=time_range,
        collections=["landsat-c2-l2"],
        query={
            "platform": {"in": ["landsat-8", "landsat-5"]},
            "eo:cloud_cover": {"lt": 90},
        },
    )
    items = sorted(items.items(), key=get_eo_cover)
    if len(items) == 0:
        return [None]  # Extreme bug if return None only
    return [
        items[0]
    ]  # If above not returning [None], this line will return polygon instead


def mask_pixels(ds):
    if ds is None:
        return None
    qa = ds.qa_pixel
    clear_mask = (qa & BAD_BITS) == 0
    ds_clean = ds.where(clear_mask)
    return ds_clean


def band_value_adjustment(ds, df_adjustment: pd.DataFrame) -> float:
    """Adjust band value using linear adjustment parameters."""
    if ds is None:
        return None
    for name in BANDS:
        adjust = df_adjustment[df_adjustment.name == name]
        if adjust.empty:
            continue
        scale_val, nodata, offset = (
            adjust.scale.item(),
            adjust.nodata.item(),
            adjust.offset.item(),
        )
        adjust = df_adjustment[df_adjustment.name == name]
        if adjust.empty:
            continue
        adjust = adjust.iloc[0]
        scale_val, nodata, offset = (
            adjust.scale.item(),
            adjust.nodata.item(),
            adjust.offset.item(),
        )
        ds[name] = ds[name].where(ds[name] != nodata, np.nan) * scale_val + offset
    return ds


def load_stac_item(items: list, bbox, bands=BANDS):
    """Load STAC item using odc.stac.load."""
    if items == [None]:
        return None
    ds = load(
        items,
        bands=BANDS,
        patch_url=pc.sign,
        crs="EPSG:4326",
        resolution=SCALE,
        chunks={"x": CHUNKSIZE, "y": CHUNKSIZE},
        bbox=bbox.bounds,
    )
    return ds


def assign_index(row):
    """Assign index to xarray dataset."""
    if row.ds is None:
        return None
    ds = row.ds.assign_coords(idx=row.idx)
    return ds


def concat_ds(ds_list):
    """Concatenate list of xarray datasets."""
    ds_list = [ds for ds in ds_list if ds is not None]
    if len(ds_list) == 0:
        return None
    ds_concat = xr.concat(ds_list, dim="idx")
    return ds_concat


def aggregate_band_values(ds):
    """Aggregate band values by median."""
    if ds is None:
        return None
    ds_agg = ds.mean(dim=["latitude", "longitude"])
    return ds_agg


def extract_values_from_ds(ds):
    """Extract band values from xarray dataset."""
    if ds is None:
        return {band: np.nan for band in BANDS}
    values = {}
    for band in BANDS:
        if band in ds:
            values[band] = ds[band].values.item()
        else:
            values[band] = np.nan
    return values


def process_row(row, df_adjustment):
    items = search_stac_items(row.bbox, row.time_range)
    idx = row.idx
    ds = load_stac_item(items, row.bbox)
    if ds is None:
        return {band: np.nan for band in BANDS}

    ds = mask_pixels(ds)
    ds = band_value_adjustment(ds, df_adjustment)
    ds = aggregate_band_values(ds)

    out = ds[BANDS].to_array("band").mean(dim=[d for d in ds.dims]).compute()
    out_values = dict(zip(out.band.values, out.values))
    out_values["idx"] = idx
    return out_values


df_adjustment = pd.read_json("data/metadata/landsat-c2-l2.json")

if __name__ == "__main__":
    type_ = "train"
    with DaskClient(
        processes=True,
        n_workers=WORKERS,
        threads_per_worker=THREADS,
        memory_limit="1GiB",
    ) as client:
        truststore.inject_into_ssl()
        logger.info(f"Dask client created with dashboard link: {client.dashboard_link}")
        logger.info("Opening catalog...")
        catalog = Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace
        )
        logger.info("Created catalog")
        logger.info("Starting redo mapping process")
        gdf = gpd.read_parquet(f"data/cleaned/spatial_{type_}.parquet").reset_index()

        logger.info("Processing bbox")
        gdf["bbox"] = gdf.geometry.apply(expand_bbox)
        gdf["time_range"] = gdf.sample_date.apply(expand_time_range)

        logger.info("Searching STAC items")
        tasks = [delayed(process_row)(row, df_adjustment) for _, row in gdf.iterrows()]

        steps = 200
        splits = [(start, start + steps) for start in range(0, len(tasks), steps)]
        
        for start, end in splits:
            output_path = CACHE_DIR / f"{type_}_landsat_{start}_{end}.parquet"
            if output_path.exists():
                logger.info(f"Output file {output_path} already exists. Skipping processing.")
                continue
            results = client.compute(tasks[start:end], sync=True)
            try:
                out_df = pd.DataFrame(results)
                out_df.to_parquet(output_path, index=False)
            except Exception as e:
                print(results)
                print(e)
                sys.exit(1)

# def redo_mapping(gdf):
#     """Redo mapping of points to Landsat data."""
#     results = []
#     for idx, row in tqdm(gdf.iterrows(), total=len(gdf), desc="Redoing mapping"):
#         point = row.geometry
#         date = row.date
#         start_date = date.replace(day=1)
#         end_date = (date.replace(day=28) + pd.Timedelta(days=4)).replace(day=1) - pd.Timedelta(days=1)

#         cache_file = CACHE_DIR / f"landsat_{idx}.parquet"
#         if cache_file.exists():
#             logger.info(f"Loading from cache: {cache_file}")
#             data = pd.read_parquet(cache_file)
#             results.append(data)
#             continue

#         bbox = expand_bbox(point)
#         items = search_landsat_items(bbox, start_date, end_date)

#         if not items:
#             logger.warning(f"No items found for point {idx} on date {date}")
#             continue

#         best_item = min(items, key=get_eo_cover)
#         data = extract_band_values(best_item, point)

#         data.to_parquet(cache_file)
#         results.append(data)

#     return pd.concat(results, ignore_index=True)
