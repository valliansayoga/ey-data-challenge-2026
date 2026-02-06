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
from shapely.geometry import box, Point, Polygon
from tqdm.auto import tqdm
from odc.stac import load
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


tqdm.pandas()
load_dotenv()
truststore.inject_into_ssl()
logger = setup_logger("redo_mapping")
COMPUTER_NAME = os.getenv("COMPUTERNAME", "NONAME")
logger.info(f"Running with hostname: {COMPUTER_NAME}")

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
CHUNKSIZE = 1 << 9
WORKERS = 2
THREADS = 2

def get_eo_cover(item: ItemSearch):
    """Get cloud cover percentage from STAC item."""
    if item is None:
        return None
    properties = item.properties
    cloud_cover = properties.get("eo:cloud_cover")
    if cloud_cover is None:
        return 100.0
    else:
        return float(cloud_cover)
    
def get_closest_datetime(item: ItemSearch, sample_date: datetime):
    """Get cloud cover percentage from STAC item."""
    if item is None:
        return None
    dt = item.datetime 
    delta = (dt - sample_date).total_seconds()
    return abs(delta)


def expand_bbox(point, buffer=BUFFER):
    """Expand point to bounding box with buffer."""
    if isinstance(point, np.ndarray):
        return box(point[0] - buffer, point[1] - buffer, point[2] + buffer, point[3] + buffer)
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
            "eo:cloud_cover": {"lt": 25},
            "platform": {"in": ["landsat-5", "landsat-8"]},
        },
    )
    items = items.items()
    try:
        return list(items)
    except Exception as e:
        logger.warning("Search found no item!")
        return []

def mask_pixels(ds):
    if ds is None:
        return None
    qa = ds.qa_pixel.astype("uint16")
    clear_mask = (qa & BAD_BITS) == 0
    ds_clean = ds.where(clear_mask)
    return ds_clean


def band_value_adjustment(ds: xr.Dataset, df_adjustment: pd.DataFrame) -> float:
    """Adjust band value using linear adjustment parameters."""
    assign = {}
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
        assign[name] = ds[name].where(ds[name] != nodata, np.nan) * scale_val + offset

    ds = ds.assign(**assign)
    return ds


def load_stac_item(items: list, bbox, bands=BANDS):
    """Load STAC item using odc.stac.load."""
    if items == [None]:
        return None
    
    if bbox is None:
        bbox = bbox
    else:
        bbox = bbox.bounds

    ds = load(
        items,
        bands=bands,
        patch_url=pc.sign,
        crs="EPSG:4326",
        resolution=SCALE,
        chunks={"x": CHUNKSIZE, "y": CHUNKSIZE},
        bbox=bbox,
    )
    return ds


def assign_index(ds, idx):
    """Assign index to xarray dataset."""
    if ds is None:
        return None
    ds = ds.assign_coords(idx=idx, task=idx)
    return ds


def concat_ds(ds_list):
    """Concatenate list of xarray datasets."""
    ds_list = [ds for ds in ds_list if ds is not None]
    if len(ds_list) == 0:
        return None
    ds_concat = xr.concat(ds_list, dim="task")
    return ds_concat


def aggregate_band_values(ds):
    """Aggregate band values by mean."""
    if ds is None:
        return None
    ds_agg = ds.mean(dim="task")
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


@delayed
def process_row(row, df_adjustment):
    ds = load_stac_item([row["item"]], row.bbox)
    ds = mask_pixels(ds)
    ds = band_value_adjustment(ds, df_adjustment)
    ds = ds.assign_coords(idx=row.idx, task=row.idx)
    return (
        ds[BANDS]
        .isel(time=0)
        .mean()
    )


@delayed
def process_row_new(row, df_adjustment):
    ds = load_stac_item([row["item"]], None)
    # Target coordinates
    target_lat = row.geometry.y
    target_lon = row.geometry.x

    # Select the nearest point
    nearest_point = ds.sel(latitude=target_lat, longitude=target_lon, method="nearest")
    # 1. Get the actual lat/lon of the nearest point
    center_lat = nearest_point.latitude.values
    center_lon = nearest_point.longitude.values
    # Calculate Euclidean distance from the center
    dist = ((ds.latitude - center_lat)**2 + (ds.longitude - center_lon)**2)**0.5

    ds = ds.where(dist <= BUFFER, drop=True)
    # Mask the dataset where distance is within the radius
    ds = mask_pixels(ds)
    ds = band_value_adjustment(ds, df_adjustment)
    ds = ds.assign_coords(idx=row.idx, task=row.idx)
    return (
        ds[BANDS]
        .isel(time=0)
        .mean()
    )


def get_best_item(item: ItemSearch, sample_date: datetime):
    time = get_closest_datetime(item, sample_date)
    cloud_cover = get_eo_cover(item)
    return cloud_cover, time

def apply_get_best_item(sample_date, items: list[ItemSearch]):
    sorted_item = sorted(items, key=lambda item: get_best_item(item, sample_date))
    return sorted_item[0]

df_adjustment = pd.read_json("data/metadata/landsat-c2-l2.json")

if __name__ == "__main__":
    type_ = "validation"
    dt_fmt = "%Y-%m-%d"
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace
    )
    gdf = gpd.read_parquet(f"data/cleaned/spatial_{type_}.parquet").reset_index()
    
    logger.info("Processing bbox")
    gdf["bbox"] = gdf.geometry.apply(expand_bbox)

    gdf.sample_date = gdf.sample_date.dt.tz_localize("UTC")
    global_bounds = expand_bbox(gdf.total_bounds)
    global_start = gdf.sample_date.min().strftime(dt_fmt)
    global_end = gdf.sample_date.max().strftime(dt_fmt)
    global_time_range = f"{global_start}/{global_end}"

    logger.info(f"global_bounds: {gdf.total_bounds}")
    logger.info(f"global_start: {global_start}")
    logger.info(f"global_end: {global_end}")
    logger.info(f"global_time_range: {global_time_range}")

    items = search_stac_items(global_bounds, global_time_range)
    logger.info(f"Found {len(items)} items")

    gdf["item"] = gdf.sample_date.apply(lambda date: apply_get_best_item(date, items))
    
    # print(gdf["item"].head())

    with DaskClient(
        processes=False,
        n_workers=WORKERS,
        threads_per_worker=THREADS,
        memory_limit="3GiB",
    ) as client:
        logger.info(f"Dask client created with dashboard link: {client.dashboard_link}")
        
        # tasks = [process_row(row, df_adjustment) for _, row in gdf.iterrows()]
        tasks = [process_row_new(row, df_adjustment) for _, row in gdf.iterrows()]

        steps = 200
        splits = [(start, start + steps) for start in range(0, len(tasks), steps)]
        
        for start, end in splits:
            output_path = CACHE_DIR / f"{type_}_landsat_{start}_{end}.parquet"
            # if output_path.exists():
            #     logger.info(f"Output file {output_path} already exists. Skipping processing.")
            #     continue
            results = client.compute(tasks[start:end], sync=True)
            ds = concat_ds(results)
            try:
                out_df = ds.to_pandas()
                out_df.to_parquet(output_path, index=False)
                logger.info(f"Processed {output_path}")
            except Exception as e:
                raise