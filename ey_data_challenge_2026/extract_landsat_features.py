"""
Extract Landsat features for geospatial data using H3 aggregation and STAC API.

This script:
1. Loads a GeoDataFrame from a parquet file
2. Aggregates points by H3 cells and time periods
3. Searches for Landsat imagery with minimal cloud cover
4. Extracts band values for all points
5. Saves results to a parquet file
"""

from pathlib import Path
import h3
import geopandas as gpd
import pandas as pd
import numpy as np
import xarray as xr
from shapely import Point
from shapely.geometry import box
from pystac_client import Client
import planetary_computer as pc
import odc.stac
import truststore
from tqdm import tqdm
from setup_logger import setup_logger


# Constants
logger = setup_logger("extract_landsat_features")
METADATA_PATH = "data/metadata/landsat-c2-l2.json"
H3_RESOLUTION = 9
BANDS = ["red", "green", "blue", "nir08", "swir16", "swir22", "qa_pixel"]
SPATIAL_RESOLUTION = 30  # meters per pixel
SCALE = SPATIAL_RESOLUTION / 111320.0  # degrees per pixel for CRS:4326
BUFFER = 0.2  # degrees
BAD_BITS = (
    (1 << 0)  # fill
    | (1 << 1)  # dilated cloud
    | (1 << 2)  # cirrus
    | (1 << 3)  # cloud
    | (1 << 4)  # cloud shadow
    | (1 << 5)  # snow
)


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


def create_h3_aggregation(gdf, resolution=H3_RESOLUTION):
    """Create H3 cells and aggregate coordinates by H3 and month."""
    gdf["h3"] = gdf.apply(
        lambda r: h3.latlng_to_cell(r.latitude, r.longitude, resolution), axis=1
    )
    gdf["month"] = gdf.sample_date.dt.to_period("M")

    queries = (
        gdf.groupby(["h3", "month"], sort=False)
        .agg({"latitude": "mean", "longitude": "mean"})
        .reset_index()
    )

    queries["point"] = queries.apply(lambda r: Point(r.longitude, r.latitude), axis=1)
    queries["start_time"] = queries.month.dt.start_time.dt.strftime("%Y-%m-%d")
    queries["end_time"] = queries.month.dt.end_time.dt.strftime("%Y-%m-%d")
    queries["time_range"] = queries["start_time"] + "/" + queries["end_time"]

    return queries


def search_landsat_items(queries, catalog):
    """Search for Landsat imagery with minimal cloud cover."""
    item_found = []

    for i, row in tqdm(queries.iterrows(), total=len(queries), desc="Searching STAC"):
        point = row.point
        time_range = row.time_range

        search = catalog.search(
            collections=["landsat-c2-l2"],
            intersects=point,
            datetime=time_range,
            query={
                "platform": {"in": ["landsat-8", "landsat-5"]},
                "eo:cloud_cover": {"lt": 25},
            },
        )
        items = sorted(search.items(), key=get_eo_cover)
        if len(items) == 0:
            item_found.append(None)
        else:
            item_found.append(items[0])

    queries["stac_item"] = item_found
    queries["eo_cover"] = queries.stac_item.apply(get_eo_cover)

    return queries


def extract_landsat_values(gdf, queries, value_adjust):
    """Extract Landsat band values for all points using optimized batch processing."""
    mapped_values = []

    for i, row_h3 in tqdm(
        queries.iterrows(), total=len(queries), desc="Extracting values"
    ):
        cell = row_h3.h3
        month = row_h3.month
        items = row_h3.stac_item

        if items is None:
            continue

        # Get all original points for this H3-month group
        relevant_original = gdf[(gdf.h3 == cell) & (gdf.month == month)]
        if len(relevant_original) == 0:
            continue

        # Calculate bounding box for all points
        lons = np.array([geom.x for geom in relevant_original.geometry])
        lats = np.array([geom.y for geom in relevant_original.geometry])
        indices = relevant_original.index.values

        bbox_geom = box(
            lons.min() - BUFFER,
            lats.min() - BUFFER,
            lons.max() + BUFFER,
            lats.max() + BUFFER,
        )

        # Load only the bounding box region
        ds = odc.stac.load(
            [items],
            bands=BANDS,
            patch_url=pc.sign,
            crs="EPSG:4326",
            resolution=SCALE,
            chunks={"x": 2048, "y": 2048},
            bbox=bbox_geom.bounds,
        )

        # Apply QA mask to entire dataset ONCE
        qa = ds.qa_pixel
        clear_mask = (qa & BAD_BITS) == 0
        ds_clean = ds.where(clear_mask)

        # Apply value adjustments to entire dataset ONCE
        for name in BANDS:
            adjust = value_adjust[value_adjust.name == name]
            if adjust.empty:
                continue
            adjust = adjust.iloc[0]
            scale_val, nodata, offset = (
                adjust.scale.item(),
                adjust.nodata.item(),
                adjust.offset.item(),
            )
            ds_clean[name] = (
                ds_clean[name].where(ds_clean[name] != nodata, np.nan) * scale_val
                + offset
            )

        # Vectorized selection for ALL points at once
        ds_points = ds_clean.interp(
            longitude=xr.DataArray(lons, dims="point_id"),
            latitude=xr.DataArray(lats, dims="point_id"),
            method="nearest",
        )

        # Assign the original indices as a coordinate
        ds_points = ds_points.assign_coords(idx=("point_id", indices))

        # Convert to dataframe
        df = ds_points[BANDS].to_dataframe()
        df = df.reset_index()
        df = df.drop(columns=["point_id"], errors="ignore")

        mapped_values.append(df)

    if not mapped_values:
        return pd.DataFrame()

    mapped_df = pd.concat(mapped_values, ignore_index=False)
    return mapped_df


def main(source_file, output_dir):
    """
    Main function to extract Landsat features from geospatial data.

    Args:
        source_file: Path to input parquet file with geospatial data
        output_dir: Directory to save output parquet file
    """
    # Generate output filename based on source file
    source_path = Path(source_file)
    type_ = "train" if "train" in source_path.stem else "validation"
    output_filename = f"{type_}_landsat.parquet"
    output_path = Path(output_dir) / output_filename

    # Check if output file already exists
    if output_path.exists():
        logger.info(f"Output file already exists, skipping: {output_path}")
        return

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Processing: {source_file}")
    logger.info(f"Output will be saved to: {output_path}")

    # Load metadata
    value_adjust = pd.read_json(METADATA_PATH)

    # Load GeoDataFrame
    logger.info("Loading GeoDataFrame...")
    gdf = gpd.read_parquet(source_file)

    # Create H3 aggregation
    logger.info("Creating H3 aggregation...")
    queries = create_h3_aggregation(gdf)
    logger.info(f"Created {len(queries)} H3-month queries")

    # Initialize STAC catalog
    logger.info("Initializing STAC catalog...")
    truststore.inject_into_ssl()
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace
    )

    # Search for Landsat items
    logger.info("Searching for Landsat imagery...")
    queries = search_landsat_items(queries, catalog)
    found_count = queries.stac_item.notna().sum()
    logger.info(f"Found imagery for {found_count}/{len(queries)} queries")

    # Extract Landsat values
    logger.info("Extracting Landsat band values...")
    mapped_df = extract_landsat_values(gdf, queries, value_adjust)

    if mapped_df.empty:
        logger.info("No data extracted. Output file not created.")
        return

    # Save to parquet
    logger.info(f"Saving results to {output_path}...")
    mapped_df.to_parquet(output_path, index=False)
    logger.info(f"Successfully saved {len(mapped_df)} records to {output_path}")


if __name__ == "__main__":
    SOURCE_DIR = Path("data/cleaned")
    types = ["validation", "train"]
    for type_ in types:
        file = SOURCE_DIR / f"spatial_{type_}.parquet"
        main(source_file=file, output_dir="data/raw_features")
