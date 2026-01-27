import pystac_client
import planetary_computer
from datetime import timedelta
from tqdm import tqdm
from setup_logger import setup_logger
from pathlib import Path
import geopandas as gpd
import pandas as pd
import xarray as xr
from odc.stac import load as stac_load
import truststore
import numpy as np
import time


truststore.inject_into_ssl()
logger = setup_logger("stac_search")


def search_satellite_imagery(gdf_path: str | Path, days_delta: int = 30):
    # 1. Initialize the STAC Client
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    # Load your spatial parquet from Phase 1
    gdf = gpd.read_parquet(gdf_path)
    data_count = len(gdf)

    # Storage for search results
    stac_items = []

    logger.info(f"Starting STAC search for {len(gdf)} points...")

    for idx, row in tqdm(gdf.iterrows(), total=len(gdf)):
        if idx % 500 == 0 and idx > 0:
            time.sleep(20)
        # 2. Define temporal window
        start_date = row["sample_date"] - timedelta(days=days_delta)
        end_date = row["sample_date"] + timedelta(days=days_delta)
        time_range = (
            f"{start_date.strftime('%Y-%m-%d')}/{end_date.strftime('%Y-%m-%d')}"
        )
        # 3. Execute Search
        search = catalog.search(
            collections=["landsat-c2-l2"],
            bbox=row["bbox"],
            datetime=time_range,
            query={
                "platform": {"in": ["landsat-7", "landsat-8"]},
                "eo:cloud_cover": {"lt": 30},
            },
        )

        items = list(search.items())

        if not items:
            stac_items.append(None)
            continue

        # 4. Find the item closest to the actual sample_date
        # Landsat 7/8 may have multiple hits if the window is wide
        items.sort(
            key=lambda x: abs(
                (x.datetime.replace(tzinfo=None) - row["sample_date"]).total_seconds()
            )
        )
        best_item = items[0]

        # Store the item ID and its datetime for verification
        stac_items.append(
            {
                "idx": idx,  # IDX already respecting the parquet's index number even in the middle
                "stac_item_id": best_item.id,
                "image_date": best_item.datetime.strftime("%Y-%m-%d"),
                "cloud_cover": best_item.properties.get("eo:cloud_cover"),
                "platform": best_item.properties.get("platform"),
                "stac_item_obj": best_item,  # Store as list for odc-stac loading
            }
        )
    # 5. Merge results back to the GeoDataFrame
    results_df = pd.DataFrame([item if item else {} for item in stac_items])
    gdf = pd.concat([gdf.reset_index(drop=True), results_df], axis=1)

    # Filter out rows where no imagery was found
    gdf = gdf.dropna(subset=["stac_item_id"])

    empty_count = data_count - len(gdf)
    empty_percentage = empty_count / data_count

    logger.info(f"Search complete. Found imagery for {len(gdf)} samples.")
    logger.info(f"Empty count: {empty_count} ({empty_percentage:.2%})")
    return gdf


def extract_and_calculate_features(gdf, chunks={"x": 32, "y": 32}):
    """
    Combines Phase 3 and 4 into a single pass.
    Loads data once, scales once, masks, calculates indices, and returns.
    """
    # Define the final bands you want to keep
    target_cols = ["blue", "green", "red", "nir08", "swir16", "swir22",
                   "ndwi", "mndwi", "ndvi", "algal_index"]

    # Cleanup gdf to prevent duplicates if re-run
    gdf = gdf.drop(columns=[c for c in target_cols if c in gdf.columns], errors='ignore')

    final_features = []

    for idx, row in tqdm(gdf.iterrows(), total=len(gdf), desc="Extracting Features"):
        if idx % 500 == 0 and idx > 0:
            time.sleep(20)

        # 1. Single Load
        ds = stac_load(
            [row["stac_item_obj"]],
            bands=["blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel"],
            bbox=row["bbox"],
            resolution=30,
            chunks=chunks,
        ).squeeze()

        # 2. Single Cleaning & Index Calculation logic
        # This function (calculate_indices_and_clean) already handles scaling!
        processed_ds = calculate_indices_and_clean(ds)

        # 3. Single Aggregation (Median is more robust for water pixels)
        # Bringing into memory with compute() before stats
        local_patch = processed_ds.compute()
        stats = local_patch.median(dim=["x", "y"])

        # 4. Extract
        row_features = {k: float(v) for k, v in stats.data_vars.items()}
        final_features.append(row_features)

    features_df = pd.DataFrame(final_features)
    return pd.concat([gdf.reset_index(drop=True), features_df], axis=1)

def calculate_indices_and_clean(ds: xr.Dataset) -> xr.Dataset:
    # 1. Masking (Fill, Cloud, Shadow, Snow) - These will remain NaN
    mask = (ds.qa_pixel & 57) == 0

    # 2. Scaling
    scaled = (ds.drop_vars("qa_pixel").astype(float) * 0.0000275 - 0.2).clip(0, 1)
    # Applying the mask here ensures that "Bad Data" is NaN
    cleaned = scaled.where(mask)

    def safe_divide(numerator, denominator):
        """
        Returns numerator/denominator.
        Where denominator is 0, returns np.inf.
        Where data was masked (NaN), returns NaN.
        """
        # We only want to fill infinity where the data IS NOT NaN but denominator IS 0
        return xr.where(
            (denominator == 0) & (numerator.notnull()),
            np.inf,
            numerator / denominator
        )

    def normalized_diff(a, b):
        return safe_divide(a - b, a + b)

    # --- Standard Indices ---
    cleaned["ndwi"] = normalized_diff(cleaned.green, cleaned.nir08)
    cleaned["mndwi"] = normalized_diff(cleaned.green, cleaned.swir16)
    cleaned["ndvi"] = normalized_diff(cleaned.nir08, cleaned.red)

    # --- Advanced Water Quality Indices ---
    cleaned["nswi"] = normalized_diff(cleaned.nir08, cleaned.swir22)

    # FAI (Floating Algae Index proxy)
    cleaned["fai_proxy"] = cleaned.nir08 - ((cleaned.red + cleaned.swir16) / 2)

    # Turbidity Proxy (Red/Green Ratio)
    cleaned["turbidity_index"] = safe_divide(cleaned.red, cleaned.green)

    # BSI (Bare Soil Index)
    bsi_num = (cleaned.swir16 + cleaned.red) - (cleaned.nir08 + cleaned.blue)
    bsi_den = (cleaned.swir16 + cleaned.red) + (cleaned.nir08 + cleaned.blue)
    cleaned["bsi"] = safe_divide(bsi_num, bsi_den)

    # Algal Proxy (NIR/Red)
    cleaned["algal_index"] = safe_divide(cleaned.nir08, cleaned.red)

    return cleaned


def process_file(filepath: str | Path, output_path: str | Path) -> None:
    gdf_with_stac = search_satellite_imagery(filepath, days_delta=60)
    final_gdf = extract_and_calculate_features(gdf_with_stac)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = final_gdf.drop(columns=["stac_item_obj"])
    df_to_save.to_parquet(output_path, index=False)
    logger.info(f"Saved to {output_path.as_posix()!r}")
    return


def main() -> None:
    types = ["validation", "train"]

    for type_ in types:
        if type_ == "train":
            paths = Path("data/cleaned/")
            files = sorted(paths.glob("spatial_train_split_*.parquet"))

            for i, gdf_path in enumerate(files, start=1):
                output_path = Path(f"data/final_features/train_landsat_features_{i}.parquet")
                if output_path.exists():
                    logger.warning(f"{gdf_path.as_posix()!r} already exists. Delete it first to reprocess.")
                    continue
                process_file(gdf_path, output_path)
            return

        else:
            gdf_path = Path("data/cleaned/spatial_validation.parquet")
            output_path = Path("data/final_features/validation_landsat_features.parquet")
            if output_path.exists():
                logger.warning(f"{gdf_path.as_posix()!r} already exists. Delete it first to reprocess.")
                continue
            process_file(gdf_path, output_path)


if __name__ == "__main__":
    main()
