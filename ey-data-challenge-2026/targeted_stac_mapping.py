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
    data_count = gdf.shape[0]

    # Storage for search results
    stac_items = []

    logger.info(f"Starting STAC search for {len(gdf)} points...")

    for idx, row in tqdm(gdf.iterrows(), total=len(gdf)):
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
                "idx": idx,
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


def extract_spectral_features(gdf, chunks={"x": 32, "y": 32}):
    """
    Loads small patches around each sample point and scales the data.
    """
    # Define common band names to align Landsat 7 and Landsat 8
    # odc-stac automatically maps these aliases for landsat-c2-l2
    bands = ["blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel"]

    extracted_data = []

    logger.info("Starting lazy-load of spectral patches...")

    for idx, row in tqdm(gdf.iterrows(), total=gdf.shape[0], leave=False):
        # 1. Retrieve the Pystac Item (Assuming you kept it or use ID to fetch)
        # For efficiency, we load only the ROI (bbox) defined in Phase 1
        ds = stac_load(
            [row["stac_item_obj"]],  # The pystac.Item from Phase 2
            bands=bands,
            bbox=row["bbox"],
            resolution=30,  # Landsat native resolution
            chunks=chunks,  # Enables Dask
            groupby="id",
        ).squeeze()

        # 2. Apply Landsat Collection 2 Scaling
        # Surface Reflectance = (DN * 0.0000275) - 0.2
        # We handle this lazily with xarray/dask
        spectral = ds.drop_vars("qa_pixel")
        scaled = (spectral.astype(float) * 0.0000275 - 0.2).clip(0, 1)

        # 3. Spatial Aggregation
        # Instead of one pixel, take the median of your buffer to reduce noise
        # This is where Dask triggers the actual 'compute' for this specific crop
        patch_in_memory = scaled.compute()

        # 2. Now calculate the median across spatial dimensions
        # Xarray will now use standard numpy.nanmedian behind the scenes
        stats = patch_in_memory.median(dim=["x", "y"])

        # 4. Store as dictionary for merging
        feat_dict = stats.to_dict()["data_vars"]
        # Flatten dictionary values from {'value': 0.12} to 0.12
        feat_dict = {k: v["data"] for k, v in feat_dict.items()}
        extracted_data.append(feat_dict)

    # 5. Final Merge
    features_df = pd.DataFrame(extracted_data)
    final_gdf = pd.concat([gdf.reset_index(drop=True), features_df], axis=1)

    return final_gdf


def calculate_indices_and_clean(ds: xr.Dataset) -> xr.Dataset:
    # 1. Properly apply the mask using Bitwise logic
    # We want: NOT Fill (bit 0), NOT Cloud (bit 3), and NOT Shadow (bit 4)
    # Binary: 1 (bit 0) + 8 (bit 3) + 16 (bit 4) = 25
    mask = (ds.qa_pixel & 25) == 0

    # Scale and apply mask
    scaled = (ds.drop_vars("qa_pixel").astype(float) * 0.0000275 - 0.2).clip(0, 1)
    cleaned = scaled.where(mask)

    # 2. Calculate Indices
    # Using Landsat 8/7 standard band names mapped by odc-stac
    cleaned["ndwi"] = (cleaned.green - cleaned.nir08) / (cleaned.green + cleaned.nir08)
    cleaned["mndwi"] = (cleaned.green - cleaned.swir16) / (
        cleaned.green + cleaned.swir16
    )
    cleaned["ndvi"] = (cleaned.nir08 - cleaned.red) / (cleaned.nir08 + cleaned.red)

    # 3. Add Algal proxy (often NIR/Red ratio)
    cleaned["algal_index"] = cleaned.nir08 / cleaned.red

    return cleaned


def finalize_dataset(gdf, chunks={"x": 32, "y": 32}):
    # Define the bands we expect to extract
    expected_bands = [
        "blue",
        "green",
        "red",
        "nir08",
        "swir16",
        "swir22",
        "ndwi",
        "mndwi",
        "ndvi",
        "algal_index",
    ]

    # Pre-emptively drop these if they already exist in gdf
    existing_overlap = [c for c in expected_bands if c in gdf.columns]
    if existing_overlap:
        logger.info(f"Dropping existing spectral columns: {existing_overlap}")
        gdf = gdf.drop(columns=existing_overlap)

    final_features = []

    for idx, row in gdf.iterrows():
        # Load from Phase 3 logic
        ds = stac_load(
            [row["stac_item_obj"]],
            bands=["blue", "green", "red", "nir08", "swir16", "qa_pixel"],
            bbox=row["bbox"],
            resolution=30,
            chunks=chunks,
        ).squeeze()

        # Apply the logic from above
        processed_ds = calculate_indices_and_clean(ds)

        # Aggregate (Spatial Mean)
        # We use mean() here because indices are ratios; median is also fine
        stats = processed_ds.mean(dim=["x", "y"]).compute()

        # Convert to dictionary and handle NaNs if the whole area was masked
        row_features = {k: float(v) for k, v in stats.data_vars.items()}
        final_features.append(row_features)

    # Merge back to original ground truth
    features_df = pd.DataFrame(final_features)
    return pd.concat([gdf.reset_index(drop=True), features_df], axis=1)


def process_file(filepath: str | Path, output_path: str | Path) -> None:
    # Phase 2: STAC Search
    gdf_with_stac = search_satellite_imagery(filepath, days_delta=60)

    # Phase 3: Extract Spectral Features
    gdf_with_spectral = extract_spectral_features(gdf_with_stac)

    # Phase 4: Calculate Indices and Clean Data
    final_gdf = finalize_dataset(gdf_with_spectral)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = final_gdf.drop(columns=["stac_item_obj"])
    df_to_save.to_parquet(output_path, index=False)
    logger.info(f"Saved to {output_path.as_posix()!r}")
    return


def main() -> None:
    type_ = "train"

    if type_ == "train":
        paths = Path("data/cleaned/")
        files = sorted(paths.glob("spatial_train_split_*.parquet"))

        for i, gdf_path in enumerate(files, start=1):
            output_path = Path(f"data/final_features/train_features_{i}.parquet")
            if output_path.exists():
                logger.info(f"{gdf_path.as_posix()!r} already exists. Delete it first to reprocess.")
                continue
            process_file(gdf_path, output_path)
        return

    else:
        gdf_path = Path("data/cleaned/spatial_validation.parquet")
        output_path = Path("data/final_features/validation_features.parquet")
        process_file(gdf_path, output_path)


if __name__ == "__main__":
    main()
