import pandas as pd
import requests
from urllib.parse import urljoin
from typing_extensions import Any
import truststore
import pandas as pd
from setup_logger import setup_logger
from pathlib import Path


truststore.inject_into_ssl()
base_url = "https://planetarycomputer.microsoft.com"
logger = setup_logger("raster_medatada")

KEYS = [
    "unit",
    "scale",
    "nodata",
    "data_type",
    "spatial_resolution",
    "offset",
]

def get_collection(collection_name: str) -> dict[str, Any]:
    collection_url = f"api/stac/v1/collections/{collection_name}/"
    url = urljoin(base_url, collection_url)
    response = requests.get(url)
    
    if response.status_code != 200:
        logger.info(f"No collection found withs status code: {response.status_code}")
        return None
    
    return response.json()

def get_asset_details(collection: dict) -> pd.DataFrame:
    details = []
    assets = collection.get("item_assets", collection.get("cube:variables"))

    if assets is None:
        logger.info("No asset found!")
        return
    
    for asset_name, asset_detail in assets.items():
        temp = {}
        temp["name"] = asset_name
        band_desc = asset_detail.get("raster:bands")
        if band_desc is None: continue

        for key in KEYS:
            if isinstance(band_desc, list):
                band_desc = band_desc[0]
            value = band_desc.get(key)

            if key == "scale" and value is None:
                value = 1
            elif key == "offset" and value is None:
                value = 0
            temp[key] = value
        details.append(temp)
    return pd.DataFrame(details)


def get_scales_offsets(metadata: pd.DataFrame) -> pd.DataFrame:
    grouper = ["scale", "nodata", "spatial_resolution", "offset"]
    out = (
        metadata
        .groupby(grouper, dropna=False)["name"]
        .agg(list)
        .reset_index(name="names")
    )
    return out

def get_metadata(collection_name: str) -> pd.DataFrame:
    collection = get_collection(collection_name)
    metadata = get_asset_details(collection)
    return metadata

if __name__ == "__main__":
    collection_name = "landsat-c2-l2"

    OUT_DIR = Path("data/metadata")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUT_DIR / f"{collection_name}.json"
    if output_path.exists():
        logger.info(f"File {output_path.as_posix()!r} already exists. Please delete it first.")
    else:
        metadata = get_metadata(collection_name)
        metadata.to_json(output_path, orient="records", index=False, indent=2)
        # out = get_scales_offsets(metadata)
        # out.to_json(output_path, orient="records", index=False, indent=2)
        logger.info(f"File saved to {output_path.as_posix()!r}")