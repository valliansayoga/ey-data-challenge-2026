import geopandas as gpd
import pandas as pd
import pystac_client
import planetary_computer as pc
from datetime import date
import truststore
from setup_logger import setup_logger
from tqdm import tqdm


logger = setup_logger("tile_stac_search")
truststore.inject_into_ssl()

URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
catalog = pystac_client.Client.open(
    url=URL,
    modifier=pc.sign_inplace,
)
logger.info("Catalog created")
tiles = gpd.read_parquet("./data/tilings/tiles_validation.parquet")
tile_4326 = tiles.to_crs("EPSG:4326")



lat_long = (-27.2923, 28.5365) # Lat-Lon centroid location
box_size_deg = 0.15 # Surrounding box in degrees
# Calculate the Lat-Lon bounding box region
min_lon = lat_long[1]-box_size_deg/2
min_lat = lat_long[0]-box_size_deg/2
max_lon = lat_long[1]+box_size_deg/2
max_lat = lat_long[0]+box_size_deg/2
bounds = (min_lon, min_lat, max_lon, max_lat)

# bounds = tile_4326.total_bounds


logger.info(f"Bounds: {bounds}")

df = pd.read_parquet("./data/cleaned/clean_train.parquet")
periods = [
    (str(period), start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    for (period, start, end), _ in df.groupby(["yr_mo", "period_start", "period_end"])
]

def search_items(tile_geom, start, end):
    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bounds,
        datetime=f"{start}/{end}",
        query={"platform": {"in": ["landsat-7", "landsat-8"]}, "eo:cloud_cover": {"lt": 30}},
        max_items=50,
    )
    return list(search.items())

records = []

for _, tile in tqdm(tile_4326.iterrows(), total=tile_4326.shape[0]):
    for period_id, start, end in tqdm(periods):
        items = search_items(tile.geometry, start, end)
        if not items:
            logger.info(f"No item found for {period_id = } {start}/{end}")
            continue

        records.append({
            "tile_id": tile.tile_id,
            "period": period_id,
            "items": items,
        })

search_index = pd.DataFrame(records)
logger.info(search_index.head())