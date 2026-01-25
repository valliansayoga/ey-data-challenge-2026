import pandas as pd
from pathlib import Path
from setup_logger import setup_logger
from typing_extensions import Literal
import numpy as np
import geopandas as gpd
from shapely.geometry import box

logger = setup_logger("standardise")

def standardise_data(
    filepath: str | Path, 
    targetdir: str | Path, 
    type_: Literal["train", "validation"],
    buffer_meters: int = 100
) -> None:
    targetdir = Path(targetdir)
    date_format = "%d-%m-%Y"
    
    # 1. Load and initial clean
    df = pd.read_csv(filepath, parse_dates=["Sample Date"], date_format=date_format)
    new_col_names = [col.lower().replace(" ", "_") for col in df.columns]
    df.columns = new_col_names

    # 2. Convert to GeoDataFrame (WGS84)
    gdf = gpd.GeoDataFrame(
        df, 
        geometry=gpd.points_from_xy(df.longitude, df.latitude), 
        crs="EPSG:4326"
    )

    # 3. Project to UTM for accurate buffering
    local_utm = gdf.estimate_utm_crs()
    gdf_projected = gdf.to_crs(local_utm)
    
    # Create square buffer in UTM (meters)
    gdf_projected["roi_geometry"] = gdf_projected.geometry.buffer(buffer_meters, cap_style=3)
    
    # 4. FIX: Re-project the ROIs back to WGS84 before extracting bounds
    # We create a temporary GeoSeries to handle the CRS transformation for the polygons
    roi_wgs84 = gpd.GeoSeries(gdf_projected["roi_geometry"], crs=local_utm).to_crs("EPSG:4326")
    
    # Store the bbox as a list of floats [minx, miny, maxx, maxy] in decimal degrees
    gdf["bbox"] = roi_wgs84.apply(lambda g: list(g.bounds))
    
    # 5. Save as GeoParquet
    # We keep the original point as the active geometry for the file
    targetdir.mkdir(parents=True, exist_ok=True)
    targetpath = targetdir / f"spatial_{type_}.parquet"
    
    # Note: We drop the UTM roi_geometry before saving to avoid confusion, 
    # but we can keep the WGS84 polygons if needed for visualization.
    gdf["roi_geometry"] = roi_wgs84 
    gdf.to_parquet(targetpath, index=False)
    
    logger.info(f"Spatial transformation complete. Bbox in Degrees. Saved to: {targetpath.as_posix()!r}")
    return


if __name__ == "__main__":
    targetdir = "/home/vallian/python-projects/ey-data-challenge-2026/data/cleaned"
    files = [
        {
            "filepath": "/home/vallian/python-projects/ey-data-challenge-2026/data/water_quality_training_dataset.csv",
            "targetdir": targetdir,
            "type_": "train",
        },
        {
            "filepath": "/home/vallian/python-projects/ey-data-challenge-2026/data/submission_template.csv",
            "targetdir": targetdir,
            "type_": "validation",
        },
    ]
    for item in files:
        standardise_data(**item)
