import geopandas as gpd
from pathlib import Path
import pandas as pd
from setup_logger import setup_logger
import numpy as np
from typing_extensions import Literal

logger = setup_logger("concat_features")


def concat_files(filepaths: list[Path]) -> None:
    gdfs = [gpd.read_parquet(path) for path in filepaths]
    crs = gdfs[0].crs
    gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs=crs)
    gdf.idx = gdf.idx.astype(np.int32)
    return gdf

def select_relevant_columns(
    gdf: gpd.GeoDataFrame,
    output_path: str | Path,
    relevant_columns: list[str],
) -> None:
    """
    1. Load files
    2. Concat data
    3. Select only relevant columns
    4. Save into a dir 
    
    If train, load glob files, if validation directly load
    I need
    - Dir location (train), filename (validation) (alternatively the GPD directly)
    - Output filename
    - Relevant columns to keep

    """
    output_path = Path(output_path)
    if output_path.exists():
        logger.warning(f"{output_path.as_posix()!r} already exists. Delete it first.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    gdf[relevant_columns].to_parquet(output_path)
    logger.info(f"Saved file to {output_path.as_posix()!r}")
    return

def main(
    type_: Literal["train", "validation"],
    relevant_columns: list[str],
    output_path: str | Path,
    filepath: str | Path | None = None,
    filedir: str | Path | None = None,
    glob_pattern: str | None = None,
) -> None:
    if type_ == "train":
        if glob_pattern is None and filedir is not None:
            msg = "Must provide glob_pattern and filedir for train!"
            logger.error(msg)
            raise ValueError(msg)

        filepaths = sorted(Path(filedir).glob(glob_pattern))
        gdf = concat_files(filepaths)
    elif type_ == "validation":
        gdf = gpd.read_parquet(filepath)
    select_relevant_columns(gdf, output_path, relevant_columns)



if __name__ == "__main__":
    outputdir = Path("data/ready_to_join")
    filedir = Path("data/final_features")

    for type_ in ["train", "validation"]:
        kwargs = [
            {
                "type_": type_,
                "relevant_columns": [
                    'idx', 'blue', 'green', 'red', 'nir08', 'swir16',
                    'swir22', 'ndwi', 'mndwi', 'ndvi', 'nswi', 'fai_proxy',
                    'turbidity_index', 'bsi', 'algal_index'
                ],
                "output_path": outputdir / f"{type_}_landsat.parquet",
                "filepath": filedir / f"{type_}_features_landsat.parquet",
                "filedir": filedir,
                "glob_pattern": f"{type_}_features_landsat*.parquet"
            },
        ]
        for kwarg in kwargs:
            main(**kwarg)