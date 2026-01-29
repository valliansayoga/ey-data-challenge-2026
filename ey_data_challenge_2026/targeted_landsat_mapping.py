import rioxarray
import pystac_client
import planetary_computer as pc
from datetime import timedelta
from setup_logger import setup_logger
from pathlib import Path
import geopandas as gpd
import pandas as pd
from odc.stac import stac_load
import truststore
import numpy as np
import time
from datetime import datetime
from pystac_client import ItemSearch
from typing_extensions import Self, Any
from tqdm import tqdm
from rasterio.errors import NotGeoreferencedWarning
import warnings

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

truststore.inject_into_ssl()
logger = setup_logger("stac_search")

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=pc.sign_inplace,
)
class StacSearch:
    """
    1. Melakukan catalog search (bbox, time window, query dict)
    2. Load items
    3. Clean items from stac
    4. Method to expand bbox
    5. Method time window expander
    """

    def __init__(
        self,
        idx: int,
        bbox: list[float],
        sample_date: str | datetime,
        extra_configs: dict[str, Any] = None,
    ):
        truststore.inject_into_ssl()
        self.idx = idx
        self.catalog = globals().get("catalog")
        self.bbox = bbox  # [minlon, minlat, maxlon, maxlat]
        self.sample_date = (
            sample_date
            if isinstance(sample_date, str)
            else sample_date.strftime("%Y-%m-%d")
        )
        self.extra_configs = extra_configs if extra_configs is not None else {}
        self.time_range = f"{sample_date}/{sample_date}"

    def search(self, expand_bbox: bool = True, expand_time_range: bool = True) -> Self:
        if expand_time_range:
            self.expand_time_range(self.extra_configs.get("days_delta", 15))

        time_range = self.time_range

        if expand_bbox:
            self.expand_bbox(self.extra_configs.get("degree", 0.15))

        bbox = self.bbox

        search = self.catalog.search(
            collections=self.extra_configs.get("collections"),
            bbox=bbox,
            datetime=time_range,
            query=self.extra_configs.get("query"),
        )
        items = list(search.items())
        if items == []:
            logger.debug(
                f"No item found for time range: {time_range!r} and bbox: {bbox!r}"
            )
            return self

        best_item = sorted(items, key=self.sort_best_item)[0]
        self.catalog.clear_items()
        self.item = best_item
        return self

    def expand_bbox(self, degree: float = 0.0) -> list[float]:
        minlon = self.bbox[0] - (degree / 2)
        minlat = self.bbox[1] - (degree / 2)
        maxlon = self.bbox[0] + (degree / 2)
        maxlat = self.bbox[1] + (degree / 2)
        return [minlon, minlat, maxlon, maxlat]

    def expand_time_range(self, days_delta: int) -> str:
        start = datetime.fromisoformat(self.sample_date) - timedelta(days=days_delta)
        end = datetime.fromisoformat(self.sample_date) + timedelta(days=days_delta)
        self.time_range = f"{start.strftime('%Y-%m-%d')}/{end.strftime('%Y-%m-%d')}"
        return self

    def sort_best_item(self, item: ItemSearch) -> ItemSearch:
        return abs(
            (
                item.datetime.replace(tzinfo=None)
                - datetime.fromisoformat(self.sample_date)
            ).total_seconds()
        )

    def export(self) -> dict[str, ItemSearch | str]:
        return {"idx": self.idx, "item": getattr(self, "item", None), "bbox": self.bbox}


class StacLoad:
    """
    Need index
    1. Load item (bands, bbox, resolution, chunk size, item)
    2. No need to calculate indices
    3. Cloud / water masking
    4. Bbox value band aggregation (mean / median)
    5. Export index, and extracted aggregated masked raw values
    """

    BIT_FLAGS = {  # To mask pixels
        "fill": 1 << 0,
        "dilated_cloud": 1 << 1,
        "cirrus": 1 << 2,
        "cloud": 1 << 3,
        "shadow": 1 << 4,
        "snow": 1 << 5,
        "clear": 1 << 6,
        "water": 1 << 7,
    }

    def __init__(
        self,
        idx: int,
        item: ItemSearch,
        bands: list[str],
        bbox: list[float],
        resolution: int,
        chunks: dict = {"x": 32, "y": 32},
        extra_configs: dict[str, Any] = None,
    ):
        self.idx = idx
        self.bands = bands
        self.bbox = bbox
        self.resolution = resolution
        self.chunks = chunks
        self.item = item
        self.extra_configs = extra_configs if extra_configs is not None else {}

    def load(self) -> Self:
        scale = self.resolution / 111320.0  # degrees per pixel for CRS:4326
        if self.item is None:
            logger.debug("Item is None, can not load item.")
            return self
        dataset = stac_load(
            [self.item],
            bands=self.bands,
            bbox=self.bbox,
            resolution=scale,
            chunks=self.chunks,
            crs="EPSG:4326",
            patch_url=pc.sign,
        )
        self.dataset = dataset.isel(time=0, drop=True)  # or band=0 if applicable
        return self

    def mask(self):
        to_mask = self.dataset[self.extra_configs.get("to_mask")]
        final_mask = np.zeros_like(to_mask)

        for flag in self.extra_configs.get("flags_list", list(self.BIT_FLAGS.keys())):
            bit = self.BIT_FLAGS.get(flag)
            if bit is None:
                continue
            flag_mask = np.bitwise_and(to_mask, bit)
            final_mask = final_mask | flag_mask

        self.final_mask = final_mask > 0
        return self

    def mask_dataset(self):
        self.mask()
        self.clean_dataset = self.dataset.where(~self.final_mask)
        return self


def search_satellite_imagery(
    gdf_path: str | Path, search_configs: dict[str, Any] | None = None
):
    """Search Class sudah diimplement, tinggal export search jadi DICT"""
    stac_items = []
    if search_configs is None:
        search_configs = {}

    gdf = gpd.read_parquet(gdf_path)
    data_count = len(gdf)

    for idx, row in tqdm(gdf.iterrows(), total=len(gdf), desc="Searching", leave=False):
        searcher = StacSearch(
            idx=idx,
            bbox=row.bbox,
            sample_date=row.sample_date,
            extra_configs=search_configs,
        )
        search = searcher.search(
            expand_time_range=search_configs.get("expand_time_range", False),
            expand_bbox=search_configs.get("expand_bbox", False),
        )
        stac_items.append(search.export())

    results_df = pd.DataFrame([item if item else {} for item in stac_items])

    empty_count = data_count - len(results_df)
    empty_percentage = empty_count / data_count

    logger.info(f"Search complete. Found imagery for {len(gdf)} samples.")
    logger.info(f"Empty count: {empty_count} ({empty_percentage:.2%})")
    return results_df


def load_satellite_imagery(
    df: pd.DataFrame,
    bands: list[str],
    load_configs: dict[str, Any],
    chunks: dict[str, int],
    resolution: int,
):
    features = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Loading"):
        loader = StacLoad(
            idx=row["idx"],
            item=row["item"],
            bbox=row["bbox"],
            bands=bands,
            resolution=resolution,
            extra_configs=load_configs,
            chunks=chunks,
        )
        loader.load()
        dataset = getattr(loader, "clean_dataset", getattr(loader, "dataset", None))

        if dataset is None:
            logger.debug(f"Skipping empty item for index: {row['idx']}")
            continue

        dataset = dataset.compute()

        stats = dataset.median(dim=["latitude", "longitude"]) # TODO: ubah dim jadi variable tergantung collection
        row_features = {
            k: float(v) for k, v in stats.data_vars.items()
        }  # Assign idx after this
        row_features["idx"] = row["idx"]
        features.append(row_features)
        del loader
    return pd.DataFrame(features)


def process_file(
    filepath: str | Path,
    output_path: str | Path,
    search_configs: dict[str, Any],
    load_configs: dict[str, Any],
    chunks: dict[str, int],
    resolution: int,
    bands: list[float],
) -> None:
    df_item = search_satellite_imagery(filepath, search_configs=search_configs)
    satellite_features = load_satellite_imagery(
        df_item,
        bands=bands,
        load_configs=load_configs,
        chunks=chunks,
        resolution=resolution,
    )
    satellite_features.to_parquet(output_path, index=False)
    logger.info(f"Saved to {output_path.as_posix()!r}")
    return


def main() -> None:
    truststore.inject_into_ssl()
    types = ["validation", "train"]
    OUTPUT_DIR = Path("data/raw_features")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    srch_cfgs = [
        {
            "name": "landsat_spectra",
            "collections": ["landsat-c2-l2"],
            "query": {
                "platform": {"in": ["landsat-7", "landsat-8"]},
                "eo:cloud_cover": {"lt": 15},
            },
            "bands": [
                "blue",
                "green",
                "red",
                "nir08",
                "swir16",
                "swir22",
            ],
            "resolution": 30,
            "expand_time_range": True,
            "expand_bbox": True,
            "days_delta": 90,
        }
    ]

    load_configs = {"to_mask": "qa_pixel"}
    chunks = {"x": 2048, "y": 2048}

    for search_configs in srch_cfgs:
        for type_ in types:
            if type_ == "train":
                paths = Path("data/cleaned/")
                files = sorted(paths.glob("spatial_train_split_*.parquet"))

                for i, gdf_path in enumerate(files, start=1):
                    output_path = Path(
                        OUTPUT_DIR / f"train_{search_configs['name']}_{i}.parquet"
                    )
                    if output_path.exists():
                        logger.warning(
                            f"{gdf_path.as_posix()!r} already exists. Delete it first to reprocess."
                        )
                        continue
                    process_file(
                        filepath=gdf_path,
                        output_path=output_path,
                        search_configs=search_configs,
                        load_configs=load_configs,
                        chunks=chunks,
                        resolution=search_configs["resolution"],
                        bands=search_configs["bands"],
                    )
                    time.sleep(60)
                return

            else:
                gdf_path = Path("data/cleaned/spatial_validation.parquet")
                output_path = Path(
                    OUTPUT_DIR / f"validation_{search_configs['name']}.parquet"
                )
                if output_path.exists():
                    logger.warning(
                        f"{gdf_path.as_posix()!r} already exists. Delete it first to reprocess."
                    )
                    continue
                process_file(
                    filepath=gdf_path,
                    output_path=output_path,
                    search_configs=search_configs,
                    load_configs=load_configs,
                    chunks=chunks,
                    resolution=search_configs["resolution"],
                    bands=search_configs["bands"],
                )


if __name__ == "__main__":
    main()
