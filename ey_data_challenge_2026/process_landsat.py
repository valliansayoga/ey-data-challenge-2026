import pandas as pd
import numpy as np
import json
from pathlib import Path
from setup_logger import setup_logger

logger = setup_logger("cooking_landsat")
BANDS = [
    "red",
    "blue",
    "green",
    "nir08",
    "swir16",
    "swir22",
    "coastal",
    "emis",
    "emsd",
    "atran",
    "drad",
    "trad",
    "urad",
    "atmos_opacity",
    "lwir",
    "lwir11",
    "qa",
    "cdist",
    "qa_pixel",
    "qa_aerosol",
    "cloud_qa",
    "qa_radsat",
]

KEYS = [
    "scale",
    "nodata",
    "offset",
]
with open("data/metadata/landsat-c2-l2.json", "r") as f:
    metadata = json.load(f)
metadata = {m["name"]: m for m in metadata}

def scale_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for band in BANDS:
        try:
            meta = metadata.get(band)
            scale = meta.get("scale")
            offset = meta.get("offset")
            nodata = meta.get("nodata")
            if out.get(band) is not None:
                out[band] = (out[band].replace(nodata, np.nan) * scale) + offset
        except:
            print(scale, offset, nodata)
            raise
    return out

def feature_engineering(df: pd.DataFrame):
    df["ndvi"] = (df.nir08-df.red)/(df.nir08+df.red)
    df["ndmi"] = (df.nir08-df.swir16)/(df.nir08+df.swir16)
    return df

if __name__ == "__main__":
    RAW_DIR = Path("data/raw_features")
    OUT_DIR = Path("data/cooked_features")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    types = ["validation", "train"]

    for type_ in types:
        output_path = OUT_DIR / f"{type_}_landsat_spectra.parquet"
        if output_path.exists():
            logger.info(f"{output_path.as_posix()!r} already exists!")
            continue
        if type_ == "train":
            df = pd.concat([pd.read_parquet(path) for path in RAW_DIR.glob("train_landsat_spectra_*.parquet")], ignore_index=True)
        elif type_ == "validation":
            df = pd.read_parquet(RAW_DIR / "validation_landsat_spectra.parquet")
        out = scale_data(df)
        out = feature_engineering(out)
        out.to_parquet(output_path, index=False)