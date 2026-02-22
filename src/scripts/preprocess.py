import pandas as pd


def south_africa_season(month):
    """
    Seasonal order:
    Spring (0) > Summer (1) > Autumn (2) > Winter (3)
    """
    if month in (12, 1, 2): 
        return 1 # Summer
    elif month in (3, 4, 5):
        return 2 # Autumn
    elif month in (6, 7, 8):
        return 3 # Winter
    else:
        return 0 # Spring

def preprocess(df: pd.DataFrame):
    df["year"] = df.sample_date.dt.year
    df["weekday"] = df.sample_date.dt.weekday
    df["dayofyear"] = df.sample_date.dt.dayofyear
    df["quarter"] = df.sample_date.dt.quarter
    df["day"] = df.sample_date.dt.day
    df["month"] = df.sample_date.dt.month
    df["season"] = df.month.apply(south_africa_season)
    
    df = df.drop(["sample_date", "latitude", "longitude"], axis=1, errors="ignore")
    return df

def preprocess_original(df: pd.DataFrame):
    categorics = df.select_dtypes(object).columns

    for col in categorics:
        df[col] = pd.Categorical(df[col])
    df = df.drop(["sample_date", "latitude", "longitude"], axis=1, errors="ignore")
    return df

