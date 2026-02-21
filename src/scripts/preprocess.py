import pandas as pd


def preprocess(df: pd.DataFrame):
    df = df.drop("sample_date", axis=1)
    return df

def preprocess_original(df: pd.DataFrame):
    categorics = df.select_dtypes(object).columns

    for col in categorics:
        df[col] = pd.Categorical(df[col])
    df = df.drop("sample_date", axis=1)
    return df

