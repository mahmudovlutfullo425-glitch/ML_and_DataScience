import pandas as pd

df = pd.read_csv(
    "data/raw/insurance_data.csv"
)

df.drop_duplicates(inplace=True)

df.fillna(
    df.mean(numeric_only=True),
    inplace=True
)

df.to_csv(
    "data/processed/clean_data.csv",
    index=False
)

print("Preprocessing completed")