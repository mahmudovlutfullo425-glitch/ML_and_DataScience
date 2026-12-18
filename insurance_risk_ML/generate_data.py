import pandas as pd
import numpy as np

np.random.seed(42)

n = 10000

df = pd.DataFrame({
    "Age": np.random.randint(18, 70, n),
    "Income": np.random.randint(1000, 10000, n),
    "DrivingExperience": np.random.randint(0, 40, n),
    "CarsOwned": np.random.randint(1, 5, n),
    "PreviousClaims": np.random.randint(0, 6, n)
})

risk = (
    (70 - df["Age"]) * 0.05 +
    df["PreviousClaims"] * 1.5 +
    (5 - np.minimum(df["DrivingExperience"], 5)) * 0.4
)

probability = 1 / (1 + np.exp(-risk / 5))

df["Claim"] = np.random.binomial(1, probability)

df.to_csv(
    "data/raw/insurance_data.csv",
    index=False
)

print("Dataset generated")