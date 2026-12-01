import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/cleaned_weather.csv")
OUTPUT_PATH = Path("data/processed/weather_cleaned.csv")

FEATURES = ["p", "T", "rh", "wv", "rain"]

print("Loading original weather dataset...")

df = pd.read_csv(RAW_PATH)
df["date"] = pd.to_datetime(df["date"])

print("Original shape:", df.shape)

# 1. Remove exact duplicate rows
df = df.drop_duplicates().copy()

# 2. Sort chronologically
df = df.sort_values("date").set_index("date")

# 3. Replace invalid wind speed sentinel
df["wv"] = df["wv"].replace(-9999, float("nan"))

# 4. Create complete 10-minute timeline
full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="10min"
)

df = df.reindex(full_index)
df.index.name = "date"

# 5. Interpolate only isolated missing wind-speed observations
missing = df["wv"].isna()
groups = (missing != missing.shift()).cumsum()
missing_run_length = missing.groupby(groups).transform("sum")

isolated_missing = missing & (missing_run_length == 1)

interpolated_wv = df["wv"].interpolate(method="time")
df.loc[isolated_missing, "wv"] = interpolated_wv.loc[isolated_missing]

print("Isolated wind-speed values interpolated:",
      int(isolated_missing.sum()))

# 6. Report unresolved missing values
print("\nMissing values after cleaning:")
print(df[FEATURES].isna().sum())

# 7. Save cleaned data without filling the nine-observation gap
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df.reset_index().to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved:", OUTPUT_PATH)
print("Final shape:", df.shape)

print("\nDate range:")
print(df.index.min(), "to", df.index.max())

print("\nWind speed summary:")
print(df["wv"].describe())

print("\nPreprocessing completed.")
