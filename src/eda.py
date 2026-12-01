import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = "data/processed/weather_cleaned.csv"
REPORT_DIR = Path("reports/eda")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.set_index("date")

FEATURES = ["p", "T", "rh", "wv", "rain"]

# Exclude incomplete observations from statistical analysis
valid = df[FEATURES].dropna()

print("\n===== DATASET OVERVIEW =====")
print("Shape:", df.shape)
print("Date range:", df.index.min(), "to", df.index.max())
print("Complete observations:", len(valid))

print("\n===== DESCRIPTIVE STATISTICS =====")
print(valid.describe().round(3))

print("\n===== MISSING VALUES =====")
print(df[FEATURES].isna().sum())

print("\n===== MONTHLY TEMPERATURE =====")
print(valid["T"].resample("ME").agg(
    ["mean", "min", "max"]
).round(2))

# 1. Temperature over time
plt.figure(figsize=(14, 5))
plt.plot(df.index, df["T"], linewidth=0.5)
plt.title("Temperature Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.tight_layout()
plt.savefig(REPORT_DIR / "temperature_over_time.png", dpi=150)
plt.close()

# 2. Distribution of selected variables
for feature in FEATURES:
    plt.figure(figsize=(8, 4))
    valid[feature].hist(bins=50)
    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{feature}_distribution.png", dpi=150)
    plt.close()

# 3. Correlation heatmap
correlation = valid[FEATURES].corr()

plt.figure(figsize=(8, 6))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(FEATURES)), FEATURES)
plt.yticks(range(len(FEATURES)), FEATURES)
plt.title("Weather Feature Correlation")

for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        plt.text(j, i, f"{correlation.iloc[i, j]:.2f}",
                 ha="center", va="center")

plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=150)
plt.close()

# 4. Daily average temperature
daily_temp = valid["T"].resample("D").mean()

plt.figure(figsize=(14, 5))
plt.plot(daily_temp.index, daily_temp)
plt.title("Daily Average Temperature")
plt.xlabel("Date")
plt.ylabel("Average Temperature")
plt.tight_layout()
plt.savefig(REPORT_DIR / "daily_average_temperature.png", dpi=150)
plt.close()

print("\nEDA completed.")
print("Charts saved in:", REPORT_DIR)
