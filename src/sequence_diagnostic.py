import pandas as pd

DATA_PATH = "data/processed/weather_cleaned.csv"

FEATURES = ["p", "T", "rh", "wv", "rain"]

INPUT_STEPS = 144
OUTPUT_STEPS = 6

df = pd.read_csv(DATA_PATH, parse_dates=["date"])
df = df.set_index("date")

# A valid row must contain all five features
valid_mask = df[FEATURES].notna().all(axis=1)

# Identify continuous segments of complete observations
segment_id = (valid_mask != valid_mask.shift()).cumsum()

valid_df = df.loc[valid_mask].copy()
valid_df["segment_id"] = segment_id.loc[valid_mask]

print("\n===== SEQUENCE READINESS =====")
print("Complete observations:", len(valid_df))
print("Missing/incomplete timestamps:", int((~valid_mask).sum()))

print("\n===== CONTINUOUS SEGMENTS =====")

segments = []

for segment, group in valid_df.groupby("segment_id"):
    length = len(group)
    possible = max(0, length - INPUT_STEPS - OUTPUT_STEPS + 1)

    segments.append({
        "segment": int(segment),
        "observations": length,
        "possible_sequences": possible,
        "start": group.index.min(),
        "end": group.index.max()
    })

for item in segments:
    print(item)

print("\n===== TOTAL =====")
print("Number of continuous segments:", len(segments))
print(
    "Total possible sequences:",
    sum(s["possible_sequences"] for s in segments)
)
