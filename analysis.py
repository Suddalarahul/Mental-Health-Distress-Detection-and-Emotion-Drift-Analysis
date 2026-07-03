# ===============================
# IMPORTS
# ===============================
import pandas as pd
import matplotlib.pyplot as plt

# ===============================
# PATH
# ===============================
DATA_PATH = r"C:\Users\sribh\Downloads\Rahul_outputs\raw_with_predictions_and_emotions.csv"

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(DATA_PATH)
print("Total records loaded:", len(df))

# ===============================
# CLEAN MONTH COLUMN
# ===============================
df["month"] = df["month"].astype(str).str.lower().str.strip()
df["year"] = df["year"].astype(int)

# ===============================
# MAP MONTH TO NUMBER
# ===============================
month_map = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12
}

df["month_short"] = df["month"].str[:3]
df["month_num"] = df["month_short"].map(month_map)

# Drop invalid rows
df = df.dropna(subset=["month_num"])

# ===============================
# CREATE DATE COLUMN
# ===============================
df["date"] = pd.to_datetime(
    dict(year=df["year"], month=df["month_num"], day=1)
)

print("Date range:", df["date"].min(), "to", df["date"].max())

# ===============================
# EMOTION COLUMNS
# ===============================
emotion_cols = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise"
]

# ===============================
# MONTH-WISE EMOTION AGGREGATION
# ===============================
monthly_emotions = (
    df
    .groupby("date")[emotion_cols]
    .mean()
    .reset_index()
)

print("\nMonthly emotion aggregation sample:")
print(monthly_emotions.head())

# ===============================
# PLOT: EMOTION DRIFT OVER TIME
# ===============================
plt.figure(figsize=(14, 7))

for emo in emotion_cols:
    plt.plot(
        monthly_emotions["date"],
        monthly_emotions[emo],
        label=emo.capitalize()
    )

plt.title("Emotion Drift Over Time (2019–2022)", fontsize=14)
plt.xlabel("Time")
plt.ylabel("Average Emotion Intensity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ===============================
# YEAR-WISE EMOTION AGGREGATION
# ===============================
yearly_emotions = (
    df
    .groupby("year")[emotion_cols]
    .mean()
    .reset_index()
)

print("\nYear-wise emotion aggregation:")
print(yearly_emotions)

# ===============================
# PLOT: YEAR-WISE EMOTION DRIFT
# ===============================
yearly_emotions.set_index("year").plot(
    kind="bar",
    figsize=(14, 6)
)

plt.title("Year-wise Emotion Drift (2019–2022)", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Average Emotion Intensity")
plt.grid(axis="y")
plt.tight_layout()
plt.show()

print("\n✅ Emotion Drift Analysis Completed Successfully")
