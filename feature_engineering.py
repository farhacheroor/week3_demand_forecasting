import pandas as pd

# Load hourly demand dataset
df = pd.read_csv("output/hourly_demand.csv")

# Convert pickup_hour into datetime
df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

# Sort data chronologically
df = df.sort_values("pickup_hour").reset_index(drop=True)

# --------------------------------
# 1. Calendar-based features
# --------------------------------

# Extract hour of the day
df["hour"] = df["pickup_hour"].dt.hour

# Extract day of the week (Monday = 0, Sunday = 6)
df["day_of_week"] = df["pickup_hour"].dt.day_of_week

# Extract day of the month
df["day"] = df["pickup_hour"].dt.day

# Extract month
df["month"] = df["pickup_hour"].dt.month

# Identify weekends
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)


# --------------------------------
# 2. Lag features
# --------------------------------

# Demand during the previous hour
df["lag_1"] = df["trip_count"].shift(1)

# Demand during the same hour yesterday
df["lag_24"] = df["trip_count"].shift(24)

# Demand during the same hour last week
df["lag_168"] = df["trip_count"].shift(168)


# --------------------------------
# 3. Rolling average feature
# --------------------------------

# Average demand during the previous 24 hours
# shift(1) prevents using the current hour's target
df["rolling_mean_24"] = (
    df["trip_count"]
      .shift(1)
      .rolling(window=24)
      .mean()
)


# --------------------------------
# 4. Remove rows with missing features
# --------------------------------

# Initial rows do not have enough historical data
df = df.dropna().reset_index(drop=True)


# --------------------------------
# 5. Save engineered dataset
# --------------------------------

df.to_csv(
    "output/engineered_demand.csv",
    index=False
)


# --------------------------------
# 6. Display results
# --------------------------------

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("\nDataset shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 records:")
print(df.head(10))

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nEngineered dataset saved successfully!")

