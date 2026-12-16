import pandas as pd
import os

data_folder = "data"

files = [
    "cleaned_yellow_tripdata_2025-01.parquet",
    "yellow_tripdata_2025-02.parquet",
    "yellow_tripdata_2025-03.parquet",
    "yellow_tripdata_2025-04.parquet",
    "yellow_tripdata_2025-05.parquet",
    "yellow_tripdata_2025-06.parquet"
]

monthly_demand = []

for file in files:

    file_path = os.path.join(data_folder, file)

    print("\nProcessing:", file)

    # Read pickup datetime only
    df = pd.read_parquet(
        file_path,
        columns=["tpep_pickup_datetime"]
    )

    # Convert to datetime
    df["tpep_pickup_datetime"] = pd.to_datetime(
        df["tpep_pickup_datetime"],
        errors="coerce"
    )

    # Remove missing or invalid dates
    df = df.dropna(subset=["tpep_pickup_datetime"])

    # Get expected month from filename
    expected_month = file.split("-")[1].split(".")[0]
    expected_period = pd.Period(
        f"2025-{expected_month}",
        freq="M"
    )

    # Keep records belonging to the expected month
    correct_month = (
        df["tpep_pickup_datetime"].dt.to_period("M")
        == expected_period
    )

    out_of_month = (~correct_month).sum()

    df = df[correct_month].copy()

    print("Valid records in expected month:", len(df))
    print("Records outside expected month:", out_of_month)

    # Count trips per hour
    hourly_count = (
        df.set_index("tpep_pickup_datetime")
          .resample("h")
          .size()
    )

    monthly_demand.append(hourly_count)

    print("Hourly records:", len(hourly_count))

    del df

# Combine monthly hourly counts
hourly_demand = pd.concat(monthly_demand)

# Combine any duplicate timestamps safely
hourly_demand = (
    hourly_demand.groupby(level=0).sum().sort_index()
)

# Create continuous hourly timeline
hourly_demand = hourly_demand.asfreq(
    "h",
    fill_value=0
)

# Convert to DataFrame
hourly_demand = hourly_demand.reset_index()

hourly_demand.columns = [
    "pickup_hour",
    "trip_count"
]

# Save output
os.makedirs("output", exist_ok=True)

hourly_demand.to_csv(
    "output/hourly_demand.csv",
    index=False
)

print("\n========== HOURLY DEMAND DATASET ==========")

print("Shape:", hourly_demand.shape)

print("\nFirst 10 records:")
print(hourly_demand.head(10))

print("\nLast 10 records:")
print(hourly_demand.tail(10))

print("\nStatistical summary:")
print(hourly_demand["trip_count"].describe())

print("\nHourly demand dataset saved successfully!")

