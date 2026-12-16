import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load hourly demand dataset
df = pd.read_csv("output/hourly_demand.csv")

# Convert pickup_hour into datetime
df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

# Extract time-based features
df["hour"] = df["pickup_hour"].dt.hour
df["day_of_week"] = df["pickup_hour"].dt.day_name()
df["month"] = df["pickup_hour"].dt.month_name()

# Set visualization style
sns.set_style("whitegrid")

# --------------------------------
# 1. Hourly demand trend
# --------------------------------

plt.figure(figsize=(15, 5))

plt.plot(
    df["pickup_hour"],
    df["trip_count"]
)

plt.title("Hourly Taxi Demand - January to June 2025")
plt.xlabel("Date")
plt.ylabel("Number of Trips")

plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("output/hourly_demand_trend.png")
plt.show()


# --------------------------------
# 2. Average demand by hour
# --------------------------------

hourly_avg = df.groupby("hour")["trip_count"].mean()

plt.figure(figsize=(12, 5))

sns.barplot(
    x=hourly_avg.index,
    y=hourly_avg.values
)

plt.title("Average Taxi Demand by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Average Number of Trips")

plt.tight_layout()
plt.savefig("output/demand_by_hour.png")
plt.show()


# --------------------------------
# 3. Average demand by weekday
# --------------------------------

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_avg = (
    df.groupby("day_of_week")["trip_count"]
      .mean()
      .reindex(weekday_order)
)

plt.figure(figsize=(12, 5))

sns.barplot(
    x=weekday_avg.index,
    y=weekday_avg.values
)

plt.title("Average Taxi Demand by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Number of Trips")

plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("output/demand_by_weekday.png")
plt.show()


# --------------------------------
# 4. Monthly demand comparison
# --------------------------------

monthly_avg = (
    df.groupby("month")["trip_count"]
      .mean()
      .reindex([
          "January", "February", "March",
          "April", "May", "June"
      ])
)

plt.figure(figsize=(10, 5))

sns.barplot(
    x=monthly_avg.index,
    y=monthly_avg.values
)

plt.title("Average Hourly Taxi Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Number of Trips")

plt.tight_layout()
plt.savefig("output/monthly_demand.png")
plt.show()


# --------------------------------
# Display numerical results
# --------------------------------

print("\nAverage demand by hour:")
print(hourly_avg)

print("\nAverage demand by weekday:")
print(weekday_avg)

print("\nAverage demand by month:")
print(monthly_avg)

print("\nAll visualizations saved successfully!")

