import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt

# Load engineered dataset
df = pd.read_csv("output/engineered_demand.csv")

df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

df = df.sort_values("pickup_hour").reset_index(drop=True)

# Select input features
features = [
    "hour",
    "day_of_week",
    "day",
    "month",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24"
]

X = df[features]
y = df["trip_count"]

# Chronological 80:20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Train model
rf_model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully!")

# Generate predictions
y_pred = rf_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== RANDOM FOREST RESULTS ==========")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Ensure non-negative predictions
y_pred_nonnegative = np.maximum(y_pred, 0)

print("\n========== NON-NEGATIVE PREDICTION RESULTS ==========")

print("MAE:", mean_absolute_error(y_test, y_pred_nonnegative))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_nonnegative)))
print("R2:", r2_score(y_test, y_pred_nonnegative))

# Create actual vs predicted DataFrame
results = pd.DataFrame({
    "pickup_hour": df["pickup_hour"].iloc[split_index:].values,
    "actual_demand": y_test.values,
    "predicted_demand": y_pred,
    "predicted_demand_nonnegative": y_pred_nonnegative
})

print("\nFirst 10 actual vs predicted values:")
print(results.head(10))

# Save predictions
results.to_csv(
    "output/random_forest_predictions.csv",
    index=False
)

# Plot first 168 testing hours
plot_data = results.head(168)

plt.figure(figsize=(15, 6))

plt.plot(
    plot_data["pickup_hour"],
    plot_data["actual_demand"],
    label="Actual Demand"
)

plt.plot(
    plot_data["pickup_hour"],
    plot_data["predicted_demand_nonnegative"],
    label="Random Forest Prediction"
)

plt.title("Random Forest: Actual vs Predicted Taxi Demand")
plt.xlabel("Date and Time")
plt.ylabel("Number of Trips")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("output/random_forest_comparison.png")

plt.show()

print("\nRandom Forest results saved successfully!")

baseline_prediction = X_test['lag_24']
baseline_mae = mean_absolute_error(y_test,baseline_prediction)
baseline_mse = mean_squared_error(y_test,baseline_prediction)
baseline_rmse = np.sqrt(baseline_mse)
baseline_r2 = r2_score(y_test,baseline_prediction)

print("\n ========== LAG-24 BASELINE RESULT ===========")
print("MAE :" , baseline_mae)
print("MSE :" , baseline_mse)
print("RMSE :" , baseline_rmse)
print("R2 Score :" , baseline_r2)


# Get feature importance from the trained model
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf_model.feature_importances_
})

# Sort features by importance
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

# Visualize feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "output/random_forest_feature_importance.png"
)

plt.show()

df = pd.read_csv(
    "output/hourly_demand.csv",
    parse_dates=["pickup_hour"]
)

zero_hours = df[df["trip_count"] == 0]

print("Total hourly records:", len(df))
print("Zero-demand hours:", len(zero_hours))

print("\nZero-demand hour details:")
print(zero_hours.to_string(index=False))

print("\nMissing hourly timestamps:",
      df["pickup_hour"].isna().sum())

print("\nDuplicate timestamps:",
      df["pickup_hour"].duplicated().sum())

