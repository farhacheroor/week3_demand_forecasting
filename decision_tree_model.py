import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeRegressor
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

# Select features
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

# Create Decision Tree model
tree_model = DecisionTreeRegressor(
    max_depth=10,
    random_state=42
)

# Train model
tree_model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")

# Predict test data
y_pred = tree_model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== DECISION TREE RESULTS ==========")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Prevent negative demand predictions for final comparison
y_pred_nonnegative = np.maximum(y_pred, 0)

print("\n========== NON-NEGATIVE PREDICTION RESULTS ==========")

print("MAE:", mean_absolute_error(y_test, y_pred_nonnegative))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_nonnegative)))
print("R2:", r2_score(y_test, y_pred_nonnegative))

# Actual vs predicted results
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
    "output/decision_tree_predictions.csv",
    index=False
)

# Visualize first 168 testing hours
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
    label="Decision Tree Prediction"
)

plt.title("Decision Tree: Actual vs Predicted Taxi Demand")
plt.xlabel("Date and Time")
plt.ylabel("Number of Trips")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("output/decision_tree_comparison.png")

plt.show()

print("\nDecision Tree results saved successfully!")

