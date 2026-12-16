import pandas as pd

# Load engineered dataset
df = pd.read_csv("output/engineered_demand.csv")

# Convert datetime column
df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

# Sort chronologically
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

# Target variable
target = "trip_count"

# Separate input and output variables
X = df[features]
y = df[target]

# Calculate 80% training size
split_index = int(len(df) * 0.80)

# Split chronologically (no random shuffling)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# # Display results
# print("\n========== TRAINING AND TESTING SPLIT ==========")

# print("\nTotal records:", len(df))

# print("\nTraining records:", len(X_train))
# print("Testing records:", len(X_test))

# print("\nTraining date range:")
# print(df["pickup_hour"].iloc[0])
# print("to")
# print(df["pickup_hour"].iloc[split_index - 1])

# print("\nTesting date range:")
# print(df["pickup_hour"].iloc[split_index])
# print("to")
# print(df["pickup_hour"].iloc[-1])

# print("\nTraining input shape:", X_train.shape)
# print("Testing input shape:", X_test.shape)

# print("\nTraining and testing split completed!")

# --------------------------------
# STEP 6: LINEAR REGRESSION MODEL
# --------------------------------

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import matplotlib.pyplot as plt

# Create Linear Regression model
linear_model = LinearRegression()

# Train the model
linear_model.fit(X_train, y_train)

print("\nLinear Regression model trained successfully!")

# Generate predictions
y_pred = linear_model.predict(X_test)

# --------------------------------
# MODEL EVALUATION
# --------------------------------

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== LINEAR REGRESSION RESULTS ==========")

print("Mean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("Root Mean Squared Error (RMSE):", rmse)

print("R-squared (R2):", r2)


# --------------------------------
# ACTUAL VS PREDICTED DATA
# --------------------------------

results = pd.DataFrame({
    "pickup_hour": df["pickup_hour"].iloc[split_index:].values,
    "actual_demand": y_test.values,
    "predicted_demand": y_pred
})

print("\nFirst 10 actual vs predicted values:")
print(results.head(10))

# Save predictions
results.to_csv(
    "output/linear_regression_predictions.csv",
    index=False
)


# --------------------------------
# VISUALIZE ACTUAL VS PREDICTED
# --------------------------------

# Display the first 168 test hours (one week)
plot_data = results.head(168)

plt.figure(figsize=(15, 6))

plt.plot(
    plot_data["pickup_hour"],
    plot_data["actual_demand"],
    label="Actual Demand"
)

plt.plot(
    plot_data["pickup_hour"],
    plot_data["predicted_demand"],
    label="Predicted Demand"
)

plt.title("Linear Regression: Actual vs Predicted Taxi Demand")

plt.xlabel("Date and Time")
plt.ylabel("Number of Trips")

plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("output/linear_regression_comparison.png")

plt.show()

print("\nPredictions saved successfully!")

