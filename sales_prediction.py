
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("dataset/historical_sales_data.csv")

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

print("Dataset loaded successfully!")
print(data.head())

# Step 2: Prepare data
data["Month_Number"] = range(len(data))

X = data[["Month_Number"]]
y = data["Sales"]

# Step 3: Split data into training and testing
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Step 4: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict test data
predictions = model.predict(X_test)

# Step 6: Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Step 7: Train model on all historical data
final_model = LinearRegression()
final_model.fit(X, y)

# Step 8: Predict next 6 months
future_months = range(len(data), len(data) + 6)

future_predictions = final_model.predict(
    pd.DataFrame({"Month_Number": future_months})
)

future_dates = pd.date_range(
    start=data["Date"].iloc[-1],
    periods=7,
    freq="MS"
)[1:]

forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Sales": future_predictions.round(2)
})

forecast.to_csv("sales_forecast_output.csv", index=False)

# Step 9: Visualize predictions
plt.figure(figsize=(10, 6))

plt.plot(data["Date"], y, label="Actual Sales")
plt.plot(
    data["Date"].iloc[split:],
    predictions,
    label="Test Predictions"
)
plt.plot(
    future_dates,
    future_predictions,
    marker="o",
    label="Future Sales Forecast"
)

plt.title("Sales Prediction Using Linear Regression")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()

plt.savefig("sales_prediction.png")
plt.show()

print("\nProject completed successfully!")
print("Forecast saved successfully!")
