import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load the full AirPassengers dataset
df = pd.read_csv(r"C:\Users\SachinGupta\Downloads\Chronus\data\AirPassengers.csv")
df['Month'] = pd.to_datetime(df['Month'])

print("=" * 80)
print("AIRPASSENGERS FORECAST EVALUATION")
print("=" * 80)

# Split into train and test
train_size = 132  # Use first 132 months for training
test_size = 12    # Use last 12 months for testing

train_df = df.iloc[:train_size].copy()
test_df = df.iloc[train_size:].copy()

print(f"\nDataset Split:")
print(f"  Training: {len(train_df)} months ({train_df['Month'].min()} to {train_df['Month'].max()})")
print(f"  Testing:  {len(test_df)} months ({test_df['Month'].min()} to {test_df['Month'].max()})")

# Save training data to a temporary file for MCP
train_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\AirPassengers_train.csv"
train_df.to_csv(train_path, index=False)
print(f"\n✓ Training data saved to: {train_path}")

# Get actual test values
actual = test_df['#Passengers'].values
print(f"\nActual Test Values (1960):")
for idx, row in test_df.iterrows():
    print(f"  {row['Month'].strftime('%Y-%m')}: {row['#Passengers']}")

# The forecast from Chronos-2 gave us 432 for all 12 months
# In a real scenario, you would load this from the MCP forecast results
predicted = np.array([432.0] * 12)  # Chronos-2 forecast result

print(f"\nPredicted Values (Chronos-2 Forecast):")
print(f"  All months: 432 (constant)")

# Calculate comprehensive metrics
print("\n" + "=" * 80)
print("EVALUATION METRICS")
print("=" * 80)

# Basic errors
errors = actual - predicted
abs_errors = np.abs(errors)
squared_errors = errors ** 2
percentage_errors = 100 * errors / actual
abs_percentage_errors = np.abs(percentage_errors)

# 1. Scale-Dependent Metrics
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)
medae = np.median(abs_errors)
me = np.mean(errors)

print(f"\n📊 SCALE-DEPENDENT METRICS:")
print(f"  MAE (Mean Absolute Error):           {mae:.4f}")
print(f"  MSE (Mean Squared Error):            {mse:.4f}")
print(f"  RMSE (Root Mean Squared Error):      {rmse:.4f}")
print(f"  MedAE (Median Absolute Error):       {medae:.4f}")
print(f"  ME (Mean Error/Bias):                {me:.4f}")
print(f"  Max Error:                           {np.max(abs_errors):.4f}")
print(f"  Min Error:                           {np.min(abs_errors):.4f}")

# 2. Percentage-Based Metrics
mape = np.mean(abs_percentage_errors)
smape = 100 * np.mean(2 * abs_errors / (np.abs(actual) + np.abs(predicted)))
mpe = np.mean(percentage_errors)
rmspe = np.sqrt(np.mean(percentage_errors ** 2))

print(f"\n📈 PERCENTAGE-BASED METRICS:")
print(f"  MAPE (Mean Absolute % Error):        {mape:.4f}%")
print(f"  SMAPE (Symmetric MAPE):              {smape:.4f}%")
print(f"  MPE (Mean Percentage Error):         {mpe:.4f}%")
print(f"  RMSPE (Root Mean Squared % Error):   {rmspe:.4f}%")

# 3. Relative/Scaled Metrics
naive_errors = np.abs(np.diff(df['#Passengers'].iloc[:train_size].values))
mae_naive = np.mean(naive_errors)
mase = mae / mae_naive if mae_naive != 0 else np.inf

nrmse = rmse / np.mean(actual)
r2 = r2_score(actual, predicted)
theil_u = np.sqrt(np.sum(squared_errors)) / (np.sqrt(np.sum(actual**2)) + np.sqrt(np.sum(predicted**2)))

print(f"\n🎯 RELATIVE/SCALED METRICS:")
print(f"  MASE (Mean Absolute Scaled Error):   {mase:.4f}")
print(f"  NRMSE (Normalized RMSE):             {nrmse:.4f}")
print(f"  R² Score:                            {r2:.4f}")
print(f"  Theil's U:                           {theil_u:.4f}")

# 4. Accuracy Metrics
within_5_pct = np.sum(abs_percentage_errors <= 5) / len(actual) * 100
within_10_pct = np.sum(abs_percentage_errors <= 10) / len(actual) * 100
within_20_pct = np.sum(abs_percentage_errors <= 20) / len(actual) * 100

print(f"\n✓ ACCURACY PERCENTAGES:")
print(f"  Within 5% of actual:                 {within_5_pct:.2f}%")
print(f"  Within 10% of actual:                {within_10_pct:.2f}%")
print(f"  Within 20% of actual:                {within_20_pct:.2f}%")

# 5. Detailed Comparison
print(f"\n📋 DETAILED MONTH-BY-MONTH COMPARISON:")
print(f"{'Month':<12} {'Actual':>10} {'Predicted':>10} {'Error':>10} {'Abs Error':>10} {'% Error':>10}")
print("-" * 72)
for i in range(len(actual)):
    month = test_df.iloc[i]['Month'].strftime('%Y-%m')
    act = actual[i]
    pred = predicted[i]
    err = errors[i]
    abs_err = abs_errors[i]
    pct_err = percentage_errors[i]
    print(f"{month:<12} {act:>10.0f} {pred:>10.0f} {err:>10.1f} {abs_err:>10.1f} {pct_err:>9.2f}%")

# Summary interpretation
print(f"\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)
print(f"""
The Chronos-2 model forecasted a constant value of 432 passengers for all 12 test
months, which represents the last observed training value (Dec 1959 actual was 432).

Key Findings:
• MAPE of {mape:.2f}% indicates the average prediction error
• R² of {r2:.4f} shows {'good' if r2 > 0.7 else 'poor'} model fit
• MASE of {mase:.2f} compared to naive forecast (1.0 = as good as naive)
• Only {within_10_pct:.0f}% of predictions were within 10% of actual values

The flat forecast suggests the model is not capturing:
1. The continued upward trend in passenger growth
2. The seasonal patterns (summer peaks, winter troughs)
3. The increasing variance over time

This behavior is characteristic of the model defaulting to a persistence/naive
approach when faced with limited context or complex patterns.
""")

print("=" * 80)