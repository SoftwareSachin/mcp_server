import pandas as pd
import numpy as np
import torch
from chronos import ChronosPipeline
import matplotlib.pyplot as plt
from datetime import timedelta

# File path
csv_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\sales.csv"

# Load data
print("Loading data...")
df = pd.read_csv(csv_path)
df['date'] = pd.to_datetime(df['date'])
print(f"Data shape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"\nLast 5 values:")
print(df.tail())

# Prepare time series data
context = torch.tensor(df['sales'].values, dtype=torch.float32)
prediction_length = 30

# Load Chronos model with proper configuration
print("\nLoading Chronos-2 model...")
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small",  # Using smaller model for faster execution
    device_map="cpu",
    torch_dtype=torch.float32,
)

# Generate probabilistic forecasts with multiple samples
print(f"\nGenerating {prediction_length}-day forecast with uncertainty bands...")
num_samples = 100  # Generate 100 sample trajectories for better uncertainty estimation

forecast = pipeline.predict(
    context=context.unsqueeze(0),  # Add batch dimension
    prediction_length=prediction_length,
    num_samples=num_samples,
    temperature=1.0,  # Controls randomness (1.0 = default)
    top_k=50,
    top_p=1.0,
)

# Extract forecast samples (shape: [num_samples, prediction_length])
forecast_samples = forecast[0].numpy()

# Calculate statistics across samples
forecast_median = np.median(forecast_samples, axis=0)
forecast_mean = np.mean(forecast_samples, axis=0)
forecast_q10 = np.quantile(forecast_samples, 0.1, axis=0)
forecast_q25 = np.quantile(forecast_samples, 0.25, axis=0)
forecast_q75 = np.quantile(forecast_samples, 0.75, axis=0)
forecast_q90 = np.quantile(forecast_samples, 0.9, axis=0)

# Create forecast dates
last_date = df['date'].max()
forecast_dates = [last_date + timedelta(days=i+1) for i in range(prediction_length)]

# Create forecast dataframe
forecast_df = pd.DataFrame({
    'date': forecast_dates,
    'forecast_mean': forecast_mean,
    'forecast_median': forecast_median,
    'q10': forecast_q10,
    'q25': forecast_q25,
    'q75': forecast_q75,
    'q90': forecast_q90,
})

print("\n" + "="*80)
print("FORECAST RESULTS")
print("="*80)
print(f"\nForecast Summary Statistics:")
print(f"  Mean forecast: {forecast_mean.mean():.2f} (±{forecast_mean.std():.2f})")
print(f"  Median forecast: {forecast_median.mean():.2f}")
print(f"  Range: [{forecast_q10.min():.2f}, {forecast_q90.max():.2f}]")

print(f"\nFirst 7 days of forecast:")
print(forecast_df.head(7).to_string(index=False))

print(f"\nLast 7 days of forecast:")
print(forecast_df.tail(7).to_string(index=False))

# Save forecast to CSV
output_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\sales_forecast.csv"
forecast_df.to_csv(output_path, index=False)
print(f"\n✓ Forecast saved to: {output_path}")

# Create visualization
print("\nCreating visualization...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Historical + Forecast with uncertainty bands
historical_dates = df['date'].values
historical_sales = df['sales'].values

ax1.plot(historical_dates, historical_sales, 'b-', linewidth=2, label='Historical', marker='o', markersize=3)
ax1.plot(forecast_dates, forecast_median, 'r-', linewidth=2, label='Forecast (Median)', marker='s', markersize=4)
ax1.fill_between(forecast_dates, forecast_q10, forecast_q90, alpha=0.2, color='red', label='80% Prediction Interval')
ax1.fill_between(forecast_dates, forecast_q25, forecast_q75, alpha=0.3, color='red', label='50% Prediction Interval')
ax1.axvline(x=last_date, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Forecast Start')
ax1.set_xlabel('Date', fontsize=12)
ax1.set_ylabel('Sales', fontsize=12)
ax1.set_title('Sales Forecast with Uncertainty Bands (Chronos-2)', fontsize=14, fontweight='bold')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='x', rotation=45)

# Plot 2: Sample trajectories (showing first 20 samples)
ax2.plot(historical_dates[-30:], historical_sales[-30:], 'b-', linewidth=2, label='Historical (Last 30 days)')
for i in range(min(20, num_samples)):
    ax2.plot(forecast_dates, forecast_samples[i], alpha=0.2, color='red', linewidth=1)
ax2.plot(forecast_dates, forecast_median, 'darkred', linewidth=2, label='Median Forecast', linestyle='--')
ax2.axvline(x=last_date, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Sales', fontsize=12)
ax2.set_title('Sample Forecast Trajectories (20 samples shown)', fontsize=14, fontweight='bold')
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plot_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\sales_forecast_plot.png"
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Visualization saved to: {plot_path}")

plt.show()

print("\n" + "="*80)
print("DONE! Check the files for detailed results and visualization.")
print("="*80)