import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# File path
csv_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\sales.csv"

# Load existing data
df = pd.read_csv(csv_path)
df['date'] = pd.to_datetime(df['date'])

print("Existing data:")
print(df.tail())
print(f"\nCurrent shape: {df.shape}")
print(f"Last date: {df['date'].max()}")

# Get the last date and last sales value
last_date = df['date'].max()
last_sales = df['sales'].iloc[-1]

# Generate 80 more days of data (total will be 100 days)
num_new_days = 80
new_dates = [last_date + timedelta(days=i+1) for i in range(num_new_days)]

# Generate synthetic sales data with realistic patterns:
# - Trend component (gradual increase)
# - Seasonal component (weekly pattern)
# - Random noise
np.random.seed(42)
trend = np.linspace(last_sales, last_sales + 50, num_new_days)
seasonal = 20 * np.sin(np.arange(num_new_days) * 2 * np.pi / 7)  # Weekly pattern
noise = np.random.normal(0, 10, num_new_days)
new_sales = np.round(trend + seasonal + noise).astype(int)

# Create new dataframe
new_df = pd.DataFrame({
    'date': new_dates,
    'sales': new_sales
})

# Combine with existing data
combined_df = pd.concat([df, new_df], ignore_index=True)

# Save to CSV
combined_df.to_csv(csv_path, index=False)

print(f"\n✓ Added {num_new_days} new rows")
print(f"New shape: {combined_df.shape}")
print(f"New date range: {combined_df['date'].min()} to {combined_df['date'].max()}")
print(f"\nLast 10 rows:")
print(combined_df.tail(10))
