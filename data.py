import pandas as pd
import requests

# Download the dataset
url = "https://raw.githubusercontent.com/AileenNielsen/TimeSeriesAnalysisWithPython/master/data/AirPassengers.csv"
response = requests.get(url)

# Save to file
output_path = r"C:\Users\SachinGupta\Downloads\Chronus\data\AirPassengers.csv"

with open(output_path, 'w') as f:
    f.write(response.text)

# Load and preview the data
df = pd.read_csv(output_path)
print("Dataset loaded successfully!")
print(f"\nShape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst 10 rows:")
print(df.head(10))
print(f"\nLast 10 rows:")
print(df.tail(10))
print(f"\nData types:")
print(df.dtypes)

# Check for any data quality issues
print(f"\nMissing values:")
print(df.isnull().sum())