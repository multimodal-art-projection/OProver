"""Quick parquet inspector. Usage: python read_parquet.py <path>"""
import sys

import pandas as pd

if len(sys.argv) != 2:
    print("Usage: python read_parquet.py <parquet_path>", file=sys.stderr)
    sys.exit(1)

df = pd.read_parquet(sys.argv[1])
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())
print("\nData summary:")
print(df.info())
