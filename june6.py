import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n--- Part 2, Question 1 ---")

days = pd.date_range(start='2024-01-01', periods=365, freq='D')

fake_data = np.random.randn(365).cumsum() + 100
df = pd.DataFrame({'Daily_Value': fake_data}, index=days)

df['Rolling_Mean_7_days'] = df['Daily_Value'].rolling(window=7).mean()

df['Expanding_Std_30_days'] = df['Daily_Value'].expanding(min_periods=30).std()

df['Rolling_Std_7_days'] = df['Daily_Value'].rolling(window=7).std()

df = df.bfill()
print("Data setup complete. Here are the first few rows:")
print(df.head())