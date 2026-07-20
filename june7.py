import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Part 2, Question 2: Advanced Visualization (Subplots and Shading)
print("\n--- Part 2, Question 2 ---")
days = pd.date_range(start='2024-01-01', periods=365, freq='D')

fake_data = np.random.randn(365).cumsum() + 100
df = pd.DataFrame({'Daily_Value': fake_data}, index=days)

df['Rolling_Mean_7_days'] = df['Daily_Value'].rolling(window=7).mean()
df['Rolling_Std_7_days'] = df['Daily_Value'].rolling(window=7).std()


df = df.bfill()
# -------------------------------

fig, (plot1, plot2) = plt.subplots(1, 2, figsize=(15, 6))

mean_value = df['Daily_Value'].mean()
std_value = df['Daily_Value'].std()

point_colors = []
for val in df['Daily_Value']:
    if abs(val - mean_value) > (2 * std_value):
        point_colors.append('red')
    else:
        point_colors.append('blue')

plot1.scatter(df.index, df['Daily_Value'], c=point_colors, alpha=0.6)
    
plot1.axhline(mean_value, color='black', label='Mean')
plot1.axhline(mean_value + (2 * std_value), color='red', linestyle='--', label='+2 Std Dev')
plot1.axhline(mean_value - (2 * std_value), color='red', linestyle='--', label='-2 Std Dev')

plot1.set_title('Scatter Plot (Red = Anomalies)')
plot1.set_xlabel('Date')
plot1.set_ylabel('Value')
plot1.legend()
plot1.tick_params(axis='x', rotation=45)

plot2.plot(df.index, df['Daily_Value'], label='Raw Data', color='gray')
    
plot2.plot(df.index, df['Rolling_Mean_7_days'], label='7-Day Average', color='blue', linewidth=2)

upper_bound = df['Rolling_Mean_7_days'] + df['Rolling_Std_7_days']
lower_bound = df['Rolling_Mean_7_days'] - df['Rolling_Std_7_days']
    
plot2.fill_between(df.index, lower_bound, upper_bound, color='lightblue', alpha=0.5, label='Std Dev Shading')

plot2.set_title('7-Day Rolling Average with Shading')
plot2.set_xlabel('Date')
plot2.set_ylabel('Value')
plot2.legend()
plot2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()