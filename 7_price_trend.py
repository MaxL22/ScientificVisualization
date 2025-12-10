import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load the dataset
file_path = 'only_games_cleaned.csv'
df = pd.read_csv(file_path)

# filter bad dates and games with zero cost
df = df[df['release_date'] > 0]
df = df[df['mat_initial_price'] > 0]

df['release_date'] = pd.to_datetime(df['release_date'], unit='s')
df['Year'] = df['release_date'].dt.year

# Filter for USD
df = df[df['mat_currency'] == 'USD'].copy()

# Normalize price (is in cents)
df['Price_USD'] = df['mat_initial_price'] / 100

# Year to integer 
df['Year'] = df['Year'].astype(int)

df = df[(df['Year'] > 2003) & (df['Year'] <= 2024)]

# line chart with confidence interval
fig = plt.figure(figsize=(14, 7))

# Style Settings
target_font = 'Poppins'
text_color = '#171a21'
grey = '#F0F0F0'

plt.rcParams.update({
    'font.size': 12,
    'font.family': target_font,
    'text.color': text_color,
    'axes.labelcolor': text_color,
    'xtick.color': text_color,
    'ytick.color': text_color,
    'axes.titlecolor': text_color
})

green = '#009E73'
ax = sns.lineplot(data=df, x='Year', y='Price_USD', errorbar=('ci', 95), marker='o', color=green)

plt.title('Average Game Price by Year', fontsize=16)
plt.ylabel('Price (USD)', fontsize=12)
plt.xlabel('Year of Release', fontsize=12)
plt.xticks(range(2004, 2025, 5), rotation=0) # Ensure all years in range are shown

plt.tight_layout()

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey)

plt.grid(visible=True, axis='y', linestyle='--', alpha=0.7)

output_file = 'line_price.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')

# Mann-Kendall Trend Test (Kendall's Tau)
print("\n--- Mann-Kendall Trend Test Analysis (2013-2024) ---")

df = df[(df['Year'] > 2012) & (df['Year'] <= 2020)]
yearly_trend = df.groupby('Year')['Price_USD'].mean().reset_index()

# Perform Kendall's Tau Test
tau, p_value = stats.kendalltau(yearly_trend['Year'], yearly_trend['Price_USD'])

print(f"Kendall's Tau: {tau:.4f}")
print(f"P-value:       {p_value:.4e}")

# Interpret Results
alpha = 0.05
if p_value < alpha:
    if tau < 0:
        print("RESULT: CONFIRMED. There is a statistically significant DOWNWARD trend.")
    else:
        print("RESULT: DENIED. There is a statistically significant UPWARD trend.")
else:
    print("RESULT: DENIED. No statistically significant trend was detected.")
