import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

USE_ROLLING_WINDOW = False

# Load the dataset
df = pd.read_csv('full_cleaned.csv')

# Release_date epoch time to Datetime Object
df['date'] = pd.to_datetime(df['release_date'], unit='s')
# Filter stuff into "other"
df.loc[~df['type'].isin(['game', 'dlc']), 'type'] = 'other'
# Group by Month and Type
counts = df.groupby([pd.Grouper(key='date', freq='MS'), 'type']).size().unstack(fill_value=0)
# remove bad data (1970 had no games) and stop at the end of 2024
counts = counts[(counts.index.year > 1971) & (counts.index.year <= 2024) & (counts.index.year >= 2003)]

# Ordering
desired_order = ['game', 'dlc', 'other']
colors = [ '#009E73', '#E69F00', '#56B4E9']
red = '#CC79A7'
counts = counts.reindex(columns=desired_order, fill_value=0)

if USE_ROLLING_WINDOW:
    # window=12: calculates the average of the last 12 months.
    counts_plot = counts.rolling(window=12, min_periods=1).mean()
else:
    # mean gives the monthly average, sum the yearly total
    # counts_plot = counts.resample('YS').mean()
    counts_plot = counts.resample('YS').sum()

dates = counts_plot.index
data_values = [counts_plot[t] for t in desired_order]

# Create the Stacked Area Plot
fig, ax = plt.subplots(figsize=(12, 6))

# Style Settings
target_font = 'Poppins'
text_color = '#171a21'
grey = '#F0F0F0'

plt.rcParams.update({
    'font.size': 14,
    'font.family': target_font,
    'text.color': text_color,
    'axes.labelcolor': text_color,
    'xtick.color': text_color,
    'ytick.color': text_color,
    'axes.titlecolor': text_color
})

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey) 

ax.stackplot(dates, data_values, labels=desired_order, colors=colors, alpha=0.8)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)

# Labels
last_date = dates[-1]
last_values = counts_plot.iloc[-1]
cumulative_height = 0
for i, col_name in enumerate(desired_order):
    value = last_values[col_name]
    y_pos = cumulative_height + (value / 2)
    if value > 0:
        ax.annotate(col_name.capitalize() + "s", 
                    xy=(last_date, y_pos), 
                    xytext=(10, 0), 
                    textcoords='offset points', 
                    va='center', 
                    ha='left', 
                    fontsize=12, 
                    # fontweight='bold',
                    font='Poppins',
                    color=colors[i])
    # Update stack height
    cumulative_height += value

# Timestamps
events = [
    {'date': '2012-08-01', 'label': 'Greenlight'},
    {'date': '2017-06-01', 'label': 'Direct'}
]

# get Y-axis limit 
y_max = counts_plot.sum(axis=1).max() * 1.05 # plus padding

# place events
for event in events:
    event_date = pd.to_datetime(event['date'])  
    ax.axvline(x=event_date, color=red, linestyle='--', linewidth=2, alpha=0.7)
    ax.annotate(event['label'], 
                xy=(event_date, ax.get_ylim()[1] * 0.77), 
                xytext=(5, 10), 
                textcoords='offset points', 
                rotation=0, 
                verticalalignment='bottom', 
                horizontalalignment='left', 
                color=red, 
                # fontweight='bold',
                font='Poppins',
                fontsize=12)

ax.xaxis.set_major_locator(mdates.YearLocator(base=5)) 
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

# Add labels and title
plt.title('Number of Publications per Year', fontsize=16)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Number of releases', fontsize=12)
# plt.legend(loc='upper left', title='Type')
plt.grid(axis='y', linestyle='--', alpha=0.5)

# Tight layout
plt.tight_layout()

plt.subplots_adjust(right=0.85)

output_file = 'yearly_releases.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Plot saved to {output_file}")

# CAGR Calculation
target_data = counts_plot['game'] 
# target_data = counts_plot.sum(axis=1)

# Define the timeframe
start_year = 2012
end_year = 2024
n_years = end_year - start_year

# Retrieve the values
start_val = target_data.loc[f'{start_year}-01-01']
end_val = target_data.loc[f'{end_year}-01-01']

# Formula
cagr = (end_val / start_val) ** (1 / n_years) - 1

print("-" * 30)
print(f"Releases in {start_year}: {int(start_val)}")
print(f"Releases in {end_year}: {int(end_val)}")
print(f"CAGR ({start_year}-{end_year}): {cagr:.2%}")
print("-" * 30)
