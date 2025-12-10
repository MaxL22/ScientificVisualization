import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

FILE_PATH = 'only_games_cleaned.csv'
TOP_N_DEVELOPERS = 50  # Number of top developers to analyze

# Load the dataset
df = pd.read_csv(FILE_PATH)

# filter zero-score games
df_rated = df[df['metacritic_score'] > 0].copy()

# Aggregation
dev_stats = df_rated.groupby('developer_id').agg(
        game_count=('appid', 'count'),
        avg_score=('metacritic_score', 'mean')
    ).reset_index()

# take top n developers
top_devs = dev_stats.sort_values(by='game_count', ascending=False).head(TOP_N_DEVELOPERS)

print(f"Analyzing top {TOP_N_DEVELOPERS} developers by volume of rated games...")
print(top_devs.head())

green = '#009E73'
yellow = '#E69F00'
blue = '#56B4E9'
red = '#CC79A7'
orange = '#D55E00'
light_yellow = '#F0E442'

# Visualization
fig = plt.figure(figsize=(10, 6))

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

# Create scatter plot with linear regression line and confidence interval
# ci=95 is the default for regplot, visualizing the 95% confidence interval
ax = sns.regplot(
    data=top_devs,
    x='game_count',
    y='avg_score',
    scatter_kws={'alpha': 0.6, 's': 70, 'color': green}, # Style the points
    line_kws={'color': orange}            # Style the regression line
)

plt.title(f'Catalog size vs Market Reception for the top {TOP_N_DEVELOPERS} Developers by Volume', fontsize=15)
plt.xlabel('Number of Games', fontsize=12)
plt.ylabel('Average Score', fontsize=12)

sblue = '#171a21'
plt.rcParams['text.color'] = sblue
plt.rcParams['font.family'] = 'Poppins'

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey)

plt.tight_layout()
output_name = 'quantity_quality_regression.png'
plt.savefig(output_name, dpi=300, bbox_inches='tight')
