import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Load the Data
games_df = pd.read_csv('only_games_cleaned.csv')
devs_df = pd.read_csv('developers.csv') 

# Filter out scores
clean_games = games_df[games_df['metacritic_score'] > 0].copy()
# parse dev id as int
devs_df['id'] = devs_df['id'].astype(int)
# rename columns in dev file
devs_df.rename(columns={'id': 'dev_id', 'name': 'dev_name'}, inplace=True)

# Merge dev
replacements = {
    "Feral Interactive (Mac)": "Feral Interactive",
    "Feral Interactive (Linux)": "Feral Interactive"
}
devs_df['dev_name'] = devs_df['dev_name'].replace(replacements)

# Merge games with developer names
merged_df = pd.merge(
    clean_games, 
    devs_df, 
    left_on='developer_id', 
    right_on='dev_id', 
    how='inner'
)

print(f"Data merged. Found {len(merged_df)} games with Metacritic scores.")

# Filter for developers who have released at least 'min_games' 
min_games = 5
dev_counts = merged_df['dev_name'].value_counts()
valid_devs = dev_counts[dev_counts >= min_games].index

final_df = merged_df[merged_df['dev_name'].isin(valid_devs)]

print(f"Analyzing {len(valid_devs)} developers with at least {min_games} scored games.")

# List of arrays, where each array contains the scores for one developer
groups = []
dev_names = []

for dev in valid_devs:
    scores = final_df[final_df['dev_name'] == dev]['metacritic_score'].values
    groups.append(scores)
    dev_names.append(dev)

# ANOVA
# Null Hypothesis: The mean Metacritic score is the same for all developers.
# Alt Hypothesis: At least one developer has a significantly different mean score.
f_statistic, p_value = stats.f_oneway(*groups)

print("\n" + "="*40)
print("ANOVA RESULTS")
print("="*40)
print(f"F-Statistic: {f_statistic:.4f}")
print(f"P-Value:     {p_value:.4e}")

alpha = 0.05
if p_value < alpha:
    print("\nConclusion: REJECT Null Hypothesis.")
    print("There is a statistically significant correlation/difference between Developer and Metacritic Score.")

    # turkey hsd
    print("\n" + "="*40)
    print("TUKEY HSD POST-HOC TEST")
    print("="*40)
    print("Performing pairwise comparison to find specific differences...")
    
    # Tukey HSD takes: 
    # 1. endog: The data (scores)
    # 2. groups: The group labels (developer names)
    tukey = pairwise_tukeyhsd(endog=final_df['metacritic_score'],
                              groups=final_df['dev_name'],
                              alpha=0.05)
    # Print the full table (might be large)
    print(tukey)
    
    # Extract and print only significant results 
    print("\n--- SIGNIFICANT PAIRS ONLY (Reject = True) ---")
    results_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    significant_results = results_df[results_df['reject'] == True]
    
    if not significant_results.empty:
        print(significant_results[['group1', 'group2', 'meandiff', 'p-adj']])
        # Save significant results to CSV if needed
        significant_results.to_csv('tukey_significant_results.csv', index=False)
        print("\n(Significant pairs saved to 'tukey_significant_results.csv')")
    else:
        print("ANOVA was significant, but Tukey found no specific pair-wise differences significantly distinct.")
else:
    print("\nConclusion: FAIL TO REJECT Null Hypothesis.")
    print("We cannot say with certainty that Developer identity affects Metacritic score based on this data.")

# Visualization
N = 15
print(f"\nGenerating boxplot for top {N} most prolific developers...")
top_devs = dev_counts.head(N).index
plot_data = final_df[final_df['dev_name'].isin(top_devs)]

# Visualize
fig = plt.figure(figsize=(12, 8))
ax = sns.boxplot(y='metacritic_score', x='dev_name', data=plot_data, palette="viridis")
plt.title(f'Metacritic Score Distribution by Developer (Top {N} by Volume)')
# plt.xlabel('Metacritic Score')
# plt.ylabel('Developer')
plt.xlabel('')
plt.ylabel('')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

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

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey)

plt.savefig('ANOVA_devs_v2.png')
