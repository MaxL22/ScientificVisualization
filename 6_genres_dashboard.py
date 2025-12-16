import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.ticker import MaxNLocator
import matplotlib.gridspec as gridspec
from scipy.stats import chi2_contingency

TOP_N = 9
FILE_PATH = 'merged_games_only.csv'
GREY_BG = '#F0F0F0'

print(f"Loading {FILE_PATH}...")
df = pd.read_csv(FILE_PATH)

# Identify genre columns and ensure numeric
genre_cols = [col for col in df.columns if col.startswith('genre_')]
df_genres = df[genre_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

# Calculate counts and sort
genre_counts = df_genres.sum().sort_values(ascending=False).head(TOP_N)
top_genres_names = genre_counts.index.tolist()
clean_labels = [name.replace('genre_', '') for name in top_genres_names]

# Filter data for the matrix
df_top_genres = df_genres[top_genres_names]
cooccurrence_matrix = df_top_genres.T.dot(df_top_genres)

# Update matrix labels
cooccurrence_matrix.index = clean_labels
cooccurrence_matrix.columns = clean_labels

# Visualization 
fig = plt.figure(figsize=(18, 9))
fig.patch.set_facecolor(GREY_BG)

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

gs_outer = fig.add_gridspec(1, 2, width_ratios=[0.05, 1], wspace=0.12)
ax_cbar = fig.add_subplot(gs_outer[0])

gs_inner = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], 
                                            width_ratios=[1.5, 1], wspace=0.04)

ax_heatmap = fig.add_subplot(gs_inner[0])
ax_bar = fig.add_subplot(gs_inner[1])

# Heatmap with Colorbar on the left
mask = np.triu(np.ones_like(cooccurrence_matrix, dtype=bool), k=0)

sns.heatmap(cooccurrence_matrix, 
            annot=True, 
            fmt='g', 
            cmap='viridis', 
            linewidths=.5, 
            mask=mask, 
            square=True, 
            cbar_ax=ax_cbar,            
            norm=PowerNorm(gamma=0.5),
            ax=ax_heatmap)
ax_heatmap.set_ylim(len(cooccurrence_matrix), 0)

# Heatmap style
ax_heatmap.set_facecolor(GREY_BG)
ax_heatmap.set_title('Genre Co-occurrence', fontsize=14, pad=20)
ax_heatmap.tick_params(axis='x', rotation=45)
ax_heatmap.set_xlabel('')
ax_heatmap.set_ylabel('')

# reduce number of labels on the bar
ax_cbar.yaxis.set_major_locator(MaxNLocator(nbins=5))
ax_cbar.yaxis.set_ticks_position('left')            
ax_cbar.yaxis.set_label_position('left')            

# Bar Chart
bar_data = pd.DataFrame({'Genre': clean_labels, 'Count': genre_counts.values})
sns.barplot(data=bar_data, x='Count', y='Genre', ax=ax_bar, palette='viridis_r', hue='Genre', legend=False)

# Align Y-axis of bar chart with Heatmap rows
ax_bar.set_ylim(len(bar_data)-0.5, -0.5) 
ax_bar.set_yticks(range(len(bar_data)))
ax_bar.set_yticklabels([]) # Hide labels

ax_bar.set_facecolor(GREY_BG)
ax_bar.set_title('Total Games', fontsize=14, pad=20)
ax_bar.set_xlabel('Count', fontsize=12)
ax_bar.set_ylabel('')

# Clean up lines
ax_bar.spines['top'].set_visible(False)
ax_bar.spines['right'].set_visible(False)
ax_bar.spines['left'].set_visible(False)
ax_bar.spines['bottom'].set_visible(False)
ax_bar.set_xticks([]) # Remove x-axis ticks 

# Add value annotations on bars
for i, v in enumerate(bar_data['Count']):
    ax_bar.text(v + (v * 0.02), i, f'{int(v)}', va='center',
                color='#333333')

# Increase bottom margin
plt.subplots_adjust(bottom=0.15)

sblue = '#171a21'
plt.rcParams['text.color'] = sblue
plt.rcParams['font.family'] = 'Poppins'

output_file = 'genre_dashboard.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Visualization saved to {output_file}")

print("\n--- Chi-Squared Test for Independence ---")
print(f"Total observations (N): {len(df_genres)}")

# Initialize p-value matrix
p_values_matrix = pd.DataFrame(np.nan, index=clean_labels, columns=clean_labels)
significant_pairs = []

# Loop through unique pairs of genres
for i in range(len(top_genres_names)):
    for j in range(i + 1, len(top_genres_names)):
        genre_a = top_genres_names[i]
        genre_b = top_genres_names[j]
        label_a = clean_labels[i]
        label_b = clean_labels[j]

        # a: Both present
        both = ((df_genres[genre_a] == 1) & (df_genres[genre_b] == 1)).sum()
        # b: A present, B absent
        a_only = ((df_genres[genre_a] == 1) & (df_genres[genre_b] == 0)).sum()
        # c: A absent, B present
        b_only = ((df_genres[genre_a] == 0) & (df_genres[genre_b] == 1)).sum()
        # d: Both absent
        neither = ((df_genres[genre_a] == 0) & (df_genres[genre_b] == 0)).sum()

        contingency_table = [[both, a_only], [b_only, neither]]

        # Perform Chi-Squared Test
        chi2, p, dof, expected = chi2_contingency(contingency_table)

        # Store P-value (symmetric)
        p_values_matrix.iloc[i, j] = p
        p_values_matrix.iloc[j, i] = p

        if p < 0.05:
            significant_pairs.append((label_a, label_b, p))

print("\nP-Values Matrix (Values < 0.05 imply dependency):")
print(p_values_matrix.round(4))

print("\nDependent Genre Pairs (p < 0.05):")
if significant_pairs:
    # Sort by p-value (most significant first)
    significant_pairs.sort(key=lambda x: x[2])
    for g1, g2, p_val in significant_pairs:
        print(f"  {g1} & {g2}: p = {p_val:.4e}")
else:
    print("  No significant dependencies found.")
print("-" * 50)
