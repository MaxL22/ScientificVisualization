import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from scipy.spatial import cKDTree 

# Moran's I Calculation
def calculate_morans_i(coords, values, k=8, permutations=999):
    """
    Calculates Global Moran's I using k-nearest neighbors.
    Returns (I_statistic, p_value)
    """
    # Standardize the values (score - mean)
    y = values
    y_bar = np.mean(y)
    z = y - y_bar
    # Find neighbors using KDTree
    tree = cKDTree(coords)
    # Query k+1 because the first result is the point itself
    dists, indices = tree.query(coords, k=k+1) 
    # Calculate I
    n = len(y)
    numerator = 0.0
    denominator = np.sum(z**2)
    
    # Loop through each point and its neighbors
    for i in range(n):
        neighbor_indices = indices[i, 1:] 
        # Row-standardized weight: 1/k for each neighbor
        weight = 1.0 / k 
        sum_neighbor_z = np.sum(z[neighbor_indices])
        numerator += z[i] * sum_neighbor_z * weight

    moran_i = (n / n) * (numerator / denominator)
    
    # Permutation Test for P-value
    # Shuffle scores randomly and re-calculate I to see if result is significant
    simulated_is = []
    z_sim = z.copy()
    for _ in range(permutations):
        np.random.shuffle(z_sim)
        sim_num = 0.0
        for i in range(n):
            neighbor_indices = indices[i, 1:]
            weight = 1.0 / k
            sim_num += z_sim[i] * np.sum(z_sim[neighbor_indices]) * weight
        simulated_is.append(sim_num / denominator)
    
    # P-value: proportion of simulated Is that are greater than observed I
    p_value = (np.sum(np.array(simulated_is) >= moran_i) + 1) / (permutations + 1)
    
    return moran_i, p_value

# Main 
# Load data
# file_path = "only_games_cleaned.csv"
file_path = "merged_games_only.csv"
df = pd.read_csv(file_path)
df = df[df['metacritic_score'] != 0]

# Prepare numeric data
numeric_df = df.select_dtypes(include=[np.number])
cols_to_drop = ['appid', 'metacritic_score']
numeric_df.drop(columns=[c for c in cols_to_drop if c in numeric_df.columns], inplace=True)

# Scale
scaler = StandardScaler()
df_scaled = scaler.fit_transform(numeric_df)

# Run t-SNE 
print("Running t-SNE (2D)...")
tsne_2d = TSNE(n_components=2, verbose=0, perplexity=30, random_state=42)
tsne_results_2d = tsne_2d.fit_transform(df_scaled)
df['tsne_2d_x'] = tsne_results_2d[:, 0]
df['tsne_2d_y'] = tsne_results_2d[:, 1]

# Calculate Moran's I
print("Calculating Moran's I...")
coords = df[['tsne_2d_x', 'tsne_2d_y']].values
values = df['metacritic_score'].values

# Run the calculation
moran_stat, p_val = calculate_morans_i(coords, values, k=8)

print(f"   Moran's I: {moran_stat:.4f}")
print(f"   P-value: {p_val:.4f}")

moran_text = f"Moran's I: {moran_stat:.2f} (p < 0.01)" if p_val < 0.01 else f"Moran's I: {moran_stat:.2f} (p={p_val:.3f})"

# Run t-SNE (again)
print("Running t-SNE (3D)...")
tsne_3d = TSNE(n_components=3, verbose=0, perplexity=30, random_state=42)
tsne_results_3d = tsne_3d.fit_transform(df_scaled)
df['tsne_3d_x'] = tsne_results_3d[:, 0]
df['tsne_3d_y'] = tsne_results_3d[:, 1]
df['tsne_3d_z'] = tsne_results_3d[:, 2]

# Visualization
print("Generating Plots...")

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

hue_col = 'metacritic_score'

# 2D Plot 
fig1, ax1 = plt.subplots(figsize=(12, 10))

scatter = sns.scatterplot(
    x="tsne_2d_x", y="tsne_2d_y", hue=hue_col,
    palette=sns.color_palette("viridis", as_cmap=True),
    data=df, legend=False, alpha=0.7, s=100, ax=ax1
)

norm = plt.Normalize(df[hue_col].min(), df[hue_col].max())
# ScalarMappable for the Colorbar
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([]) 
# Add the Colorbar to the Figure
cbar = fig1.colorbar(sm, ax=ax1, shrink=0.6, aspect=15, pad=0.05, label=hue_col)
# Colorbar  style
cbar.ax.yaxis.label.set_color(text_color)
cbar.ax.tick_params(colors=text_color)
cbar.outline.set_edgecolor(grey)

ax1.set_title('t-SNE colored by Metacritic score', pad=20)
ax1.set_aspect('equal', 'box')

fig1.patch.set_facecolor(grey)
ax1.set_facecolor(grey)

ax1.set_xlabel('', labelpad=15)
ax1.set_ylabel('', labelpad=15)

file_2d = 'tsne_2d_moran.png'
plt.tight_layout()
plt.grid(axis='both', linestyle='--', alpha=0.5)
plt.savefig(file_2d, dpi=300, bbox_inches='tight')
print(f"2D Graph saved as {file_2d}")
plt.close(fig1)

# 3D 
fig2 = plt.figure(figsize=(12, 10))
ax2 = fig2.add_subplot(111, projection='3d')

ax2.scatter(
    df['tsne_3d_x'], df['tsne_3d_y'], df['tsne_3d_z'],
    c=df[hue_col], cmap='viridis', s=60, alpha=0.7
)

ax2.set_title('t-SNE colored by Metacritic score', pad=20)

ax2.set_xlabel('', labelpad=15)
ax2.set_ylabel('', labelpad=15)

# Apply Background Colors
fig2.patch.set_facecolor(grey)
ax2.set_facecolor(grey)

# Save 3D
file_3d = 'tsne_3d.png'
plt.tight_layout()
plt.grid(axis='both', linestyle='--', alpha=0.5)
plt.savefig(file_3d, dpi=300, bbox_inches='tight')
print(f"3D Graph saved as {file_3d}")
plt.close(fig2)
