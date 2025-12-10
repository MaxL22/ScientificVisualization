import pandas as pd
import math
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib.patches as patches

CALC = False

# Load Data
df = pd.read_csv('merged_games_only.csv')
# df = pd.read_csv('only_games_cleaned.csv')

# Clean data
df = df[df['metacritic_score'] != 0]

numeric_df = df.select_dtypes(include=[np.number])
cols_to_drop = ['appid', 'metacritic_score']
numeric_df.drop(columns=[c for c in cols_to_drop if c in numeric_df.columns], inplace=True)

# scale data
scaler = StandardScaler()
df_scaled = scaler.fit_transform(numeric_df)

inertias = []
k_range = range(1, 30)
valid_k_range = [k for k in k_range if k < len(df)]

if CALC:
    print("--- k-means ---")
    for k in valid_k_range:
        kmeans_test = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans_test.fit(df_scaled)
        inertias.append(kmeans_test.inertia_)
        print(f"K={k}: Inertia = {kmeans_test.inertia_:.2f}")

# Final clustering
# optimal_k = 6
# optimal_k = 7
# optimal_k = 8
optimal_k = 9
# optimal_k = 14
print(f"Applying K-Means with K={optimal_k}...")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster_id'] = kmeans.fit_predict(df_scaled)

# Analysis
cluster_stats = df.groupby('cluster_id')[['metacritic_score', 'mat_initial_price']].mean()

# PCA
pca = PCA(n_components=3)
coords = pca.fit_transform(df_scaled)
df['pc1'] = coords[:, 0]
df['pc2'] = coords[:, 1]
df['pc3'] = coords[:, 2]

# Create Labels for Legend
labels = {}
for i, row in cluster_stats.iterrows():
    labels[i] = f"Cluster {i}\n(Avg Score: {row['metacritic_score']:.0f})"

# Define Gradient Palette
clusters = sorted(df['cluster_id'].unique())
colors = plt.cm.viridis(np.linspace(0, 1, len(clusters)))
colors = [
    '#332288', '#88CCEE', '#44AA99', '#117733', '#999933',
    '#DDCC77', '#CC6677', '#882255', '#AA4499'
]

# Common settings for all plots 
scatter_settings = {
    'alpha': 0.75,
    'edgecolors': 'w',
    'linewidth': 0.5,
}

# Style Settings
target_font = 'Poppins'
text_color = '#171a21'
grey = '#F0F0F0'

# Function to generate and save 2D plots
def save_2d_scatter(x_col, y_col, x_label, y_label, filename):
    fig = plt.figure(figsize=(12, 10))

    plt.rcParams.update({
        'font.size': 14,
        'font.family': target_font,
        'text.color': text_color,
        'axes.labelcolor': text_color,
        'xtick.color': text_color,
        'ytick.color': text_color,
        'axes.titlecolor': text_color
    })
    
    for cluster_id, color in zip(clusters, colors):
        cluster_data = df[df['cluster_id'] == cluster_id]
        plt.scatter(
            cluster_data[x_col],
            cluster_data[y_col],
            label=labels[cluster_id],
            c=[color],
            s=150, 
            **scatter_settings
        )

    # plt.title(f'{x_label} vs {y_label}', fontsize=18, fontweight='bold')
    # plt.xlabel(x_label, fontsize=14)
    # plt.ylabel(y_label, fontsize=14)
    plt.xlabel('', fontsize=14)
    plt.ylabel('', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.4)
    
    # Legend placed outside
    legend = plt.legend(title="Cluster Stats", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize='medium')

    grey = '#F0F0F0'
    fig.patch.set_facecolor(grey)
    plt.gca().set_facecolor(grey)         
    legend.get_frame().set_facecolor(grey)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"[Saved] {filename}")

# Generate 2D Views
save_2d_scatter('pc1', 'pc2', 'Principal Component 1', 'Principal Component 2', 'cluster_view_1_pc1_vs_pc2.png')
# save_2d_scatter('pc1', 'pc3', 'Principal Component 1', 'Principal Component 3', 'cluster_view_2_pc1_vs_pc3.png')
# save_2d_scatter('pc2', 'pc3', 'Principal Component 2', 'Principal Component 3', 'cluster_view_3_pc2_vs_pc3.png')

# Generate 3D Plot
fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111, projection='3d')

for cluster_id, color in zip(clusters, colors):
    cluster_data = df[df['cluster_id'] == cluster_id]
    ax.scatter(
        cluster_data['pc1'], 
        cluster_data['pc2'], 
        cluster_data['pc3'], 
        label=labels[cluster_id],
        c=[color],
        s=100,
        **scatter_settings
    )

ax.set_title(f'3D Projection (K={optimal_k})', fontsize=18, fontweight='bold')
# ax.set_xlabel('PC 1', fontsize=12)
# ax.set_ylabel('PC 2', fontsize=12)
# ax.set_zlabel('PC 3', fontsize=12)
ax.set_xlabel('', fontsize=12)
ax.set_ylabel('', fontsize=12)
ax.set_zlabel('', fontsize=12)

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

# viewing angle
ax.view_init(elev=15, azim=45)

# Legend
ax.legend(title="Cluster Stats", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='medium')

plt.tight_layout()
plt.savefig('cluster_view_4_3d.png', dpi=300, bbox_inches='tight')
print("[Saved] cluster_view_4_3d.png")

# t-SNE Visualization
print("Running t-SNE (this might take a moment)...")

tsne = TSNE(n_components=2, verbose=0, perplexity=30, random_state=42)
tsne_results = tsne.fit_transform(df_scaled)

# Store results in dataframe
df['tsne_1'] = tsne_results[:, 0]
df['tsne_2'] = tsne_results[:, 1]

# Save result
fig = plt.figure(figsize=(10, 10))

plt.rcParams.update({
    'font.size': 14,
    'font.family': target_font,
    'text.color': text_color,
    'axes.labelcolor': text_color,
    'xtick.color': text_color,
    'ytick.color': text_color,
    'axes.titlecolor': text_color
})

for cluster_id, color in zip(clusters, colors):
    cluster_data = df[df['cluster_id'] == cluster_id]
    plt.scatter(
        cluster_data['tsne_1'],
        cluster_data['tsne_2'],
        label=labels[cluster_id],
        c=[color],
        # legend=False,
        s=150, 
        **scatter_settings
    )

plt.title('t-SNE colored by Cluster ID', pad=20)
# plt.xlabel(x_label, fontsize=14)
# plt.ylabel(y_label, fontsize=14)
plt.xlabel('', fontsize=14)
plt.ylabel('', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.4)

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
plt.gca().set_facecolor(grey)         
# legend.get_frame().set_facecolor(grey)

plt.tight_layout()
plt.savefig('cluster_view_5_tsne.png', dpi=300)
plt.close()
print(f"[Saved] {'cluster_view_5_tsne.png'}")

"""
# 3D t-SNE Visualization
print("Running 3D t-SNE (n_components=3)... this may take some time.")

tsne_3d = TSNE(n_components=3, verbose=0, random_state=42, init='pca', learning_rate='auto')
tsne_3d_results = tsne_3d.fit_transform(df_scaled)

df['tsne_3d_1'] = tsne_3d_results[:, 0]
df['tsne_3d_2'] = tsne_3d_results[:, 1]
df['tsne_3d_3'] = tsne_3d_results[:, 2]

# Generate 3D Plot
fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111, projection='3d')

plt.rcParams.update({
    'font.size': 14,
    'font.family': target_font,
    'text.color': text_color,
    'axes.labelcolor': text_color,
    'xtick.color': text_color,
    'ytick.color': text_color,
    'axes.titlecolor': text_color
})

for cluster_id, color in zip(clusters, colors):
    cluster_data = df[df['cluster_id'] == cluster_id]
    ax.scatter(
        cluster_data['tsne_3d_1'], 
        cluster_data['tsne_3d_2'], 
        cluster_data['tsne_3d_3'], 
        label=labels[cluster_id],
        c=[color],
        s=100,
        **scatter_settings
    )

# Styling
ax.set_title(f'3D t-SNE Projection (K={optimal_k})', fontsize=18, fontweight='bold')
ax.set_xlabel('', fontsize=12)
ax.set_ylabel('', fontsize=12)
ax.set_zlabel('', fontsize=12)

# Apply Grey Theme
grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey)

# Set viewing angle
ax.view_init(elev=20, azim=120)

# Legend
ax.legend(title="Cluster Stats", bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='medium')

plt.tight_layout()
plt.savefig('cluster_view_6_tsne_3d.png', dpi=300, bbox_inches='tight')
print("[Saved] cluster_view_6_tsne_3d.png")
"""
# Export Data
output_file = 'steam_scientific_clusters.csv'
df.to_csv(output_file, index=False)
print(f"[Saved] Full dataset with Clusters and 3D t-SNE to '{output_file}'")

# Bubble Size 
print("Generating Bubble Chart...")

# Prepare Data
cluster_counts = df['cluster_id'].value_counts().sort_index()
cluster_stats['count'] = cluster_counts
clusters = sorted(df['cluster_id'].unique())

# Define Scaling (Larger for visibility)
min_size = 1
max_size = 8000
norm_counts = (cluster_stats['count'] - cluster_stats['count'].min()) / \
              (cluster_stats['count'].max() - cluster_stats['count'].min() + 1e-9)
bubble_sizes = norm_counts * (max_size - min_size) + min_size

# Create Plot
fig = plt.figure(figsize=(10, 10))

plt.rcParams.update({
    'font.size': 14,
    'font.family': target_font,
    'text.color': text_color
})

# Positions - USE A NORMALIZED GRID (0, 1, 2)
num_cols = 3
num_rows = int(np.ceil(len(clusters) / num_cols))

x_pos = []
y_pos = []

for i in range(len(clusters)):
    # X: 0, 1, 2
    col_idx = i % num_cols
    x_pos.append(col_idx)
    
    # Y: 2, 1, 0 (so cluster 0 is at top left)
    row_idx = (num_rows - 1) - (i // num_cols)
    y_pos.append(row_idx)

x_pos = np.array(x_pos)
y_pos = np.array(y_pos)

# Plot Bubbles
plt.scatter(
    x=x_pos,
    y=y_pos, 
    s=bubble_sizes,
    c=colors,
    alpha=0.85,
    edgecolors='w',
    linewidth=2
)

# Add Labels 
for i, cluster_id in enumerate(clusters):
    count = int(cluster_stats.loc[cluster_id, 'count'])
    # Calculate offset based on bubble size relative to axis units
    radius_approx = np.sqrt(bubble_sizes[i]) / 100
    
    if count < 500:
        # Small Cluster (Label Above) 
        offset_up = 0.25 
        plt.text(
            x_pos[i], 
            y_pos[i] + offset_up, 
            f"{count}", 
            ha='center', 
            va='bottom', 
            fontweight='bold',
            color=text_color,
            fontsize=14
        )
    else:
        # Large Cluster (Label Inside)
        plt.text(
            x_pos[i], 
            y_pos[i],  # Use the actual Y position
            f"{count}", 
            ha='center', 
            va='center', 
            fontweight='bold',
            color='white',
            fontsize=14
        )

# Clean up
plt.axis('off')

# Set Limits with padding around the normalized grid
plt.xlim(-0.5, num_cols - 0.5)
plt.ylim(-0.5, num_rows - 0.5)

# Background
fig.patch.set_facecolor(grey)
plt.gca().set_facecolor(grey)
plt.title('Cluster Sizes', pad=20)

plt.tight_layout()
filename_clean = 'cluster_view_8_clean_bubbles.png'
plt.savefig(filename_clean, dpi=300)
print(f"[Saved] {filename_clean}")

# Dot Density Chart
print("Generating Waffle Chart...")
# Determine Scale
max_count = cluster_stats['count'].max()
target_dots_for_max = 400
target_dots_for_max = max_count # How many dots should the biggest cluster have
dot_scale = max(1, int(math.ceil(max_count / target_dots_for_max)))

# Dimensions for all clusters
grid_dims = {}
global_max_w = 0
global_max_h = 0

for cluster_id in clusters:
    count = int(cluster_stats.loc[cluster_id, 'count'])
    num_dots = max(1, int(np.round(count / dot_scale)))
    # Calculate grid width (approx square root)
    grid_width = int(np.ceil(np.sqrt(num_dots)))
    # Calculate grid height (how many rows needed)
    grid_height = int(np.ceil(num_dots / grid_width))
    grid_dims[cluster_id] = (grid_width, grid_height, num_dots)
    
    global_max_w = max(global_max_w, grid_width)
    global_max_h = max(global_max_h, grid_height)

# Setup Figure
n_clusters = len(clusters)
cols = 3
rows = int(np.ceil(n_clusters / cols))

fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows), 
                         gridspec_kw={'wspace': 0.01, 'hspace': 0.05})
axes = axes.flatten()

# Update Font preferences
plt.rcParams.update({
    'font.size': 12,
    'font.family': target_font,
    'text.color': text_color,
    'axes.titlecolor': text_color
})

for i, cluster_id in enumerate(clusters):
    ax = axes[i]
    color = colors[i]
    count = int(cluster_stats.loc[cluster_id, 'count'])
    grid_width, grid_height, num_dots = grid_dims[cluster_id]
    
    # Draw Rectangles
    for d in range(num_dots):
        x = d % grid_width
        y = -(d // grid_width) - 1 
        
        rect = patches.Rectangle(
            (x, y),          # (x,y) bottom-left corner
            1, 1,            # width, height
            linewidth=0.5,   # Border thickness
            edgecolor='white', 
            facecolor=color 
        )
        ax.add_patch(rect)
    
    # Labeling
    s = "s"
    if count == 1:
        s = ""
    ax.set_title(f"Cluster {cluster_id}\n({count} game{s})", fontsize=14, pad=10)
   
    # This ensures that "1 unit" takes up the same number of pixels in every subplot
    ax.set_xlim(0, global_max_w)
    ax.set_ylim(-global_max_h, 0)
    
    # Clean up axes
    ax.set_axis_off() 
    ax.set_aspect('equal') # Crucial for square shapes

# Hide unused subplots
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

# Global Styling
fig.suptitle('Cluster Density', fontsize=24, color=text_color, y=0.98)
fig.patch.set_facecolor(grey)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# plt.tight_layout()
filename_waffle = 'cluster_view_9_waffle.png'
plt.savefig(filename_waffle, dpi=300)
print(f"[Saved] {filename_waffle}")

# Cluster Density Horizontal Bar Chart
print("Generating Cluster Density Horizontal Bar Chart...")

USE_LOG_SCALE = False
MIN_VISUAL_PCT = 0.008

fig, ax = plt.subplots(figsize=(12, 8))

# sort data
counts = df['cluster_id'].value_counts().sort_values(ascending=False)
y_indices = np.arange(len(counts))

# Map Colors
color_map = dict(zip(clusters, colors))
sorted_colors = [color_map[c_id] for c_id in counts.index]

# Calculate Visual Widths
max_count = counts.max()
min_width = max_count * MIN_VISUAL_PCT

visual_counts = counts.copy()
if not USE_LOG_SCALE:
    # If linear scale, enforce minimum width
    visual_counts = visual_counts.clip(lower=min_width)

plt.rcParams.update({
    'font.size': 14,
    'font.family': target_font,
    'text.color': text_color,
    'axes.labelcolor': text_color,
    'xtick.color': text_color,
    'ytick.color': text_color,
    'axes.titlecolor': text_color
})

# Create Horizontal Bars
bars = plt.barh(
    y_indices, 
    visual_counts, 
    color=sorted_colors, 
    edgecolor='white', 
    linewidth=1.5, 
    height=0.7,
    alpha=0.9
)

# Apply Scale to X-axis
if USE_LOG_SCALE:
    plt.xscale('log')
    plt.xlabel('Number of Games (Log Scale)', fontsize=14)
    plt.xlim(right=counts.max() * 2) 
else:
    plt.xlabel('Number of Games', fontsize=14)
    plt.xlim(right=counts.max() * 1.15) 

# Labels and Titles
plt.ylabel('Cluster ID', fontsize=14)
plt.title('Cluster Density', fontsize=18, pad=20)

# Set Y-ticks to be the Cluster IDs (from the sorted index)
plt.yticks(y_indices, [f'{c_id}' for c_id in counts.index])

# Invert Y-axis so the largest bar (index 0) is at the top
plt.gca().invert_yaxis()

# Add Labels with real value in the correct visual place
for bar, real_count in zip(bars, counts):
    visual_width = bar.get_width()
   
    # Position text at the end of the VISUAL bar
    xy_pos = (visual_width, bar.get_y() + bar.get_height() / 2)
    xy_text = (5, 0) if not USE_LOG_SCALE else (8, 0)
    
    ax.annotate(
        f'{int(real_count)}', # Display real count
        xy=xy_pos,
        xytext=xy_text,
        textcoords="offset points",
        ha='left', 
        va='center',
        fontsize=12,
        color=text_color
    )

# Styling
ax.xaxis.grid(True, linestyle='--', alpha=0.3, color=text_color)
ax.set_axisbelow(True)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color(text_color)
ax.spines['bottom'].set_color(text_color)

# Background
grey = '#F0F0F0'
fig.patch.set_facecolor(grey)
ax.set_facecolor(grey)

plt.tight_layout()

# Save
scale_label = "log" if USE_LOG_SCALE else "linear"
filename_hist = f'cluster_view_10_density_hbar_sorted_{scale_label}.png'
plt.savefig(filename_hist, dpi=300)
print(f"[Saved] {filename_hist}")
