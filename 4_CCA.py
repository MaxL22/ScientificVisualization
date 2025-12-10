import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import QuantileTransformer

# Load and Filter Data
df = pd.read_csv('merged_games_only.csv')
df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
df_filtered = df[(df['metacritic_score'] != 0) & (df['metacritic_score'].notna()) & (df['recommendations_total'] != 0)].copy()

# Gaussian Transformation
n_quantiles = min(len(df_filtered), 100)
qt = QuantileTransformer(output_distribution='normal', n_quantiles=n_quantiles)

# Prepare Data
Y_cols = ['metacritic_score', 'recommendations_total']
X_cols = [c for c in df_filtered.columns if c not in Y_cols + ['appid', 'name', 'release_date', 'mat_currency'] 
          and pd.api.types.is_numeric_dtype(df_filtered[c])]

X_normal = qt.fit_transform(df_filtered[X_cols].fillna(0))
Y_normal = qt.fit_transform(df_filtered[Y_cols])

# Run CCA
cca = CCA(n_components=1)
cca.fit(X_normal, Y_normal)
X_c, Y_c = cca.transform(X_normal, Y_normal)

# Plot
fig = plt.figure(figsize=(10, 8))
sc = plt.scatter(X_c[:, 0], Y_c[:, 0], c=df_filtered['metacritic_score'], cmap='viridis', s=150, edgecolor='w')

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

plt.grid(True, linestyle='--', alpha=0.4)
fig.patch.set_facecolor(grey)
plt.gca().set_facecolor(grey)         

# Add Trend Line
plt.plot([X_c.min(), X_c.max()], [X_c.min(), X_c.max()], 'r--', label='Perfect Correlation')
plt.colorbar(sc, label='Metacritic Score')
plt.xlabel('Game Features')
plt.ylabel('Success Metrics')
plt.title('CCA: Game Features vs. Success')
plt.legend(facecolor=grey)
plt.tight_layout()
plt.savefig('cca_scatter_gaussian.png', dpi=300)

# Inspection
# Canonical Correlation Score
# This tells how strong the relationship is (0 to 1)
corr_coef = np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]
print(f"Canonical Correlation Strength: {corr_coef:.4f}")

# Inspect Y-Weights
# This shows how much Metacritic vs. Recommendations contributes to the Y-axis
y_loadings = pd.DataFrame(cca.y_weights_, index=Y_cols, columns=['Weight'])
print("\n--- Success Metrics Weights (Y) ---")
print(y_loadings)

# Inspect X-Weights
# This shows which game features push a game up or down the success scale
x_loadings = pd.DataFrame(cca.x_weights_, index=X_cols, columns=['Weight'])

# Sort by absolute value to see the most impactful features first
x_loadings['Abs_Weight'] = x_loadings['Weight'].abs()
x_loadings = x_loadings.sort_values(by='Abs_Weight', ascending=False).drop(columns=['Abs_Weight'])

print("\n--- Game Feature Weights (X) ---")
print(x_loadings.head(10)) # Printing top 10 features
