import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score

# The same as the other file, but with no recommendations in the RF training

# Load the dataset
df = pd.read_csv('merged_games_only.csv') 

# Filter 0 scores 
df_clean = df[df['metacritic_score'] > 0].copy()

# Fix some errors in the "required_age" column
df_clean['required_age'] = df_clean['required_age'].astype(str).str.replace('+', '', regex=False)
df_clean['required_age'] = pd.to_numeric(df_clean['required_age'], errors='coerce')

# Drop identifiers and non-numeric columns that aren't useful features
cols_to_drop = ['appid', 'name', 'release_date', 'mat_currency', 'developer_id']

# Separate Features (X) and Target (y)
X = df_clean.drop(columns=cols_to_drop + ['metacritic_score'] + ['recommendations_total'])
y = df_clean['metacritic_score']

# Handle missing values in features
imputer = SimpleImputer(strategy='constant', fill_value=0)
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Train Random Forest Regressor
# n_estimators=100 creates 100 trees. n_jobs=-1 uses all CPU cores.
n_trees = 1000
rf_model = RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)
rf_model.fit(X_imputed, y)

# Generate predictions on the data
y_pred = rf_model.predict(X_imputed)

# Calculate metrics
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

# Print results
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R²): {r2:.4f}")

# Extract and Sort Feature Importance
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': X.columns, 
    'importance': importances
})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

# Visualization of Top Features
top_n = 15
top_features = feature_importance_df.head(top_n)

# Normalize the importance values to a 0-1 scale
norm = mcolors.Normalize(vmin=top_features['importance'].min(), vmax=top_features['importance'].max())
# Generate the colors from the viridis colormap
colors = cm.viridis(norm(top_features['importance']))

green = '#009E73'
yellow = '#E69F00'
blue = '#56B4E9'
red = '#CC79A7'
orange = '#D55E00'
light_yellow = '#F0E442'

fig = plt.figure(figsize=(12, 8))
plt.barh(top_features['feature'], top_features['importance'], color=blue)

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

# Add value labels to the end of each bar
for i, v in enumerate(top_features['importance']):
    plt.text(
        v,              # x-coordinate (end of the bar)
        i,              # y-coordinate (index of the bar)
        f' {v:.4f}',    # The text, formatted to 4 decimal places, with a leading space
        va='center',    # Vertical alignment
        fontsize=10,    # Adjust size as needed
        color=text_color
    )

plt.xlabel('Importance Score')
plt.title('Top Factors Influencing Metacritic Score')
plt.gca().invert_yaxis()  # Put the most important feature at the top
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()

fig.patch.set_facecolor(grey)
plt.gca().set_facecolor(grey)

out_name = 'feature_importance_no_rec.png'
plt.savefig(out_name, dpi=300)

# Print the top features as a list
print(top_features)
