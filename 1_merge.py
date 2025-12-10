import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

# One-hot encoding helper function
def process_category(df_link, df_dim, link_id_col, dim_id_col, name_col, prefix):
    merged = df_link.merge(df_dim, left_on=link_id_col, right_on=dim_id_col)
    merged = merged.dropna(subset=[name_col])
    merged[name_col] = merged[name_col].astype(str)
    grouped = merged.groupby('appid')[name_col].apply(list).reset_index()
    mlb = MultiLabelBinarizer()
    matrix = mlb.fit_transform(grouped[name_col])
    feature_names = [f"{prefix}_{cls}" for cls in mlb.classes_]
    df_encoded = pd.DataFrame(matrix, columns=feature_names)
    df_encoded['appid'] = grouped['appid']
    return df_encoded, feature_names

# Load Data
df_apps_orig = pd.read_csv('applications.csv')
df_apps = df_apps_orig[df_apps_orig.iloc[:, 2] == "game"].copy()
cols_to_delete = ['type', 'short_description', 'supported_languages', 'header_image', 'background', 'mat_supports_windows', 'mat_supports_mac', 'mat_supports_linux', 'mat_pc_os_min', 'mat_pc_processor_min', 'mat_pc_memory_min', 'mat_pc_graphics_min', 'mat_pc_os_rec', 'mat_pc_processor_rec', 'mat_pc_memory_rec', 'mat_pc_graphics_rec', 'created_at', 'updated_at']
df_apps.drop(columns=cols_to_delete, inplace=True) # Clean useless columns

df_app_genres = pd.read_csv('application_genres.csv')
df_genres = pd.read_csv('genres.csv')

df_app_devs = pd.read_csv('application_developers.csv')
df_devs = pd.read_csv('developers.csv')

df_app_platforms = pd.read_csv('application_platforms.csv')
df_platforms = pd.read_csv('platforms.csv')

# One-hot encoding for platforms and genres
df_plat, plat_cols = process_category(df_app_platforms, df_platforms, 'platform_id', 'id', 'name', 'plat')
df_gen, gen_cols = process_category(df_app_genres, df_genres, 'genre_id', 'id', 'name', 'genre')

df_final = df_apps.copy()
df_final = df_final.merge(df_plat, on='appid', how='left')
df_final = df_final.merge(df_gen, on='appid', how='left')
df_final = df_final.merge(df_app_devs, on='appid', how='left')

# Change True/False and fill data
df_final.replace({True: 1, False: 0}, inplace=True)
df_final = df_final.fillna(0)

# Output the version with games only
output_filename = "merged_games_only.csv"
df_final.to_csv(output_filename, index=False)

# Output the full version without categories
df_apps_orig = df_apps_orig.merge(df_app_devs, on='appid', how='left')
cols_to_delete = ['short_description', 'supported_languages', 'header_image', 'background', 'mat_final_price', 'mat_discount_percent', 'mat_supports_windows', 'mat_supports_mac', 'mat_supports_linux', 'mat_pc_os_min', 'mat_pc_processor_min', 'mat_pc_memory_min', 'mat_pc_graphics_min', 'mat_pc_os_rec', 'mat_pc_processor_rec', 'mat_pc_memory_rec', 'mat_pc_graphics_rec', 'created_at', 'updated_at']
df_apps_orig.drop(columns=cols_to_delete, inplace=True) # Clean useless columns
df_apps_orig.replace({True: 1, False: 0}, inplace=True)
df_apps_orig = df_apps_orig.fillna(0)
df_apps_orig['release_date'] = pd.to_datetime(df_apps_orig['release_date'], format='mixed', errors='coerce')
df_apps_orig['release_date'] = df_apps_orig['release_date'].astype('int64') // 10**9
df_apps_orig.loc[df_apps_orig['release_date'] < 0, 'release_date'] = -1

output_filename2 = "full_cleaned.csv"
df_apps_orig.to_csv(output_filename2, index=False)

# Full with dev, only games
df_apps_orig = df_apps_orig[df_apps_orig.iloc[:, 2] == "game"].copy()
output_filename2 = "only_games_cleaned.csv"
df_apps_orig.to_csv(output_filename2, index=False)
