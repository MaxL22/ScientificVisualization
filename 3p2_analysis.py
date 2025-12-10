import pandas as pd

def analyze_clusters(file_path):
    # Load the dataset
    df = pd.read_csv(file_path)

    # Verify cluster_id exists
    if 'cluster_id' not in df.columns:
        print("Error: The dataset does not contain a 'cluster_id' column.")
        return

    # Identify all genre columns (assumes they start with 'genre_')
    genre_cols = [col for col in df.columns if col.startswith('genre_')]

    # Group the data by cluster
    grouped = df.groupby('cluster_id')

    print(f"Analysis of {len(grouped)} clusters:\n")

    for cluster_id, group in grouped:
        print(f"--- Cluster {cluster_id} ---")
        
        # 1. Average Metacritic Score
        avg_score = group['metacritic_score'].mean()
        print(f"Average Metacritic Score: {avg_score:.2f}")

        # 2. Average Price
        # Assuming 'mat_final_price' is in cents, divide by 100 to get dollars
        avg_price = group['mat_final_price'].mean() / 100.0
        print(f"Average Price: ${avg_price:.2f}")

        # 3. List of Top 5 Games
        # Sorted by Metacritic score (descending), tie-broken by total recommendations
        top_games = group.sort_values(
            by=['metacritic_score', 'recommendations_total'], 
            ascending=[False, False]
        ).head(5)['name'].tolist()
        
        print(f"Top 5 Games: {', '.join(top_games)}")

        # 4. Number of games for each genre
        # Sum the one-hot encoded columns for this cluster
        genre_counts = group[genre_cols].sum()
        
        # Filter to show only genres that actually appear in this cluster
        active_genres = genre_counts[genre_counts > 0].sort_values(ascending=False)
        
        print("Genre Counts:")
        if active_genres.empty:
            print("  (No genres associated)")
        else:
            for genre, count in active_genres.items():
                # Clean the genre name (remove 'genre_' prefix) for better readability
                clean_name = genre.replace('genre_', '')
                print(f"  {clean_name}: {int(count)}")
        
        print("\n") # Newline between clusters

# Execute the analysis on the file
if __name__ == "__main__":
    analyze_clusters('steam_scientific_clusters.csv')
