import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
file_path = 'only_games_cleaned.csv'
df = pd.read_csv(file_path)

# Define price categories
def categorize_price(price):
    if price < 500: 
        return r'< \$5'
    elif price < 1000: 
        return r'\$5 - \$10'
    elif price < 3000: 
        return r'\$10 - \$30'
    elif price < 6000: 
        return r'\$30 - \$60'
    else:
        return r'> \$60'

# Apply categorization
# Check if free 
is_free_mask = df['is_free'] == 1
df.loc[is_free_mask, 'price_category'] = 'Free'
# only USD
df = df[(df['mat_currency'] == 'USD') | is_free_mask].copy()
# categorize paid games
paid_mask = (df['price_category'] != 'Free')
df.loc[paid_mask, 'price_category'] = df.loc[paid_mask, 'mat_initial_price'].apply(categorize_price)

# Order of the categories int the chart
categories_order = [r'Free', r'< \$5', r'\$5 - \$10', r'\$10 - \$30', r'\$30 - \$60', r'> \$60']

# Count the number of games in each category
price_counts = df['price_category'].value_counts().reindex(categories_order, fill_value=0)
price_counts = price_counts[price_counts > 0]

# Plotting
fig, ax = plt.subplots(figsize=(12, 8))
colors = ['#009E73', '#E69F00', '#56B4E9', '#CC79A7', '#D55E00', '#F0E442']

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

num_slices = len(price_counts)
explode_values = [0.01] * max(0, num_slices - 3) + [0.05] + [0.2] + [0.2]

wedges, texts = plt.pie(
    price_counts, 
    labels=None, 
    startangle=140, 
    colors=colors[:len(price_counts)],
    explode=explode_values,
)

# Labeling Logic
kw = dict(arrowprops=dict(arrowstyle="-"), zorder=0, va="center")
total = price_counts.sum()
prev_y_text = None
font_size = 16

grey = '#F0F0F0'

for i, p in enumerate(wedges):
    # Calculate points
    ang = (p.theta2 - p.theta1)/2. + p.theta1
    y = np.sin(np.deg2rad(ang))
    x = np.cos(np.deg2rad(ang))
    cx, cy = p.center 
    
    # Prepare text
    pct = 100 * price_counts.iloc[i] / total
    label_text = f"{price_counts.index[i]}\n{pct:.1f}%"
    
    # Check index to decide placement, first inside, else last ones
    if i < 4:
        # position from center
        x_in = cx + 0.6 * x
        y_in = cy + 0.6 * y
        # text inside
        ax.text(x_in, y_in, label_text, ha='center', va='center', 
                fontsize=font_size, fontweight='bold', color=grey)
    # outside label for last 2
    else:
        x_edge = cx + 1.0 * x 
        y_edge = cy + 1.0 * y
        horizontalalignment = {-1: "right", 1: "left"}[int(np.sign(x))]
        kw["arrowprops"].update({"connectionstyle": f"angle,angleA=0,angleB={ang}"})
        
        # Push label further out
        x_text = 1.35 * np.sign(x)
        y_text = 1.4 * y
        # If we have a previous outside label, check for collision
        if prev_y_text is not None:
            # If the vertical distance is too small
            if abs(y_text - prev_y_text) < 0.25:
                # Push the current label further away
                if y_text < prev_y_text:
                    y_text -= 0.15
                else:
                    y_text += 0.15
        # Update tracker
        prev_y_text = y_text

        ax.annotate(label_text, xy=(x_edge, y_edge), xytext=(x_text, y_text),
                    horizontalalignment=horizontalalignment, fontsize=font_size, **kw)

plt.title('Market Share by Game Price Range', fontsize=20)
plt.axis('equal') 
plt.tight_layout()

grey = '#F0F0F0'
fig.patch.set_facecolor(grey)

sblue = '#171a21'
plt.rcParams['text.color'] = sblue
plt.rcParams['font.family'] = 'Poppins'

output_filename = 'price_market_share.png'
plt.savefig(output_filename)
print(f"Chart saved as {output_filename}")
