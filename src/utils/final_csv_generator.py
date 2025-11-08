import pandas as pd
import random

# Input as 2 raw csv files with only urls
# Load both CSV files
df1 = pd.read_csv("datasets/preprocessed/leigitimate_links_dataset.csv")
df2 = pd.read_csv("datasets/preprocessed/phish_links_dataset.csv")

# Combine both datasets
combined = pd.concat([df1, df2], ignore_index=True)

# Shuffle rows randomly
combined = combined.sample(frac=1, random_state=random.randint(0, 1000000)).reset_index(drop=True)

# Save to new CSV file
combined.to_csv("datasets/preprocessed/all.csv", index=False)

print("Combined and shuffled CSV saved as 'all.csv'")
