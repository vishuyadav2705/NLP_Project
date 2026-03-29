import pandas as pd

df = pd.read_csv("pan_dataset.csv")

print("Shape:", df.shape)
print("\nColumns:", df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nLabel distribution:")
print(df['label'].value_counts())