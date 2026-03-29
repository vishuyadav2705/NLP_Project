import pandas as pd

# 🔹 Load dataset
df = pd.read_csv("pan_dataset.csv")

print("Before balancing:")
print(df['label'].value_counts())

# 🔹 Separate classes
df_1 = df[df['label'] == 1]  # plagiarized
df_0 = df[df['label'] == 0]  # non-plagiarized

# 🔹 Find minimum class size
min_size = min(len(df_1), len(df_0))

# 🔹 Undersample both to equal size
df_1_balanced = df_1.sample(n=min_size, random_state=42)
df_0_balanced = df_0.sample(n=min_size, random_state=42)

# 🔹 Combine and shuffle
df_balanced = pd.concat([df_1_balanced, df_0_balanced])
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# 🔹 Save new dataset
df_balanced.to_csv("pan_dataset_balanced.csv", index=False)

print("\nAfter balancing:")
print(df_balanced['label'].value_counts())

print(f"\nSaved balanced dataset with {len(df_balanced)} rows")