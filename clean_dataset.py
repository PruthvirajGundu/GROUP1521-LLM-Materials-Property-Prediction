import pandas as pd

print("Loading MP-20 dataset...")

df = pd.read_csv("data/mp20.csv")

# Keep only required columns
df = df[[
    "pretty_formula",
    "formation_energy_per_atom",
    "band_gap"
]]

# Rename columns
df = df.rename(columns={
    "pretty_formula": "composition",
    "formation_energy_per_atom": "formation_energy",
    "band_gap": "band_gap"
})

# Remove missing values
df = df.dropna()

# Remove invalid values
df = df[df["composition"].astype(str).str.strip() != ""]

# Save cleaned dataset
df.to_csv("data/mp20_clean.csv", index=False)

print("\nCleaning completed!")

print("Total materials:", len(df))

print("\nDataset columns:")
print(df.columns.tolist())

print("\nFirst 10 materials:")
print(df.head(10))

print("\nMissing values:")
print(df.isnull().sum())

print("\nSaved successfully to data/mp20_clean.csv")