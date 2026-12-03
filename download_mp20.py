from datasets import load_dataset
import pandas as pd

print("Downloading MP-20 dataset...")

dataset = load_dataset("nimashoghi/mp20")

df = pd.concat(
    [dataset[split].to_pandas() for split in dataset.keys()],
    ignore_index=True
)

print("\nDownload successful!")
print("Total materials:", len(df))
print("\nColumns:", df.columns.tolist())

df.to_csv("data/mp20.csv", index=False)

print("\nSaved as data/mp20.csv")
print("\nChecking saved dataset...")

df = pd.read_csv("data/mp20.csv")

print("Dataset shape:", df.shape)

print(df[[
    "pretty_formula",
    "formation_energy_per_atom",
    "band_gap"
]].head(10))

print("\nMissing values:")
print(df[[
    "pretty_formula",
    "formation_energy_per_atom",
    "band_gap"
]].isnull().sum())