import pandas as pd
from matminer.datasets import load_dataset

print("Downloading Band Gap dataset...")

# Download the real dataset
df = load_dataset("matbench_expt_gap")

# Keep composition and band gap columns
df = df[["composition", "gap expt"]]

# Rename columns
df.columns = ["composition", "band_gap"]

# Add property name
df["property"] = "Band Gap"

# Add unit
df["unit"] = "eV"

# Save dataset
df.to_csv("data/band_gap.csv", index=False)

print("Dataset downloaded successfully!")
print("Total materials:", len(df))
print(df.head())