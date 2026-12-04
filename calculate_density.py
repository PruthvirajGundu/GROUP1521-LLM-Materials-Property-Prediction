import pandas as pd
from pymatgen.core import Structure

print("Loading MP-20 dataset...")

df = pd.read_csv("data/mp20.csv")

densities = []

print("Calculating density for materials...")

for i, row in df.iterrows():
    try:
        structure = Structure.from_str(row["cif"], fmt="cif")
        densities.append(structure.density)
    except Exception:
        densities.append(None)

df["density"] = densities

df = df.dropna(subset=["density"])

df = df[["pretty_formula", "density"]]

df = df.rename(columns={
    "pretty_formula": "composition"
})

df.to_csv("data/density_dataset.csv", index=False)

print("\nDensity dataset completed!")
print("Total materials:", len(df))
print(df.head(10))
print("\nSaved to data/density_dataset.csv")