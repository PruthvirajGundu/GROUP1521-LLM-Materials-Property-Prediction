import pandas as pd
import numpy as np
from pymatgen.core import Composition

print("Loading cleaned dataset...")

df = pd.read_csv("data/mp20_clean.csv")

all_features = []

print("Extracting chemical features...")

for i, formula in enumerate(df["composition"]):

    comp = Composition(formula)
    fractions = comp.fractional_composition

    features = {}

    # Element fractions
    for element, fraction in fractions.items():
        features[f"element_{element.symbol}"] = float(fraction)

    # Atomic properties
    elements = list(fractions.elements)
    fraction_values = list(fractions.values())

    atomic_numbers = [element.Z for element in elements]

    features["number_of_elements"] = len(elements)
    features["total_atoms"] = comp.num_atoms

    features["mean_atomic_number"] = np.average(
        atomic_numbers,
        weights=fraction_values
    )

    features["max_atomic_number"] = max(atomic_numbers)
    features["min_atomic_number"] = min(atomic_numbers)

    features["atomic_number_std"] = np.std(atomic_numbers)

    features["composition_entropy"] = -sum(
        f * np.log(f)
        for f in fraction_values if f > 0
    )

    all_features.append(features)

    if (i + 1) % 5000 == 0:
        print(f"Processed {i + 1}/{len(df)} materials")

print("Creating feature table...")

features_df = pd.DataFrame(all_features).fillna(0)

# Add target properties
features_df["formation_energy"] = df["formation_energy"]
features_df["band_gap"] = df["band_gap"]

# Save features
features_df.to_csv("data/mp20_features.csv", index=False)

print("\nFeature extraction completed!")
print("Total materials:", len(features_df))
print("Total numerical features:", len(features_df.columns) - 2)
print("Saved to data/mp20_features.csv")

print("\nFirst 5 rows:")
print(features_df.head())