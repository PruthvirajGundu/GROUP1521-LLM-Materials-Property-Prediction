import pandas as pd
import ast
import pickle

print("Loading Total Energy dataset...")

df = pd.read_csv("data/total_energy_dataset.csv")

# Load existing feature names
with open("models/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

print("Dataset rows:", len(df))
print("Existing features:", len(feature_names))

# Convert composition strings into dictionaries
def parse_composition(value):
    if isinstance(value, dict):
        return value
    return ast.literal_eval(value)

# Create feature matrix
features = []

for _, row in df.iterrows():
    composition = parse_composition(row["composition"])
    total_atoms = float(row["nsites"])

    feature_row = {}

    for name in feature_names:
        if name.startswith("element_"):
            element = name.replace("element_", "")
            feature_row[name] = composition.get(element, 0) / total_atoms

        elif name == "number_of_elements":
            feature_row[name] = len(composition)

        elif name == "total_atoms":
            feature_row[name] = total_atoms

        else:
            feature_row[name] = 0

    features.append(feature_row)

feature_df = pd.DataFrame(features, columns=feature_names)

# Target: Total Energy in eV
feature_df["energy_total"] = df["energy_total"].values

# Remove invalid rows
feature_df = feature_df.dropna()

# Save
feature_df.to_csv("data/total_energy_features.csv", index=False)

print("\nFeature extraction completed!")
print("Total materials:", len(feature_df))
print("Total features:", len(feature_names))
print("Saved: data/total_energy_features.csv")
print(feature_df.head())