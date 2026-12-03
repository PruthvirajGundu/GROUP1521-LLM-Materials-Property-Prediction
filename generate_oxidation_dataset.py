import pandas as pd
from pymatgen.core import Composition

# Read our materials dataset
df = pd.read_csv("data/mp20.csv")

results = []
failed = 0

print("Generating oxidation-state dataset...")

for index, row in df.iterrows():

    formula = row["pretty_formula"]

    try:
        composition = Composition(formula)

        guesses = composition.oxi_state_guesses()

        if not guesses:
            failed += 1
            continue

        oxidation_states = guesses[0]

        total_atoms = composition.num_atoms
        weighted_sum = 0

        for element, amount in composition.items():

            symbol = element.symbol

            if symbol not in oxidation_states:
                raise ValueError("Missing oxidation state")

            oxidation_state = oxidation_states[symbol]

            weighted_sum += amount * abs(oxidation_state)

        target = weighted_sum / total_atoms

        results.append({
            "material_id": row["material_id"],
            "composition": formula,
            "oxidation_state_target": target,
            "guessed_oxidation_states": str(oxidation_states)
        })

    except Exception:
        failed += 1

    if (index + 1) % 5000 == 0:
        print(f"Processed {index + 1}/{len(df)} materials")

# Save the dataset
oxidation_df = pd.DataFrame(results)

oxidation_df.to_csv(
    "data/oxidation_state_dataset.csv",
    index=False
)

print("\nDataset generation completed!")
print("Total materials:", len(df))
print("Successfully processed:", len(oxidation_df))
print("Failed/skipped:", failed)

print("\nFirst 10 rows:")
print(oxidation_df.head(10))

print("\nTarget statistics:")
print(oxidation_df["oxidation_state_target"].describe())