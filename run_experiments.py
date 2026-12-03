import os
import warnings
import numpy as np
import pandas as pd

from pymatgen.core import Composition, Element

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# =====================================================
# CRYSTAL PROJECT - REAL EXPERIMENTS
# =====================================================

os.makedirs("results", exist_ok=True)

RANDOM_STATE = 42

DATA_SIZES = [10, 25, 50, 75, 100]

PROPERTIES = {
    "Band Gap": ("band_gap_features.csv", "band_gap", "features"),
    "Formation Energy": ("mp20_features.csv", "formation_energy", "features"),
    "Density": ("density_dataset.csv", "density", "composition"),
    "Oxidation State": ("oxidation_state_dataset.csv", "oxidation_state_target", "composition"),
    "Total Energy": ("total_energy_features.csv", "energy_total", "features"),
}

TARGET_COLUMNS = [
    "band_gap",
    "formation_energy",
    "density",
    "oxidation_state_target",
    "energy_total",
    "total_energy",
]

# =====================================================
# COMPOSITION FEATURE EXTRACTION
# =====================================================

ELEMENTS = [Element.from_Z(z) for z in range(1, 119)]


def composition_features(formula):

    comp = Composition(str(formula))
    fractions = comp.fractional_composition.get_el_amt_dict()

    features = {}

    # Element composition fractions
    for element in ELEMENTS:
        features[f"element_{element.symbol}"] = fractions.get(
            element.symbol, 0.0
        )

    elements = comp.elements
    weights = [comp.get_atomic_fraction(e) for e in elements]

    atomic_numbers = [e.Z for e in elements]
    atomic_masses = [float(e.atomic_mass) for e in elements]

    electronegativities = [
        e.X for e in elements if e.X is not None
    ]

    features["number_of_elements"] = len(elements)
    features["total_atoms"] = float(comp.num_atoms)

    features["mean_atomic_number"] = np.average(
        atomic_numbers, weights=weights
    )

    features["max_atomic_number"] = max(atomic_numbers)
    features["min_atomic_number"] = min(atomic_numbers)

    features["mean_atomic_mass"] = np.average(
        atomic_masses, weights=weights
    )

    features["max_atomic_mass"] = max(atomic_masses)
    features["min_atomic_mass"] = min(atomic_masses)

    if electronegativities:

        features["mean_electronegativity"] = np.mean(
            electronegativities
        )

        features["max_electronegativity"] = max(
            electronegativities
        )

        features["min_electronegativity"] = min(
            electronegativities
        )

    else:

        features["mean_electronegativity"] = 0
        features["max_electronegativity"] = 0
        features["min_electronegativity"] = 0

    return features


# =====================================================
# LOAD AND PREPARE EACH PROPERTY
# =====================================================

def load_dataset(property_name):

    filename, target, data_type = PROPERTIES[property_name]

    path = os.path.join("data", filename)

    print(f"\nLoading {property_name}: {filename}")

    df = pd.read_csv(path)

    y = pd.to_numeric(df[target], errors="coerce")

    if data_type == "composition":

        X_rows = []
        y_values = []

        for i in range(len(df)):

            formula = df.loc[i, "composition"]
            target_value = y.iloc[i]

            if pd.isna(target_value):
                continue

            try:

                row_features = composition_features(formula)

                X_rows.append(row_features)
                y_values.append(target_value)

            except Exception:
                continue

        X = pd.DataFrame(X_rows)
        y = pd.Series(y_values)

    else:

        # Remove all target columns to prevent leakage
        X = df.drop(
            columns=[
                c for c in TARGET_COLUMNS
                if c in df.columns
            ],
            errors="ignore"
        )

        # Only numerical features
        X = X.select_dtypes(include="number")

        # Remove invalid values
        X = X.replace([np.inf, -np.inf], np.nan)

        valid = y.notna()

        X = X.loc[valid].reset_index(drop=True)
        y = y.loc[valid].reset_index(drop=True)

    X = X.replace([np.inf, -np.inf], np.nan)

    # Remove empty feature columns
    X = X.dropna(axis=1, how="all")

    print("Samples:", len(X))
    print("Features:", X.shape[1])

    return X, y


# =====================================================
# MODELS
# =====================================================

def create_models():

    return {

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ))
        ]),

        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1,
                objective="reg:squarederror"
            ))
        ]),

        "Neural Network": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPRegressor(
                hidden_layer_sizes=(128, 64),
                max_iter=150,
                early_stopping=True,
                random_state=42
            ))
        ])
    }


# =====================================================
# EVALUATION
# =====================================================

def evaluate(model, X_train, y_train, X_test, y_test):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    return mae, rmse, r2


# =====================================================
# EXPERIMENT 1: PROPERTY TYPE
# =====================================================

def property_type_experiment(datasets):

    results = []

    print("\n" + "=" * 60)
    print("PROPERTY TYPE EXPERIMENT")
    print("=" * 60)

    for property_name, (X, y) in datasets.items():

        print("\nPROPERTY:", property_name)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

        for model_name, model in create_models().items():

            print("Training:", model_name)

            try:

                mae, rmse, r2 = evaluate(
                    model,
                    X_train, y_train,
                    X_test, y_test
                )

                results.append({
                    "property": property_name,
                    "model": model_name,
                    "dataset_samples": len(X),
                    "training_samples": len(X_train),
                    "testing_samples": len(X_test),
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2
                })

                print(
                    f"MAE={mae:.5f} | "
                    f"RMSE={rmse:.5f} | "
                    f"R2={r2:.5f}"
                )

            except Exception as e:

                print("FAILED:", e)

        pd.DataFrame(results).to_csv(
            "results/property_type_experiment.csv",
            index=False
        )

    print("\nProperty Type Experiment saved.")

    return pd.DataFrame(results)


# =====================================================
# EXPERIMENT 2: DATA SIZE
# =====================================================

def data_size_experiment(datasets):

    results = []

    print("\n" + "=" * 60)
    print("DATA SIZE EXPERIMENT")
    print("=" * 60)

    for property_name, (X, y) in datasets.items():

        print("\nPROPERTY:", property_name)

        # Keep the same test set for all sizes
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )

        for percentage in DATA_SIZES:

            sample_count = max(
                10,
                int(len(X_train_full) * percentage / 100)
            )

            sample_count = min(
                sample_count,
                len(X_train_full)
            )

            # Fixed random subset for reproducibility
            X_subset = X_train_full.sample(
                n=sample_count,
                random_state=42
            )

            y_subset = y_train_full.loc[X_subset.index]

            print(
                f"\n{percentage}% training data "
                f"({sample_count} samples)"
            )

            for model_name, model in create_models().items():

                print("Training:", model_name)

                try:

                    mae, rmse, r2 = evaluate(
                        model,
                        X_subset, y_subset,
                        X_test, y_test
                    )

                    results.append({
                        "property": property_name,
                        "model": model_name,
                        "data_percentage": percentage,
                        "training_samples": sample_count,
                        "testing_samples": len(X_test),
                        "MAE": mae,
                        "RMSE": rmse,
                        "R2": r2
                    })

                    print(
                        f"MAE={mae:.5f} | "
                        f"RMSE={rmse:.5f} | "
                        f"R2={r2:.5f}"
                    )

                except Exception as e:

                    print("FAILED:", e)

            # Save after every data-size iteration
            pd.DataFrame(results).to_csv(
                "results/data_size_experiment.csv",
                index=False
            )

    print("\nData Size Experiment saved.")

    return pd.DataFrame(results)


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    print("\nCRYSTAL PROJECT EXPERIMENTS STARTING\n")

    datasets = {}

    # Load all five datasets
    for property_name in PROPERTIES:

        try:

            datasets[property_name] = load_dataset(
                property_name
            )

        except Exception as e:

            print(
                f"\nDATASET FAILED: {property_name}"
            )

            print(e)

    print("\nSuccessfully loaded properties:")
    print(list(datasets.keys()))

    # Run property type experiment
    property_results = property_type_experiment(
        datasets
    )

    # Run data size experiment
    size_results = data_size_experiment(
        datasets
    )

    print("\n" + "=" * 60)
    print("EXPERIMENTS FINISHED")
    print("=" * 60)

    print("\nFiles saved:")
    print("results/property_type_experiment.csv")
    print("results/data_size_experiment.csv")

    print("\nProperty Type Results:")
    print(property_results.to_string(index=False))

    print("\nData Size Results:")
    print(size_results.to_string(index=False))