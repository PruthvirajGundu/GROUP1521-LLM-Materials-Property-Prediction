
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# ==========================================
# 1. LOAD DATA
# ==========================================

print("=" * 60)
print("LOADING DATASETS")
print("=" * 60)

features = pd.read_csv("data/mp20_features.csv")
density_data = pd.read_csv("data/density_dataset.csv")

features["density"] = density_data["density"]

properties = [
    "band_gap",
    "formation_energy",
    "density"
]

algorithms = [
    "random_forest",
    "xgboost",
    "neural_network"
]

os.makedirs("results", exist_ok=True)

# ==========================================
# 2. MODEL COMPARISON EXPERIMENT
# ==========================================

print("\nRUNNING MODEL COMPARISON")

comparison = pd.read_csv("results/model_results.csv")

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Best model for each property
best_models = comparison.loc[
    comparison.groupby("property")["MAE"].idxmin()
].reset_index(drop=True)

best_models.to_csv(
    "results/best_models.csv",
    index=False
)

print("\nMODEL COMPARISON:")
print(comparison)

print("\nBEST MODELS:")
print(best_models)

# ==========================================
# 3. PROPERTY TYPE EXPERIMENT
# ==========================================

print("\nRUNNING PROPERTY TYPE EXPERIMENT")

property_summary = comparison.groupby(
    ["property", "model"]
)[["MAE", "RMSE", "R2"]].mean().reset_index()

property_summary.to_csv(
    "results/property_type_results.csv",
    index=False
)

print("\nPROPERTY PERFORMANCE:")
print(property_summary)

# ==========================================
# 4. DATA SIZE EXPERIMENT
# ==========================================

print("\nRUNNING DATA SIZE EXPERIMENT")

data_sizes = [0.10, 0.25, 0.50, 1.00]

size_results = []

for property_name in properties:

    print(f"\nPROPERTY: {property_name}")

    X = features.drop(
        columns=["band_gap", "formation_energy", "density"]
    )

    y = features[property_name]

    # Fixed test data for fair comparison
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    for size in data_sizes:

        # Select training subset
        if size < 1.0:

            X_subset, _, y_subset, _ = train_test_split(
                X_train_full,
                y_train_full,
                train_size=size,
                random_state=42
            )

        else:

            X_subset = X_train_full
            y_subset = y_train_full

        print(
            f"\nTraining with {int(size * 100)}% data "
            f"({len(X_subset)} samples)"
        )

        models = {

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),

            "XGBoost": XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                random_state=42,
                n_jobs=-1
            ),

            "Neural Network": Pipeline([
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    max_iter=150,
                    early_stopping=True,
                    random_state=42
                ))
            ])
        }

        for model_name, model in models.items():

            print(f"Model: {model_name}")

            model.fit(X_subset, y_subset)

            predictions = model.predict(X_test)

            mae = mean_absolute_error(
                y_test, predictions
            )

            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            r2 = r2_score(
                y_test, predictions
            )

            size_results.append({

                "property": property_name,
                "model": model_name,
                "data_percentage": int(size * 100),
                "training_samples": len(X_subset),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2

            })

            print(
                f"MAE: {mae:.4f} | "
                f"RMSE: {rmse:.4f} | "
                f"R2: {r2:.4f}"
            )

# ==========================================
# 5. SAVE RESULTS
# ==========================================

size_df = pd.DataFrame(size_results)

size_df.to_csv(
    "results/data_size_results.csv",
    index=False
)

print("\n" + "=" * 60)
print("ALL EXPERIMENTS COMPLETED!")
print("=" * 60)

print("\nSaved result files:")

print("1. results/model_comparison.csv")
print("2. results/best_models.csv")
print("3. results/property_type_results.csv")
print("4. results/data_size_results.csv")

print("\nDATA SIZE RESULTS:")
print(size_df)

print("\nPROJECT EXPERIMENTS FINISHED!")
