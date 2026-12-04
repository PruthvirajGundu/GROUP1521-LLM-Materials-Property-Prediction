import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

print("Loading datasets...")

features = pd.read_csv("data/mp20_features.csv")
density_data = pd.read_csv("data/density_dataset.csv")

if len(features) != len(density_data):
    raise ValueError("Dataset row counts do not match!")

# Add density target
features["density"] = density_data["density"]

# Input features
X = features.drop(
    columns=["band_gap", "formation_energy", "density"]
)

y = features["density"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "random_forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "xgboost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1
    ),

    "neural_network": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            max_iter=150,
            early_stopping=True,
            random_state=42
        ))
    ])
}

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []

for name, model in models.items():

    print(f"\nTraining Density - {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    joblib.dump(
        model,
        f"models/density_{name}.pkl"
    )

    results.append({
        "property": "density",
        "model": name.replace("_", " ").title(),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Save density results
new_results = pd.DataFrame(results)

old_results = pd.read_csv("results/model_results.csv")

combined_results = pd.concat(
    [old_results, new_results],
    ignore_index=True
)

combined_results.to_csv(
    "results/model_results.csv",
    index=False
)

print("\nDensity training completed!")
print("3 Density models saved!")
print("\n", new_results)