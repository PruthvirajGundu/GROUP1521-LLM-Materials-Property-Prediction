import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

features_df = pd.read_csv("data/mp20_features.csv")
materials_df = pd.read_csv("data/mp20.csv")
oxidation_df = pd.read_csv("data/oxidation_state_dataset.csv")

# --------------------------------------------------
# 2. Match material IDs with feature rows
# --------------------------------------------------

# Feature rows follow the original MP-20 dataset order
features_df["material_id"] = materials_df["material_id"].values

# Keep only elemental composition features
feature_columns = [
    col for col in features_df.columns
    if col.startswith("element_")
]

# Join oxidation targets with features
dataset = oxidation_df.merge(
    features_df[["material_id"] + feature_columns],
    on="material_id",
    how="inner"
)

# --------------------------------------------------
# 3. Prepare training data
# --------------------------------------------------

X = dataset[feature_columns]
y = dataset["oxidation_state_target"]

print("Dataset size:", dataset.shape)
print("Feature count:", len(feature_columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 4. Define models
# --------------------------------------------------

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

# --------------------------------------------------
# 5. Train and evaluate
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"{model_name} Results:")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    # Save model
    filename = (
        "models/oxidation_state_"
        + model_name.lower().replace(" ", "_")
        + ".pkl"
    )

    with open(filename, "wb") as file:
        pickle.dump(model, file)

    results.append({
        "property": "oxidation_state",
        "model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/oxidation_state_results.csv",
    index=False
)

# Append to main results file
main_file = "results/model_results.csv"

if os.path.exists(main_file):
    existing = pd.read_csv(main_file)
    combined = pd.concat(
        [existing, results_df],
        ignore_index=True
    )
    combined.to_csv(main_file, index=False)
else:
    results_df.to_csv(main_file, index=False)

print("\n" + "=" * 50)
print("OXIDATION STATE TRAINING COMPLETED!")
print("=" * 50)

print(results_df)
print("\nAll models saved successfully!")