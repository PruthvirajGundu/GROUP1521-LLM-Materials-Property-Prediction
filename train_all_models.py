import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

print("=" * 60)
print("CRYSTAL PROJECT - MODEL TRAINING")
print("=" * 60)

# Load dataset
df = pd.read_csv("data/mp20_features.csv")

targets = ["band_gap", "formation_energy"]

# Input features
X = df.drop(columns=targets)

# Save feature names for prediction API
feature_names = list(X.columns)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(feature_names, "models/feature_names.pkl")

results = []

for target in targets:

    print("\n" + "=" * 50)
    print("Training for:", target)
    print("=" * 50)

    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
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

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        r2 = r2_score(y_test, predictions)

        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R2 Score:", round(r2, 4))

        # Save model
        filename = f"models/{target}_{model_name.lower().replace(' ', '_')}.pkl"

        joblib.dump(model, filename)

        print("Saved:", filename)

        results.append({
            "property": target,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

# Save all results
results_df = pd.DataFrame(results)

results_df.to_csv("results/model_results.csv", index=False)

print("\n" + "=" * 60)
print("ALL MODEL TRAINING COMPLETED!")
print("=" * 60)

print("\nFinal Comparison:")

print(results_df.to_string(index=False))

print("\nResults saved to results/model_results.csv")
print("Models saved inside models folder")