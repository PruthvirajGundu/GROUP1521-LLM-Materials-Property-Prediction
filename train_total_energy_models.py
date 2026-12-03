import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# ==========================================
# 1. LOAD DATA
# ==========================================

print("=" * 50)
print("TOTAL ENERGY MODEL TRAINING")
print("=" * 50)

df = pd.read_csv("data/total_energy_features.csv")

X = df.drop(columns=["energy_total"])
y = df["energy_total"]

print("Dataset:", X.shape)
print("Target:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 2. CREATE DIRECTORIES
# ==========================================

os.makedirs("models/total_energy", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []

# ==========================================
# 3. RANDOM FOREST
# ==========================================

print("\nTraining Random Forest...")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

pred = rf.predict(X_test)

results.append({
    "Property": "Total Energy",
    "Model": "Random Forest",
    "MAE": mean_absolute_error(y_test, pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    "R2": r2_score(y_test, pred)
})

with open("models/total_energy/random_forest.pkl", "wb") as f:
    pickle.dump(rf, f)

print("Random Forest completed!")

# ==========================================
# 4. XGBOOST
# ==========================================

print("\nTraining XGBoost...")

xgb = XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

pred = xgb.predict(X_test)

results.append({
    "Property": "Total Energy",
    "Model": "XGBoost",
    "MAE": mean_absolute_error(y_test, pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    "R2": r2_score(y_test, pred)
})

with open("models/total_energy/xgboost.pkl", "wb") as f:
    pickle.dump(xgb, f)

print("XGBoost completed!")

# ==========================================
# 5. NEURAL NETWORK
# ==========================================

print("\nTraining Neural Network...")

nn = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(128, 64),
        max_iter=150,
        early_stopping=True,
        random_state=42
    ))
])

nn.fit(X_train, y_train)

pred = nn.predict(X_test)

results.append({
    "Property": "Total Energy",
    "Model": "Neural Network",
    "MAE": mean_absolute_error(y_test, pred),
    "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
    "R2": r2_score(y_test, pred)
})

with open("models/total_energy/neural_network.pkl", "wb") as f:
    pickle.dump(nn, f)

print("Neural Network completed!")

# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/total_energy_results.csv",
    index=False
)

print("\n" + "=" * 50)
print("TOTAL ENERGY RESULTS")
print("=" * 50)

print(results_df.to_string(index=False))

print("\nResults saved: results/total_energy_results.csv")
print("Models saved: models/total_energy/")
print("\n3 TOTAL ENERGY MODELS TRAINED SUCCESSFULLY!")