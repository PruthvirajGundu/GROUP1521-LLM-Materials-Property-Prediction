import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load saved SciBERT embeddings
compositions = pd.read_csv("models/llm_compositions.csv")
embeddings = np.load("models/llm_embeddings.npy")

# 2. Load oxidation-state dataset
oxidation_df = pd.read_csv("data/oxidation_state_dataset.csv")

# 3. Match chemical compositions
# Average labels if a formula appears more than once
targets = (
    oxidation_df.groupby("composition")["oxidation_state_target"]
    .mean()
    .reset_index()
)

dataset = compositions.merge(
    targets,
    on="composition",
    how="inner"
)

# 4. Match embedding rows
X = embeddings[
    compositions["composition"].isin(dataset["composition"])
]

# Align target rows with embedding order
dataset = compositions.merge(
    targets,
    on="composition",
    how="inner"
)

y = dataset["oxidation_state_target"].values

print("Matched materials:", len(y))
print("Embedding shape:", X.shape)

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 6. Create regression model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", MLPRegressor(
        hidden_layer_sizes=(128, 64),
        max_iter=150,
        early_stopping=True,
        random_state=42
    ))
])

# 7. Train
print("\nTraining SciBERT LLM regression model...")

model.fit(X_train, y_train)

# 8. Predict
predictions = model.predict(X_test)

# 9. Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nSciBERT Oxidation State Results")
print("--------------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

# 10. Save model
with open("models/oxidation_state_llm.pkl", "wb") as f:
    pickle.dump(model, f)

# 11. Save results
results = pd.DataFrame([{
    "property": "oxidation_state",
    "model": "LLM",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(
    "results/oxidation_state_llm_results.csv",
    index=False
)

# Append to main results
main_file = "results/model_results.csv"

existing = pd.read_csv(main_file)

existing = pd.concat(
    [existing, results],
    ignore_index=True
)

existing.to_csv(main_file, index=False)

print("\nLLM model saved successfully!")
print("File: models/oxidation_state_llm.pkl")