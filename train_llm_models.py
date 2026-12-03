
import os
import numpy as np
import pandas as pd
import torch
import joblib

from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# SETTINGS
# ==========================================

MODEL_NAME = "allenai/scibert_scivocab_uncased"
BATCH_SIZE = 16

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("=" * 60)
print("LLM MATERIAL PROPERTY REGRESSION")
print("=" * 60)

# ==========================================
# 1. LOAD DATA
# ==========================================

print("\nLoading datasets...")

data = pd.read_csv("data/mp20_clean.csv")
density_data = pd.read_csv("data/density_dataset.csv")

if len(data) != len(density_data):
    raise ValueError("Dataset row counts do not match!")

data["density"] = density_data["density"]

data = data.dropna(
    subset=["composition", "band_gap", "formation_energy", "density"]
).reset_index(drop=True)
data = data.sample(n=min(5000, len(data)), random_state=42).reset_index(drop=True)
compositions = data["composition"].astype(str).tolist()

properties = [
    "band_gap",
    "formation_energy",
    "density"
]

print("Materials:", len(data))

# ==========================================
# 2. LOAD SCI-BERT
# ==========================================

print("\nLoading SciBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
llm = AutoModel.from_pretrained(MODEL_NAME)

llm.eval()
llm.to("cpu")

print("SciBERT loaded on CPU!")

# ==========================================
# 3. EXTRACT EMBEDDINGS
# ==========================================

print("\nExtracting composition embeddings...")

unique_compositions = list(dict.fromkeys(compositions))

print("Unique compositions:", len(unique_compositions))

cache_file = "models/llm_embeddings.npy"
composition_cache = "models/llm_compositions.csv"

if (
    os.path.exists(cache_file)
    and os.path.exists(composition_cache)
):

    cached_compositions = pd.read_csv(
        composition_cache
    )["composition"].astype(str).tolist()

    if cached_compositions == unique_compositions:

        embeddings_unique = np.load(cache_file)

        print("Existing embedding cache loaded!")

    else:

        embeddings_unique = None

else:

    embeddings_unique = None


if embeddings_unique is None:

    embedding_list = []

    for start in range(
        0,
        len(unique_compositions),
        BATCH_SIZE
    ):

        batch_compositions = unique_compositions[
            start:start + BATCH_SIZE
        ]

        texts = [
            "Scientific material composition: " + formula
            for formula in batch_compositions
        ]

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )

        with torch.no_grad():

            outputs = llm(**inputs)

            token_embeddings = outputs.last_hidden_state

            attention_mask = inputs["attention_mask"]

            mask = attention_mask.unsqueeze(-1).expand(
                token_embeddings.size()
            ).float()

            summed_embeddings = torch.sum(
                token_embeddings * mask,
                dim=1
            )

            summed_mask = torch.clamp(
                mask.sum(dim=1),
                min=1e-9
            )

            mean_embeddings = (
                summed_embeddings / summed_mask
            )

        batch_embeddings = mean_embeddings.cpu().numpy()

        embedding_list.extend(batch_embeddings)

        completed = min(
            start + BATCH_SIZE,
            len(unique_compositions)
        )

        if completed % 1000 < BATCH_SIZE:

            print(
                f"Processed {completed}/"
                f"{len(unique_compositions)} compositions"
            )

        # Save progress periodically
        if completed % 1000 < BATCH_SIZE:

            np.save(
                cache_file,
                np.array(embedding_list, dtype=np.float32)
            )

            pd.DataFrame({
                "composition": unique_compositions[:completed]
            }).to_csv(
                composition_cache,
                index=False
            )

    embeddings_unique = np.array(
        embedding_list,
        dtype=np.float32
    )

    np.save(cache_file, embeddings_unique)

    pd.DataFrame({
        "composition": unique_compositions
    }).to_csv(
        composition_cache,
        index=False
    )

print(
    "Embedding shape:",
    embeddings_unique.shape
)

# ==========================================
# 4. MAP EMBEDDINGS TO DATA
# ==========================================

embedding_lookup = {
    composition: embeddings_unique[i]
    for i, composition in enumerate(unique_compositions)
}

X = np.array([
    embedding_lookup[composition]
    for composition in compositions
])

print("Feature matrix:", X.shape)

# ==========================================
# 5. TRAIN LLM REGRESSION MODELS
# ==========================================

results = []

for property_name in properties:

    print("\n" + "=" * 50)
    print("Training LLM Regression:", property_name)
    print("=" * 50)

    y = data[property_name].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Pipeline([

        ("scaler", StandardScaler()),

        ("regressor", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            max_iter=150,
            early_stopping=True,
            random_state=42
        ))

    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)

    model_path = f"models/{property_name}_llm.pkl"

    joblib.dump(model, model_path)

    results.append({

        "property": property_name,
        "model": "LLM",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2

    })

# ==========================================
# 6. SAVE RESULTS
# ==========================================

llm_results = pd.DataFrame(results)

llm_results.to_csv(
    "results/llm_results.csv",
    index=False
)

# Update main model results
main_file = "results/model_results.csv"

if os.path.exists(main_file):

    old_results = pd.read_csv(main_file)

    # Remove existing LLM results if rerunning
    old_results = old_results[
        old_results["model"].str.lower() != "llm"
    ]

    combined = pd.concat(
        [old_results, llm_results],
        ignore_index=True
    )

else:

    combined = llm_results

combined.to_csv(
    main_file,
    index=False
)

print("\n" + "=" * 60)
print("LLM REGRESSION COMPLETED!")
print("=" * 60)

print("\nLLM RESULTS:")
print(llm_results)

print("\nSaved models:")
print("models/band_gap_llm.pkl")
print("models/formation_energy_llm.pkl")
print("models/density_llm.pkl")

print("\nResults saved:")
print("results/llm_results.csv")
print("results/model_results.csv")
