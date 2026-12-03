import os
import ast
import pickle
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================
# 1. LOAD DATA
# ============================================

print("=" * 60)
print("TOTAL ENERGY - SCI-BERT LLM MODEL")
print("=" * 60)

df = pd.read_csv("data/total_energy_dataset.csv")

df = df.dropna(subset=["composition", "energy_total"]).reset_index(drop=True)

compositions = df["composition"].astype(str).tolist()
targets = df["energy_total"].values

print("Materials:", len(df))

# ============================================
# 2. PREPARE COMPOSITION TEXT
# ============================================

def composition_to_text(value):
    composition = ast.literal_eval(value)

    return " ".join(
        f"{element} {amount}"
        for element, amount in sorted(composition.items())
    )

texts = [composition_to_text(c) for c in compositions]

print("Composition text prepared!")

# ============================================
# 3. LOAD SCI-BERT
# ============================================

MODEL_NAME = "allenai/scibert_scivocab_uncased"

print("\nLoading SciBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

bert = AutoModel.from_pretrained(MODEL_NAME)

bert.eval()

device = torch.device("cpu")
bert.to(device)

print("SciBERT loaded!")

# ============================================
# 4. GENERATE EMBEDDINGS
# ============================================

embedding_file = "models/total_energy/llm_embeddings.npy"

os.makedirs("models/total_energy", exist_ok=True)
os.makedirs("results", exist_ok=True)

if os.path.exists(embedding_file):

    print("\nLoading cached embeddings...")

    embeddings = np.load(embedding_file)

    if len(embeddings) != len(texts):
        print("Cache size mismatch. Regenerating embeddings...")
        os.remove(embedding_file)
        embeddings = None

else:
    embeddings = None

if embeddings is None:

    print("\nGenerating SciBERT embeddings...")

    all_embeddings = []

    BATCH_SIZE = 16

    with torch.no_grad():

        for start in range(0, len(texts), BATCH_SIZE):

            batch_texts = texts[start:start + BATCH_SIZE]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            outputs = bert(**encoded)

            hidden = outputs.last_hidden_state

            mask = encoded["attention_mask"].unsqueeze(-1)

            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

            all_embeddings.append(pooled.cpu().numpy())

            print(
                f"Processed {min(start + BATCH_SIZE, len(texts))}"
                f"/{len(texts)} materials"
            )

    embeddings = np.vstack(all_embeddings)

    np.save(embedding_file, embeddings)

    print("Embeddings saved!")

# ============================================
# 5. TRAIN / TEST SPLIT
# ============================================

print("\nEmbedding shape:", embeddings.shape)

X_train, X_test, y_train, y_test = train_test_split(
    embeddings,
    targets,
    test_size=0.2,
    random_state=42
)

# ============================================
# 6. TRAIN REGRESSION MODEL
# ============================================

print("\nTraining SciBERT + Neural Regression model...")

llm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", MLPRegressor(
        hidden_layer_sizes=(128, 64),
        max_iter=150,
        early_stopping=True,
        random_state=42
    ))
])

llm_model.fit(X_train, y_train)

print("Training completed!")

# ============================================
# 7. EVALUATION
# ============================================

predictions = llm_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n" + "=" * 60)
print("TOTAL ENERGY - LLM RESULTS")
print("=" * 60)

print("MAE :", mae)
print("RMSE:", rmse)
print("R2  :", r2)

# ============================================
# 8. SAVE MODEL
# ============================================

model_bundle = {
    "model": llm_model,
    "model_name": MODEL_NAME,
    "target": "energy_total",
    "embedding_size": embeddings.shape[1]
}

with open(
    "models/total_energy/llm_regressor.pkl",
    "wb"
) as f:

    pickle.dump(model_bundle, f)

print("\nLLM model saved!")

# ============================================
# 9. SAVE RESULTS
# ============================================

results = pd.DataFrame([{
    "Property": "Total Energy",
    "Model": "LLM (SciBERT)",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2
}])

results.to_csv(
    "results/total_energy_llm_results.csv",
    index=False
)

print("\nResults saved:")
print("results/total_energy_llm_results.csv")

print("\nModel saved:")
print("models/total_energy/llm_regressor.pkl")

print("\nEmbeddings saved:")
print("models/total_energy/llm_embeddings.npy")

print("\n" + "=" * 60)
print("TOTAL ENERGY LLM TRAINING COMPLETED!")
print("PROJECT MODEL 20/20 TRAINING COMPLETE!")
print("=" * 60)