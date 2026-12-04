import requests
import pandas as pd
import time

URL = "https://datasets-server.huggingface.co/rows"

records = []

for offset in range(0, 3000, 100):
    params = {
        "dataset": "thor1/Alexandria",
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": 100
    }

    response = requests.get(URL, params=params, timeout=60)
    response.raise_for_status()

    rows = response.json()["rows"]

    for item in rows:
        records.append(item["row"])

    print(f"Downloaded {len(records)} records")

    time.sleep(0.2)

df = pd.DataFrame(records)

# Keep only required columns
required = ["formula", "composition", "energy_total", "nsites"]

df = df[required]

# Remove missing values
df = df.dropna(subset=["composition", "energy_total"])

# Save
df.to_csv("data/total_energy_dataset.csv", index=False)

print("\nDataset downloaded successfully!")
print("Total records:", len(df))
print(df.head())
print("\nColumns:", df.columns.tolist())