from fastapi import APIRouter, HTTPException
import os
import pandas as pd

router = APIRouter(prefix="/experiments", tags=["Experiments"])

RESULTS_DIR = "results"


@router.get("/data-size")
def get_data_size_results():
    path = os.path.join(RESULTS_DIR, "data_size_experiment.csv")

    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Data size experiment has not been run yet."
        )

    df = pd.read_csv(path)
    return {"results": df.to_dict(orient="records")}


@router.get("/property-type")
def get_property_type_results():
    path = os.path.join(RESULTS_DIR, "property_type_experiment.csv")

    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail="Property type experiment has not been run yet."
        )

    df = pd.read_csv(path)
    return {"results": df.to_dict(orient="records")}


@router.get("/dataset-info")
def get_dataset_info():
    datasets = {
        "Band Gap": ("mp20_features.csv", "band_gap"),
        "Formation Energy": ("mp20_features.csv", "formation_energy"),
        "Density": ("density_dataset.csv", "density"),
        "Total Energy": ("total_energy_features.csv", "energy_total"),
        "Oxidation State": (
            "oxidation_state_dataset.csv",
            "oxidation_state_target"
        )
    }

    information = {}
    total_records = 0
    total_training = 0
    total_testing = 0

    for property_name, (filename, target) in datasets.items():
        path = os.path.join("data", filename)

        if not os.path.exists(path):
            information[property_name] = {"records": 0}
            continue

        df = pd.read_csv(path)
        count = int(pd.to_numeric(df[target], errors="coerce").notna().sum())

        training = int(count * 0.8)
        testing = count - training

        information[property_name] = {
            "records": count,
            "training": training,
            "testing": testing
        }

        total_records += count
        total_training += training
        total_testing += testing

    return {
        "total_records": total_records,
        "total_training": total_training,
        "total_testing": total_testing,
        "properties": information
    }