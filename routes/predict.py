
from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
import torch

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from pymatgen.core import Composition
from transformers import AutoTokenizer, AutoModel

# ==========================================
# CONFIGURATION
# ==========================================

router = APIRouter()

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SCIBERT_NAME = "allenai/scibert_scivocab_uncased"

FEATURE_NAMES = joblib.load(MODEL_DIR / "feature_names.pkl")
ELEMENT_FEATURES = [
    name for name in FEATURE_NAMES
    if name.startswith("element_")
]

SUPPORTED_PROPERTIES = {
    "band gap": "band_gap",
    "formation energy": "formation_energy",
    "density": "density",
    "total energy": "total_energy",
    "oxidation state": "oxidation_state"
}

PROPERTY_LABELS = {
    "band_gap": "Band Gap",
    "formation_energy": "Formation Energy",
    "density": "Density",
    "total_energy": "Total Energy",
    "oxidation_state": "Oxidation State"
}

UNITS = {
    "band_gap": "eV",
    "formation_energy": "eV/atom",
    "density": "g/cm³",
    "total_energy": "eV",
    "oxidation_state": ""
}

# Models are loaded once and reused.
MODEL_CACHE = {}

# SciBERT is loaded only when an LLM prediction is requested.
TOKENIZER = None
SCIBERT = None


# ==========================================
# REQUEST FORMAT
# ==========================================

class PredictionRequest(BaseModel):
    composition: str
    property: str


# ==========================================
# LOAD MODEL FILES
# ==========================================


def load_model(property_name, model_name):

    key = (property_name, model_name)

    if key in MODEL_CACHE:
        return MODEL_CACHE[key]

    # Total Energy models
    if property_name == "total_energy":

        if model_name == "llm":
            path = MODEL_DIR / "total_energy" / "llm_regressor.pkl"
        else:
            path = MODEL_DIR / "total_energy" / f"{model_name}.pkl"

        with open(path, "rb") as file:
            model = pickle.load(file)

    # Oxidation State models
    elif property_name == "oxidation_state":

        path = MODEL_DIR / f"oxidation_state_{model_name}.pkl"

        with open(path, "rb") as file:
            model = pickle.load(file)

    # Other properties
    else:

        path = MODEL_DIR / f"{property_name}_{model_name}.pkl"

        model = joblib.load(path)

    MODEL_CACHE[key] = model

    return model



# ==========================================
# LOAD SCIBERT
# ==========================================

def load_scibert():

    global TOKENIZER, SCIBERT

    if TOKENIZER is None or SCIBERT is None:

        TOKENIZER = AutoTokenizer.from_pretrained(
            SCIBERT_NAME
        )

        SCIBERT = AutoModel.from_pretrained(
            SCIBERT_NAME
        )

        SCIBERT.eval()
        SCIBERT.to("cpu")

    return TOKENIZER, SCIBERT


# ==========================================
# GENERATE SCIBERT EMBEDDING
# ==========================================

def generate_embedding(text, max_length=64):

    tokenizer, bert = load_scibert()

    inputs = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = bert(**inputs)

        hidden = outputs.last_hidden_state

        mask = inputs["attention_mask"].unsqueeze(-1)

        pooled = (
            (hidden * mask).sum(dim=1) /
            mask.sum(dim=1).clamp(min=1e-9)
        )

    return pooled.cpu().numpy()


# ==========================================
# MP20 FEATURES
# BAND GAP / FORMATION ENERGY / DENSITY
# ==========================================

def build_mp20_features(comp):

    fractional = comp.fractional_composition

    elements = list(fractional.elements)
    fractions = list(fractional.values())

    atomic_numbers = [
        element.Z for element in elements
    ]

    feature_values = {
        name: 0.0 for name in FEATURE_NAMES
    }

    # Reject elements outside training vocabulary.
    supported = {
        name.replace("element_", "")
        for name in ELEMENT_FEATURES
    }

    unsupported = [
        element.symbol for element in elements
        if element.symbol not in supported
    ]

    if unsupported:
        raise ValueError(
            "Unsupported element(s) in training vocabulary: "
            + ", ".join(unsupported)
        )

    # Element fractions.
    for element, fraction in zip(elements, fractions):

        feature_values[
            f"element_{element.symbol}"
        ] = float(fraction)

    # Atomic properties.
    feature_values["number_of_elements"] = len(elements)

    feature_values["total_atoms"] = float(comp.num_atoms)

    feature_values["mean_atomic_number"] = float(
        np.average(
            atomic_numbers,
            weights=fractions
        )
    )

    feature_values["max_atomic_number"] = float(
        max(atomic_numbers)
    )

    feature_values["min_atomic_number"] = float(
        min(atomic_numbers)
    )

    feature_values["atomic_number_std"] = float(
        np.std(atomic_numbers)
    )

    feature_values["composition_entropy"] = float(
        -sum(
            fraction * np.log(fraction)
            for fraction in fractions
            if fraction > 0
        )
    )

    return pd.DataFrame(
        [[feature_values[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES
    )


# ==========================================
# OXIDATION STATE FEATURES
# ONLY ELEMENT FRACTIONS
# ==========================================

def build_oxidation_features(comp):

    fractional = comp.fractional_composition

    feature_values = {
        name: 0.0 for name in ELEMENT_FEATURES
    }

    supported = {
        name.replace("element_", "")
        for name in ELEMENT_FEATURES
    }

    unsupported = [
        element.symbol
        for element in fractional.elements
        if element.symbol not in supported
    ]

    if unsupported:
        raise ValueError(
            "Unsupported element(s) in training vocabulary: "
            + ", ".join(unsupported)
        )

    for element, fraction in zip(
        fractional.elements,
        fractional.values()
    ):

        feature_values[
            f"element_{element.symbol}"
        ] = float(fraction)

    return pd.DataFrame(
        [[feature_values[name] for name in ELEMENT_FEATURES]],
        columns=ELEMENT_FEATURES
    )


# ==========================================
# TOTAL ENERGY FEATURES
# SEPARATE TRAINING LOGIC
# ==========================================

def build_total_energy_features(comp):

    feature_values = {
        name: 0.0 for name in FEATURE_NAMES
    }

    amounts = comp.get_el_amt_dict()
    total_atoms = float(comp.num_atoms)

    supported = {
        name.replace("element_", "")
        for name in ELEMENT_FEATURES
    }

    unsupported = [
        element for element in amounts
        if element not in supported
    ]

    if unsupported:
        raise ValueError(
            "Unsupported element(s) in training vocabulary: "
            + ", ".join(unsupported)
        )

    for element, amount in amounts.items():

        feature_values[
            f"element_{element}"
        ] = float(amount) / total_atoms

    feature_values["number_of_elements"] = len(amounts)
    feature_values["total_atoms"] = total_atoms

    # The Total Energy training script sets all
    # other feature columns to zero.

    return pd.DataFrame(
        [[feature_values[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES
    )


# ==========================================
# GENERATE PROPERTY-SPECIFIC LLM INPUT
# ==========================================

def generate_llm_prediction(comp, formula, property_name):

    if property_name == "total_energy":

        amounts = comp.get_el_amt_dict()

        text = " ".join(
            f"{element} {format_amount(amount)}"
            for element, amount in sorted(amounts.items())
        )

        embedding = generate_embedding(
            text,
            max_length=128
        )

        bundle = load_model(
            "total_energy",
            "llm"
        )

        model = bundle["model"]

    else:

        text = (
            "Scientific material composition: " + formula
        )

        embedding = generate_embedding(
            text,
            max_length=64
        )

        model = load_model(
            property_name,
            "llm"
        )

    return float(model.predict(embedding)[0])


def format_amount(value):

    value = float(value)

    if value.is_integer():
        return str(int(value))

    return str(value)


# ==========================================
# MAIN PREDICTION API
# ==========================================

@router.post("/predict")
def predict(request: PredictionRequest):

    try:

        formula = request.composition.strip()

        if not formula:
            raise HTTPException(
                status_code=400,
                detail="Please enter a chemical formula."
            )

        property_key = request.property.strip().lower()

        property_name = SUPPORTED_PROPERTIES.get(property_key)

        if property_name is None:
            raise HTTPException(
                status_code=400,
                detail="Unsupported property. Choose one of the five available properties."
            )

        # Parse chemical formula.
        try:
            comp = Composition(formula)

            if comp.num_atoms <= 0:
                raise ValueError("Invalid composition.")

        except Exception:
            raise HTTPException(
                status_code=422,
                detail="Invalid chemical formula. Please enter a valid formula such as Al2O3."
            )

        # Build correct input features.
        if property_name in [
            "band_gap",
            "formation_energy",
            "density"
        ]:

            features = build_mp20_features(comp)

        elif property_name == "oxidation_state":

            features = build_oxidation_features(comp)

        else:

            features = build_total_energy_features(comp)

        # Generate predictions from all four models.
        predictions = {}

        model_names = [
            "random_forest",
            "xgboost",
            "neural_network"
        ]

        for model_name in model_names:

            model = load_model(
                property_name,
                model_name
            )

            if property_name == "oxidation_state":
                model_input = features
            else:
                model_input = features

            prediction = model.predict(model_input)[0]

            predictions[model_name] = float(prediction)

        # SciBERT LLM prediction.
        predictions["llm"] = generate_llm_prediction(
            comp,
            formula,
            property_name
        )

        note = None

        if property_name == "total_energy":

            note = (
                "Total Energy depends on the number of atoms "
                "in the crystal unit cell. A formula alone may "
                "not specify the actual crystal cell size."
            )

        elif property_name == "density":

            note = (
                "This is a composition-based model estimate; "
                "actual density also depends on crystal structure."
            )

        elif property_name == "oxidation_state":

            note = (
                "This is a regression estimate of the trained "
                "oxidation-state target, not an element-by-element "
                "oxidation-state assignment."
            )

        return {
            "property": PROPERTY_LABELS[property_name],
            "predictions": predictions,
            "unit": UNITS[property_name],
            "dataset": (
                "Total Energy Dataset"
                if property_name == "total_energy"
                else "MP20 Dataset"
            ),
            "note": note
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(error)}"
        )
