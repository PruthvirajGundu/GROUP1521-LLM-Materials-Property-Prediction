from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes.predict import router as predict_router
from routes.experiments import router as experiments_router

app = FastAPI(
    title="Crystal Project API",
    description="Materials Property Prediction using ML and LLM",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Prediction API
app.include_router(predict_router)

# Experiment APIs
app.include_router(experiments_router)


@app.get("/")
def home():

    return {
        "message": "Crystal Project Backend is running!",
        "properties": [
            "Band Gap",
            "Formation Energy",
            "Density",
            "Total Energy",
            "Oxidation State"
        ],
        "models": [
            "Random Forest",
            "XGBoost",
            "Neural Network",
            "LLM Regression"
        ]
    }
