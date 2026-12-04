// ============================================
// CRYSTAL AI - FRONTEND JAVASCRIPT
// ============================================

const API_URL = "http://127.0.0.1:8000/predict";

let selectedProperty = "";

const formulaInput = document.getElementById("formula");
const predictButton = document.getElementById("predictBtn");
const resultBox = document.getElementById("result");

const propertyButtons = document.querySelectorAll(
    ".property-buttons button"
);


// ============================================
// PROPERTY SELECTION
// ============================================

propertyButtons.forEach(button => {

    button.onclick = function () {

        propertyButtons.forEach(btn => {
            btn.classList.remove("active");
        });

        this.classList.add("active");

        const propertyMap = {
    "band_gap": "band gap",
    "formation_energy": "formation energy",
    "density": "density",
    "total_energy": "total energy",
    "oxidation_state": "oxidation state"
};

const buttonValue = this.getAttribute("data-property").toLowerCase();

selectedProperty = propertyMap[buttonValue] || buttonValue;

        console.log("Selected:", selectedProperty);

    };

});


// ============================================
// PREDICTION FUNCTION
// ============================================

async function predictProperty() {

    const formula = formulaInput.value.trim();

    if (formula === "") {
        resultBox.innerHTML = "<h3>Please enter a chemical formula.</h3>";
        return;
    }

    if (selectedProperty === "") {
        resultBox.innerHTML = "<h3>Please select a material property.</h3>";
        return;
    }

    resultBox.innerHTML = `
        <h3>Prediction in Progress</h3>
        <p>Please wait while the AI models calculate...</p>
    `;

    predictButton.disabled = true;
    predictButton.textContent = "Predicting...";

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                composition: formula,
                property: selectedProperty
            })

        });

        const data = await response.json();
        console.log("API RESPONSE:", data);
        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed.");
        }

        displayResults(data, formula);

    } catch (error) {

        console.error(error);

        resultBox.innerHTML = `
            <h3>Prediction Failed</h3>
            <p>${error.message}</p>
            <p>Check whether the backend is running.</p>
        `;

    } finally {

        predictButton.disabled = false;
        predictButton.textContent = "Predict Property";

    }

}


// ============================================
// DISPLAY RESULTS
// ============================================

function displayResults(data, formula) {

    const predictions = data.predictions;
    // Save prediction results for comparison page
localStorage.setItem("crystalPrediction", JSON.stringify({
    formula: formula,
    property: data.property,
    unit: data.unit,
    dataset: data.dataset,
    predictions: data.predictions,
    note: data.note
}));

    if (!predictions) {
        resultBox.innerHTML = "<h3>No predictions received.</h3>";
        return;
    }

    const models = [
        { name: "Random Forest", value: predictions.random_forest },
        { name: "XGBoost", value: predictions.xgboost },
        { name: "Neural Network", value: predictions.neural_network },
        { name: "LLM", value: predictions.llm }
    ];

    let cardsHTML = "";

    models.forEach(model => {

        let value = "Unavailable";

        if (model.value !== null && model.value !== undefined) {
            value = Number(model.value).toFixed(4);
        }

        cardsHTML += `
            <div class="prediction-card">
                <h4>${model.name}</h4>
                <div class="value">${value}</div>
                <span class="prediction-unit">${data.unit || ""}</span>
            </div>
        `;

    });

    resultBox.innerHTML = `
        <h3>Prediction Results</h3>

        <p><strong>Chemical Formula:</strong> ${formula}</p>

        <p><strong>Property:</strong> ${data.property}</p>

        <div class="prediction-grid">
            ${cardsHTML}
        </div>

        <p><strong>Dataset:</strong> ${data.dataset || "N/A"}</p>

        ${data.note ? `<p><strong>Note:</strong> ${data.note}</p>` : ""}
    `;

}


// ============================================
// PREDICT BUTTON
// ============================================

predictButton.onclick = predictProperty;


// ============================================
// ENTER KEY
// ============================================

formulaInput.onkeydown = function(event) {

    if (event.key === "Enter") {
        predictProperty();
    }

};

console.log("Crystal AI JavaScript loaded successfully!");