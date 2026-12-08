// ==========================================
// FOODVISION AI - FRONTEND JAVASCRIPT
// ==========================================

const API_URL = "https://foodvision-ai-project-2.onrender.com";

const input = document.getElementById("food_image");
const preview = document.getElementById("preview");
const previewBox = document.getElementById("previewBox");
const recognizeBtn = document.getElementById("recognizeBtn");
const uploadForm = document.getElementById("uploadForm");
const resetBtn = document.getElementById("resetBtn");
const clientError = document.getElementById("clientError");

const resultsCard = document.getElementById("resultsCard");
const foodDetails = document.getElementById("foodDetails");

const historyList = document.getElementById("historyList");
const historyCount = document.getElementById("historyCount");
const clearHistory = document.getElementById("clearHistory");

const MAX_SIZE = 10 * 1024 * 1024;

let selectedFile = null;


// ==========================================
// 1. IMAGE SELECTION
// ==========================================

input.addEventListener("change", function () {

    const file = input.files[0];

    if (!file) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
        showError("Please select JPG, PNG or WEBP image.");
        input.value = "";
        return;
    }

    if (file.size > MAX_SIZE) {
        showError("Image must be smaller than 10 MB.");
        input.value = "";
        return;
    }

    selectedFile = file;

    preview.src = URL.createObjectURL(file);

    previewBox.classList.add("has-image");

    recognizeBtn.disabled = false;

    clearError();
});


// ==========================================
// 2. RESET IMAGE
// ==========================================

resetBtn.addEventListener("click", function () {

    input.value = "";
    selectedFile = null;

    preview.src = "";

    previewBox.classList.remove("has-image");

    recognizeBtn.disabled = true;

    clearError();
});


// ==========================================
// 3. DRAG AND DROP
// ==========================================

const dropzone = document.getElementById("dropzone");

dropzone.addEventListener("dragover", function (event) {
    event.preventDefault();
    dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", function () {
    dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", function (event) {

    event.preventDefault();

    dropzone.classList.remove("dragover");

    const file = event.dataTransfer.files[0];

    if (!file) return;

    const transfer = new DataTransfer();
    transfer.items.add(file);

    input.files = transfer.files;

    input.dispatchEvent(new Event("change"));
});


// ==========================================
// 4. FOOD IMAGE PREDICTION
// ==========================================

uploadForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    if (!selectedFile) {
        showError("Please select a food image first.");
        return;
    }

    recognizeBtn.disabled = true;
    recognizeBtn.textContent = "Analyzing Food...";

    clearError();

    const formData = new FormData();

    formData.append("food_image", selectedFile);

    try {

        const response = await fetch(
            `${API_URL}/api/predict`,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        displayPredictions(data.predictions);

        saveHistory(data.predictions[0]);

        renderHistory();

        resultsCard.scrollIntoView({
            behavior: "smooth",
            block: "center"
        });

    }

    catch (error) {

        console.error(error);

        showError(error.message || "Unable to connect to AI backend.");

    }

    finally {

        recognizeBtn.disabled = false;
        recognizeBtn.textContent = "✨ Recognize Food";

    }

});


// ==========================================
// 5. DISPLAY PREDICTIONS
// ==========================================

function displayPredictions(predictions) {

    if (!Array.isArray(predictions) || predictions.length === 0) {
        showError("No predictions were returned.");
        return;
    }

    const main = predictions[0];

    let html = `
        <div class="card-title">
            <div class="left">
                <span class="ico">🎯</span>
                Prediction Result
            </div>
        </div>

        <div class="main-prediction">
            <div class="crown">👑</div>

            <div class="info">
                <h3>${escapeHTML(main.food)}</h3>
                <span class="badge">Main Prediction</span>
            </div>

            <div class="main-score">
                ${Number(main.similarity).toFixed(2)}%
            </div>
        </div>

        <div class="sub-title">Top 5 Matches</div>
    `;

    predictions.forEach((item, index) => {

        const score = Number(item.similarity);

        html += `
            <div class="match-item">

                <div class="rank">${index + 1}</div>

                <div class="match-name">
                    ${escapeHTML(item.food)}
                </div>

                <div class="bar-bg">
                    <div class="bar-fill"
                         data-width="${score}"
                         style="width:${Math.min(score, 100)}%">
                    </div>
                </div>

                <div class="match-score">
                    ${score.toFixed(2)}%
                </div>

            </div>
        `;

    });

    html += `
        <p class="score-note">
            Scores are relative similarity values among candidate
            food categories. They are not calibrated confidence
            or verified accuracy.
        </p>
    `;

    resultsCard.innerHTML = html;

    displayFoodDetails(main.food);
}


// ==========================================
// 6. FOOD DETAILS
// ==========================================

function displayFoodDetails(food) {

    const descriptions = {

        "Masala Dosa": "A South Indian crispy dosa filled with spiced potato masala.",

        "Idli": "A soft and fluffy steamed South Indian rice cake.",

        "Biryani": "A flavorful rice dish prepared with spices and vegetables or meat.",

        "Chicken Biryani": "A spiced rice dish prepared with chicken and aromatic ingredients.",

        "Butter Chicken": "A popular Indian curry made with chicken in a creamy tomato gravy.",

        "Pizza": "An Italian dish made with a baked crust, sauce and toppings.",

        "Burger": "A sandwich consisting of a patty served inside a bun.",

        "Samosa": "A crispy pastry usually filled with spiced potatoes or vegetables.",

        "Chole Bhature": "A North Indian dish combining spicy chickpea curry and fried bread.",

        "Idli": "A traditional steamed South Indian breakfast dish."

    };

    foodDetails.innerHTML = `
        <div class="history-empty">
            <h3>${escapeHTML(food)}</h3>
            <p>
                ${escapeHTML(
                    descriptions[food] ||
                    "Food information for this category is not currently available."
                )}
            </p>
        </div>
    `;
}


// ==========================================
// 7. RECOGNITION HISTORY
// ==========================================

const HISTORY_KEY = "foodvision-history";

function saveHistory(prediction) {

    let history = JSON.parse(
        localStorage.getItem(HISTORY_KEY) || "[]"
    );

    history.unshift({

        food: prediction.food,

        similarity: prediction.similarity,

        date: new Date().toLocaleString()

    });

    history = history.slice(0, 12);

    localStorage.setItem(
        HISTORY_KEY,
        JSON.stringify(history)
    );
}


function renderHistory() {

    const history = JSON.parse(
        localStorage.getItem(HISTORY_KEY) || "[]"
    );

    historyCount.textContent = history.length;

    if (history.length === 0) {

        historyList.innerHTML = `
            <div class="history-empty">
                No recognition history yet.
            </div>
        `;

        return;
    }

    historyList.innerHTML = history.map(item => `

        <div class="history-item">

            <div>
                <strong>${escapeHTML(item.food)}</strong>
                <small>${escapeHTML(item.date)}</small>
            </div>

            <span>
                ${Number(item.similarity).toFixed(2)}%
            </span>

        </div>

    `).join("");
}


// ==========================================
// 8. CLEAR HISTORY
// ==========================================

clearHistory.addEventListener("click", function () {

    localStorage.removeItem(HISTORY_KEY);

    renderHistory();

});


// ==========================================
// 9. DARK / LIGHT THEME
// ==========================================

const themeToggle = document.getElementById("themeToggle");

function applyTheme(theme) {

    document.documentElement.setAttribute("data-theme", theme);

    localStorage.setItem("fv-theme", theme);

    themeToggle.textContent =
        theme === "dark" ? "🌙" : "☀️";
}

applyTheme(
    localStorage.getItem("fv-theme") || "dark"
);

themeToggle.addEventListener("click", function () {

    const current =
        document.documentElement.getAttribute("data-theme");

    applyTheme(
        current === "dark" ? "light" : "dark"
    );

});


// ==========================================
// 10. ERROR HANDLING
// ==========================================

function showError(message) {

    clientError.style.display = "block";

    clientError.textContent = "⚠️ " + message;

}

function clearError() {

    clientError.style.display = "none";

    clientError.textContent = "";

}


// ==========================================
// 11. HTML SECURITY
// ==========================================

function escapeHTML(value) {

    const element = document.createElement("div");

    element.textContent = String(value);

    return element.innerHTML;

}


// ==========================================
// 12. INITIALIZE
// ==========================================

renderHistory();

console.log("FoodVision AI frontend initialized.");