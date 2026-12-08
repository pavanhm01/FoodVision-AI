import os
import uuid
import logging

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from src.predict import predict_food


# ==========================================
# 1. FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# ==========================================
# 2. CORS CONFIGURATION
# ==========================================

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": "*"
        }
    }
)


# ==========================================
# 3. IMAGE VALIDATION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ==========================================
# 4. FILE SIZE ERROR HANDLING
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "File is too large. Maximum allowed size is 10 MB."
    }), 413


# ==========================================
# 5. ROOT ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "FoodVision AI Backend is running!"
    }), 200


# ==========================================
# 6. FOOD PREDICTION API
# ==========================================

@app.route("/api/predict", methods=["POST"])
def api_predict():

    if "food_image" not in request.files:

        return jsonify({
            "success": False,
            "error": "Please select a food image."
        }), 400

    file = request.files["food_image"]

    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error": "Only JPG, JPEG, PNG and WEBP images are supported."
        }), 400

    unique_filename = (
        f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    )

    save_path = os.path.join(
        UPLOAD_FOLDER,
        unique_filename
    )

    try:

        # Save uploaded image temporarily
        file.save(save_path)

        logger.info("Starting food image prediction")

        # Run CLIP model
        predictions = predict_food(
            image=save_path,
            top_k=5
        )

        logger.info("Food prediction completed successfully")

        return jsonify({
            "success": True,
            "predictions": predictions
        }), 200

    except Exception:

        logger.exception("Food prediction failed")

        return jsonify({
            "success": False,
            "error": "Food recognition failed. Please try another image."
        }), 500

    finally:

        # Delete temporary uploaded image
        if os.path.exists(save_path):
            os.remove(save_path)


# ==========================================
# 7. HEALTH CHECK API
# ==========================================

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "success": True,
        "message": "FoodVision AI backend is running.",
        "model": "openai/clip-vit-base-patch32"
    }), 200


# ==========================================
# 8. LOCAL EXECUTION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )