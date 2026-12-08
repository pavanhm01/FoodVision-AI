import os
import uuid
import logging

from pathlib import Path

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

from PIL import Image, UnidentifiedImageError

from src.predict import predict_food


# =====================================================
# 1. FLASK CONFIGURATION
# =====================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

MAX_FILE_SIZE = 10 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# =====================================================
# 2. CORS CONFIGURATION
# =====================================================

ALLOWED_ORIGINS = {
    "https://foodvision-ai-frontend.vercel.app",
    "http://127.0.0.1:5500",
    "http://localhost:5500"
}


@app.after_request
def add_cors_headers(response):

    origin = request.headers.get("Origin")

    if origin in ALLOWED_ORIGINS:

        response.headers["Access-Control-Allow-Origin"] = origin

        response.headers["Access-Control-Allow-Methods"] = (
            "GET, POST, OPTIONS"
        )

        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, Authorization"
        )

        response.headers["Access-Control-Max-Age"] = "86400"

        response.headers["Vary"] = "Origin"

    return response


@app.before_request
def handle_preflight():

    if request.method == "OPTIONS" and request.path.startswith("/api/"):

        return "", 204


# =====================================================
# 3. FILE VALIDATION
# =====================================================

def allowed_file(filename):

    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_image(image_path):

    try:

        with Image.open(image_path) as image:
            image.verify()

        return True

    except (UnidentifiedImageError, OSError, ValueError):

        return False


# =====================================================
# 4. ERROR HANDLING
# =====================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "File is too large. Maximum allowed size is 10 MB."
    }), 413


@app.errorhandler(404)
def page_not_found(error):

    return jsonify({
        "success": False,
        "error": "Requested API endpoint was not found."
    }), 404


@app.errorhandler(500)
def internal_server_error(error):

    logger.error("Internal server error: %s", error)

    return jsonify({
        "success": False,
        "error": "Internal server error. Please try again."
    }), 500


# =====================================================
# 5. ROOT ROUTE
# =====================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "FoodVision AI Backend is running!"
    }), 200


# =====================================================
# 6. HEALTH CHECK API
# =====================================================

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "success": True,
        "message": "FoodVision AI backend is running.",
        "model": "openai/clip-vit-base-patch32",
        "device": "cuda" if __import__("torch").cuda.is_available() else "cpu"
    }), 200


# =====================================================
# 7. FOOD IMAGE PREDICTION API
# =====================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():

    if "food_image" not in request.files:

        return jsonify({
            "success": False,
            "error": "Please select a food image."
        }), 400

    file = request.files["food_image"]

    if not file.filename:

        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error": "Only JPG, JPEG, PNG and WEBP images are supported."
        }), 400

    safe_filename = secure_filename(file.filename)

    unique_filename = f"{uuid.uuid4().hex}_{safe_filename}"

    save_path = UPLOAD_FOLDER / unique_filename

    try:

        file.save(save_path)

        logger.info("Image uploaded: %s", unique_filename)

        if not validate_image(save_path):

            return jsonify({
                "success": False,
                "error": "Invalid or corrupted image file."
            }), 400

        logger.info("Starting CLIP food prediction")

        predictions = predict_food(
            image=str(save_path),
            top_k=5
        )

        logger.info("Food prediction completed successfully")

        return jsonify({
            "success": True,
            "predictions": predictions
        }), 200

    except Exception as error:

        logger.exception("Food prediction failed: %s", error)

        return jsonify({
            "success": False,
            "error": "Food recognition failed. Please try another image."
        }), 500

    finally:

        try:

            if save_path.exists():
                save_path.unlink()

                logger.info("Temporary image deleted")

        except OSError:

            logger.exception("Failed to delete temporary image")


# =====================================================
# 8. LOCAL EXECUTION
# =====================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
