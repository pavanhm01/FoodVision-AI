
import os
import uuid
import logging

from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

from PIL import Image, UnidentifiedImageError

from src.predict import predict_food


# =====================================================
# 1. FLASK CONFIGURATION
# =====================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}

MAX_FILE_SIZE = 10 * 1024 * 1024

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# =====================================================
# 2. CORS CONFIGURATION
# =====================================================

# Allow frontend requests during development.
# Restrict this to your Vercel domain before production.

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": "*"
        }
    }
)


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

    logger.exception("Internal server error")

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

        "device": str(
            "cuda" if __import__("torch").cuda.is_available() else "cpu"
        )

    }), 200


# =====================================================
# 7. FOOD IMAGE PREDICTION API
# =====================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():

    # Check uploaded file
    if "food_image" not in request.files:

        return jsonify({

            "success": False,

            "error": "Please select a food image."

        }), 400

    file = request.files["food_image"]

    # Check filename
    if not file.filename:

        return jsonify({

            "success": False,

            "error": "No image selected."

        }), 400

    # Check extension
    if not allowed_file(file.filename):

        return jsonify({

            "success": False,

            "error": "Only JPG, JPEG, PNG and WEBP images are supported."

        }), 400

    # Generate unique filename
    safe_filename = secure_filename(file.filename)

    unique_filename = (
        f"{uuid.uuid4().hex}_{safe_filename}"
    )

    save_path = UPLOAD_FOLDER / unique_filename

    try:

        # Save uploaded image
        file.save(save_path)

        logger.info(
            "Image uploaded: %s",
            unique_filename
        )

        # Validate actual image content
        if not validate_image(save_path):

            return jsonify({

                "success": False,

                "error": "Invalid or corrupted image file."

            }), 400

        logger.info("Starting food image prediction")

        # Run CLIP prediction
        predictions = predict_food(

            image=str(save_path),

            top_k=5

        )

        logger.info(
            "Food prediction completed successfully"
        )

        # Return prediction results
        return jsonify({

            "success": True,

            "predictions": predictions

        }), 200

    except Exception:

        logger.exception(
            "Food prediction failed"
        )

        return jsonify({

            "success": False,

            "error": "Food recognition failed. Please try another image."

        }), 500

    finally:

        # Remove temporary uploaded image
        try:

            if save_path.exists():

                save_path.unlink()

                logger.info(
                    "Temporary image deleted: %s",
                    unique_filename
                )

        except OSError:

            logger.exception(
                "Failed to delete temporary image"
            )


# =====================================================
# 8. LOCAL EXECUTION
# =====================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(os.environ.get("PORT", 5000)),

        debug=False

    )
