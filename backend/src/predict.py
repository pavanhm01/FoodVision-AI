import torch

from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import CLIPProcessor, CLIPModel


# =====================================================
# 1. MODEL CONFIGURATION
# =====================================================

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading Food Recognition Model...")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model = CLIPModel.from_pretrained(MODEL_NAME)

model = model.to(DEVICE)

model.eval()

print("Model loaded successfully!")
print(f"Running device: {DEVICE}")


# =====================================================
# 2. FOOD CATEGORY DATABASE
# =====================================================

FOOD_CATEGORIES = [

    # Indian Food
    "Masala Dosa",
    "Plain Dosa",
    "Mysore Masala Dosa",
    "Rava Dosa",
    "Idli",
    "Medu Vada",
    "Uttapam",
    "Biryani",
    "Chicken Biryani",
    "Mutton Biryani",
    "Vegetable Biryani",
    "Fried Rice",
    "Pulao",
    "Butter Chicken",
    "Paneer Butter Masala",
    "Palak Paneer",
    "Dal Makhani",
    "Chole Bhature",
    "Pav Bhaji",
    "Poori",
    "Chapati",
    "Roti",
    "Naan",
    "Parotta",
    "Samosa",
    "Pani Puri",
    "Dhokla",
    "Vada Pav",
    "Rasgulla",
    "Gulab Jamun",
    "Jalebi",
    "Payasam",
    "Ragi Mudde",

    # International Food
    "Pizza",
    "Burger",
    "French Fries",
    "Sandwich",
    "Pasta",
    "Spaghetti",
    "Lasagna",
    "Sushi",
    "Ramen",
    "Tacos",
    "Burrito",
    "Hot Dog",
    "Steak",
    "Fried Chicken",
    "Grilled Chicken",
    "Pancakes",
    "Waffles",
    "Donuts",
    "Ice Cream",
    "Chocolate Cake",
    "Cheesecake",
    "Salad",
    "Dumplings",
    "Spring Rolls",
    "Fish and Chips",
    "Chicken Nuggets",
    "Omelette",
    "Soup"

]


# =====================================================
# 3. PRECOMPUTE FOOD TEXT EMBEDDINGS
# =====================================================

print("Preparing food category embeddings...")

descriptions = [
    f"a photograph of {food}"
    for food in FOOD_CATEGORIES
]

text_inputs = processor(
    text=descriptions,
    return_tensors="pt",
    padding=True
)

text_inputs = {
    key: value.to(DEVICE)
    for key, value in text_inputs.items()
    if key in ("input_ids", "attention_mask")
}

with torch.inference_mode():

    text_outputs = model.text_model(
        **text_inputs,
        return_dict=True
    )

    text_features = model.text_projection(
        text_outputs.pooler_output
    )

    text_features = torch.nn.functional.normalize(
        text_features,
        p=2,
        dim=-1
    )

print("Food category embeddings ready!")
print(f"Total categories: {len(FOOD_CATEGORIES)}")


# =====================================================
# 4. IMAGE LOADING AND VALIDATION
# =====================================================

def load_food_image(image):

    try:

        if isinstance(image, (str, Path)):

            image_path = Path(image)

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            if image_path.stat().st_size == 0:
                raise ValueError(
                    "Image file is empty."
                )

            with Image.open(image_path) as img:

                img.load()

                img = ImageOps.exif_transpose(img)

                return img.convert("RGB")

        elif isinstance(image, Image.Image):

            image.load()

            image = ImageOps.exif_transpose(image)

            return image.convert("RGB")

        else:

            raise TypeError(
                "Provide an image path or PIL Image."
            )

    except UnidentifiedImageError:

        raise ValueError(
            "Invalid image. Please upload a valid JPG, PNG or WEBP file."
        )

    except OSError as error:

        raise ValueError(
            f"Unable to read image: {error}"
        )


# =====================================================
# 5. FOOD IMAGE PREDICTION
# =====================================================

def predict_food(image, top_k=5):

    # Load image
    image = load_food_image(image)

    # Process image
    image_inputs = processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = image_inputs["pixel_values"].to(DEVICE)

    # Generate image embeddings
    with torch.inference_mode():

        image_outputs = model.vision_model(
            pixel_values=pixel_values,
            return_dict=True
        )

        image_features = model.visual_projection(
            image_outputs.pooler_output
        )

        image_features = torch.nn.functional.normalize(
            image_features,
            p=2,
            dim=-1
        )

        # Calculate image-text similarity
        logits = (
            model.logit_scale.exp()
            * image_features
            @ text_features.T
        )

        probabilities = torch.softmax(
            logits,
            dim=-1
        )[0]

        # Get top predictions
        top_k = max(
            1,
            min(int(top_k), len(FOOD_CATEGORIES))
        )

        scores, indices = torch.topk(
            probabilities,
            k=top_k
        )

    # Prepare results
    results = []

    for score, index in zip(scores, indices):

        results.append({

            "food": FOOD_CATEGORIES[index.item()],

            "similarity": round(
                score.item() * 100,
                2
            )

        })

    return results


# =====================================================
# 6. TEST MODEL
# =====================================================

if __name__ == "__main__":

    print("\nFoodVision AI Recognition Engine Ready!")

    print(
        "Total food categories:",
        len(FOOD_CATEGORIES)
    )

    print(
        "Execution device:",
        DEVICE
    )

    test_image = input(
        "\nEnter food image path (or press Enter to skip): "
    ).strip().strip('"')

    if test_image:

        try:

            predictions = predict_food(
                test_image,
                top_k=5
            )

            print("\nTop 5 Food Predictions:")

            for i, result in enumerate(predictions, start=1):

                print(
                    f"{i}. {result['food']} "
                    f"- {result['similarity']}%"
                )

        except Exception as error:

            print("\nPrediction failed:", error)
