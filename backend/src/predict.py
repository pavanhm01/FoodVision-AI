import torch

from PIL import Image
from transformers import CLIPProcessor, CLIPModel


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading Food Recognition Model...")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model = CLIPModel.from_pretrained(MODEL_NAME)

model = model.to(DEVICE)

model.eval()

print("Model loaded successfully!")
print(f"Running device: {DEVICE}")


# ==========================================
# 2. FOOD CATEGORY DATABASE
# ==========================================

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


# ==========================================
# 3. FOOD IMAGE PREDICTION
# ==========================================

def predict_food(image, top_k=5):

    if isinstance(image, str):
        image = Image.open(image)

    image = image.convert("RGB")

    descriptions = [
        f"a photograph of {food}"
        for food in FOOD_CATEGORIES
    ]

    inputs = processor(
        text=descriptions,
        images=image,
        return_tensors="pt",
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = outputs.logits_per_image.softmax(dim=1)[0]

        scores, indices = torch.topk(
            probabilities,
            k=min(top_k, len(FOOD_CATEGORIES))
        )

    results = []

    for score, index in zip(scores, indices):

        results.append({
            "food": FOOD_CATEGORIES[index.item()],
            "similarity": round(score.item() * 100, 2)
        })

    return results


# ==========================================
# 4. TEST MODEL
# ==========================================

if __name__ == "__main__":

    print("\nFood Recognition Engine Ready!")

    print(
        "Total food categories:",
        len(FOOD_CATEGORIES)
    )