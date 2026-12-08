from src.predict import predict_food


# =====================================
# FOOD IMAGE TESTING
# =====================================

IMAGE_PATH = "test_images/dosa.jpg"

print("\nTesting Food Recognition AI...")

predictions = predict_food(
    image=IMAGE_PATH,
    top_k=5
)

print("\n========== PREDICTION RESULTS ==========")

for index, result in enumerate(predictions, start=1):

    print(
        f"{index}. {result['food']} "
        f"- Similarity: {result['similarity']}%"
    )

print("\n========================================")