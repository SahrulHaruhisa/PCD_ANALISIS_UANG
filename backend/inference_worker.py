import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model_v2.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
    class_names = json.load(file)

model = tf.keras.models.load_model(MODEL_PATH)

print(json.dumps({"status": "ready"}), flush=True)

for raw_line in sys.stdin:
    image_path = raw_line.strip()

    if not image_path:
        continue

    try:
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
            image_array = np.asarray(image, dtype=np.float32)

        probabilities = model.predict(image_array[None, ...], verbose=0)[0]
        index = int(np.argmax(probabilities))
        confidence = float(probabilities[index])

        result = {
            "status": "success",
            "nominal": class_names[index],
            "confidence": confidence,
            "confidencePercent": round(confidence * 100, 2),
            "probabilities": {
                class_names[i]: round(float(probabilities[i]) * 100, 2)
                for i in range(len(class_names))
            }
        }
    except Exception as error:
        result = {
            "status": "error",
            "message": str(error)
        }

    print(json.dumps(result, ensure_ascii=False), flush=True)
