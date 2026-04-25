"""
step5_flask_api.py
====================
REST API for mineral prediction. Accepts an uploaded image and returns the
predicted mineral class, confidence %, top-K predictions, and mineral info.

Run:
    python app/step5_flask_api.py

Endpoints:
    GET  /health           -> status check
    POST /predict          -> upload image, get prediction JSON
    GET  /classes          -> list all supported mineral classes
    GET  /mineral/<name>   -> get info about a specific mineral

Requirements: pip install flask flask-cors torch torchvision Pillow
"""

import io
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT    = Path("E:/Mineral Prediction Project")
EXPORTED_DIR    = PROJECT_ROOT / "exported"
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"

TOP_K                = 3
CONFIDENCE_THRESHOLD = 0.40
DROPOUT_RATE         = 0.4
PORT                 = 5000

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────
# GLOBAL MODEL (loaded once at startup)
# ─────────────────────────────────────────────────────────────
model = None
class_names = []
mineral_info = {}
device = torch.device("cpu")  # CPU for serving

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model():
    global model, class_names, mineral_info

    # Load metadata
    meta_path = EXPORTED_DIR / "model_metadata.json"
    if not meta_path.exists():
        print("ERROR: model_metadata.json not found.")
        print("Run model/step4_export_tflite.py first.")
        sys.exit(1)

    with open(meta_path) as f:
        metadata = json.load(f)

    class_names = metadata["class_names"]
    mineral_info = metadata.get("minerals", {})

    # Load TorchScript model
    ts_path = EXPORTED_DIR / "mineral_model_scripted.pt"
    if not ts_path.exists():
        print(f"ERROR: {ts_path} not found. Please export the model first.")
        sys.exit(1)

    print(f"Loading TorchScript model from {ts_path}...")
    model = torch.jit.load(str(ts_path), map_location=device)
    model.eval()
    print(f"✅ Model loaded. Classes: {class_names}")


def predict_image(pil_image: Image.Image) -> dict:
    """Run inference on a PIL image and return structured prediction."""
    tensor = TRANSFORM(pil_image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, min(TOP_K, len(class_names)))

    top_predictions = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        top_predictions.append({
            "class": class_names[idx],
            "confidence": round(prob * 100, 2),
        })

    best_class = top_predictions[0]["class"]
    best_conf = top_predictions[0]["confidence"]
    uncertain = best_conf < (CONFIDENCE_THRESHOLD * 100)

    result = {
        "predicted_mineral": best_class if not uncertain else "Uncertain",
        "confidence_percent": best_conf,
        "is_uncertain": uncertain,
        "top_predictions": top_predictions,
        "mineral_info": mineral_info.get(best_class, {}),
    }
    return result


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "num_classes": len(class_names),
        "classes": class_names,
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use key 'image' in form-data."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        return jsonify({"error": f"Could not read image: {str(e)}"}), 400

    try:
        result = predict_image(pil_image)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    return jsonify(result)


@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify({"classes": class_names, "count": len(class_names)})


@app.route("/mineral/<name>", methods=["GET"])
def get_mineral(name):
    info = mineral_info.get(name)
    if info is None:
        return jsonify({"error": f"Mineral '{name}' not found"}), 404
    return jsonify({"mineral": name, "info": info})


# ─────────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("Mineral Prediction Flask API")
    print("=" * 50)
    load_model()
    print(f"\nStarting server on http://localhost:{PORT}")
    print("Press Ctrl+C to stop\n")
    app.run(host="0.0.0.0", port=PORT, debug=False)
