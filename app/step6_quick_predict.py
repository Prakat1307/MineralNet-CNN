

import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# ─────────────────────────────────────────────────────────────
PROJECT_ROOT    = Path("E:/Mineral Prediction Project")
EXPORTED_DIR    = PROJECT_ROOT / "exported"
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"
DROPOUT_RATE    = 0.4
TOP_K           = 5
CONFIDENCE_THRESHOLD = 0.40

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_model_and_meta():
    meta_path = EXPORTED_DIR / "model_metadata.json"
    if not meta_path.exists():
        print("ERROR: Run model/step4_export_tflite.py first.")
        sys.exit(1)

    with open(meta_path) as f:
        metadata = json.load(f)

    class_names = metadata["class_names"]
    mineral_info = metadata.get("minerals", {})
    num_classes = len(class_names)

    ts_path = EXPORTED_DIR / "mineral_model_scripted.pt"
    cp_path = SAVED_MODEL_DIR / "best_model.pth"

    device = torch.device("cpu")
    if ts_path.exists():
        model = torch.jit.load(str(ts_path), map_location=device)
    elif cp_path.exists():
        checkpoint = torch.load(cp_path, map_location=device)
        base = models.efficientnet_b4(weights=None)
        in_features = base.classifier[1].in_features
        base.classifier = nn.Sequential(
            nn.Dropout(p=0.4), nn.Linear(in_features, 512), nn.ReLU(inplace=True),
            nn.Dropout(p=0.2), nn.Linear(512, num_classes),
        )
        base.load_state_dict(checkpoint["model_state"])
        model = base
    else:
        print("ERROR: No model found. Train the model first.")
        sys.exit(1)

    model.eval()
    return model, class_names, mineral_info, device


def bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)


def predict(image_path: str):
    print("\n" + "=" * 55)
    print("  MINERAL PREDICTION — Quick Predict")
    print("=" * 55)

    path = Path(image_path)
    if not path.exists():
        print(f"ERROR: File not found: {image_path}")
        sys.exit(1)

    print(f"\nImage : {path.name}")
    print("Loading model...")

    model, class_names, mineral_info, device = load_model_and_meta()

    img = Image.open(path).convert("RGB")
    tensor = TRANSFORM(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, min(TOP_K, len(class_names)))

    print(f"\nTOP {TOP_K} PREDICTIONS")
    print("-" * 55)
    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), 1):
        name = class_names[idx]
        pct = prob * 100
        print(f"  {rank}. {name:<20} {bar(prob)}  {pct:5.1f}%")

    best_class = class_names[top_indices[0]]
    best_conf = top_probs[0].item() * 100
    uncertain = best_conf < (CONFIDENCE_THRESHOLD * 100)

    print("\n" + "=" * 55)
    if uncertain:
        print(f"  PREDICTED MINERAL: Uncertain (low confidence)")
    else:
        print(f"  PREDICTED MINERAL: {best_class}")
    print(f"  Confidence       : {best_conf:.1f}%")

    info = mineral_info.get(best_class, {})
    if info and not uncertain:
        print(f"\n  Hardness : {info.get('hardness', 'N/A')}")
        print(f"  Luster   : {info.get('luster', 'N/A')}")
        print(f"  Uses     : {info.get('uses', 'N/A')}")
        print(f"  Found in : {info.get('found_in', 'N/A')}")
        print(f"  Economics: {info.get('economic_value', 'N/A')}")
        print(f"\n  {info.get('description', '')}")

    print("=" * 55)

    if uncertain:
        print("\n⚠  Confidence is below 40%. Submit for manual lab verification.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app/step6_quick_predict.py <image_path>")
        print("Example: python app/step6_quick_predict.py soil_photo.jpg")
        sys.exit(1)

    predict(sys.argv[1])
