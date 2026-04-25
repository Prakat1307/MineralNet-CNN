# app/step6_quick_predict_v2.py
"""
Prediction with Test-Time Augmentation for higher confidence
"""

import sys
import torch
import json
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn

MODEL_PATH = "trained_model_v2/mineral_model_v2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_TTA = 10  # number of augmented predictions to average

# Load model
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
class_names = checkpoint["class_names"]
num_classes = checkpoint.get("num_classes", len(class_names))

model = models.efficientnet_v2_s(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.4),
    nn.Linear(in_features, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.3),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.2),
    nn.Linear(256, num_classes)
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Transforms
base_transform = transforms.Compose([
    transforms.Resize(436),
    transforms.CenterCrop(380),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

tta_transform = transforms.Compose([
    transforms.RandomResizedCrop(380, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Load image
img_path = sys.argv[1]
img = Image.open(img_path).convert("RGB")

# TTA Inference
all_probs = []
with torch.no_grad():
    # Original
    tensor = base_transform(img).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(tensor), dim=1)
    all_probs.append(probs)

    # Augmented copies
    for _ in range(NUM_TTA - 1):
        tensor = tta_transform(img).unsqueeze(0).to(DEVICE)
        probs = torch.softmax(model(tensor), dim=1)
        all_probs.append(probs)

# Average probabilities
avg_probs = torch.stack(all_probs).mean(dim=0).squeeze()
top5_probs, top5_indices = avg_probs.topk(5)

print(f"""
{'=' * 60}
  MINERAL PREDICTION v2 (with TTA x{NUM_TTA})
{'=' * 60}
  Image: {img_path}

  TOP 5 PREDICTIONS
{'─' * 60}""")

for i in range(5):
    name = class_names[top5_indices[i].item()]
    prob = top5_probs[i].item()
    bar = "█" * int(prob * 30) + "░" * (30 - int(prob * 30))
    print(f"  {i+1}. {name:20s} [{bar}] {prob:.1%}")

winner = class_names[top5_indices[0].item()]
confidence = top5_probs[0].item()
print(f"""
{'=' * 60}
  PREDICTED: {winner}
  CONFIDENCE: {confidence:.1%}
  {'🎯 HIGH CONFIDENCE' if confidence > 0.85 else '⚠ MODERATE' if confidence > 0.7 else '❌ LOW'}
{'=' * 60}
""")
