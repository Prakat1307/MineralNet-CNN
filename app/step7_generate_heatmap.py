# app/step7_generate_heatmap.py
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def generate_heatmap(image_path, model_path="trained_model_v2/mineral_model_v2.pth"):
    # ── 1. SETUP MODEL ──
    print(f"Loading model from {model_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(model_path):
        print("ERROR: Model file not found!")
        sys.exit(1)
        
    checkpoint = torch.load(model_path, map_location=device)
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
    model.to(device)
    model.eval()

    # ── 2. ATTACH HOOKS FOR GRAD-CAM ──
    # We need to grab the math deep inside the network just before it flattens to make a decision
    activation = {}
    gradient = {}

    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook

    def get_gradient(name):
        def hook(model, grad_input, grad_output):
            gradient[name] = grad_output[0].detach()
        return hook

    # Hook into the very last convolutional block of EfficientNetV2-S
    target_layer = model.features[-1]
    target_layer.register_forward_hook(get_activation("features"))
    target_layer.register_full_backward_hook(get_gradient("features"))

    # ── 3. PREPARE IMAGE ──
    print(f"Processing image: {image_path}")
    base_img = Image.open(image_path).convert("RGB")
    
    # We must match the exact crop the model was trained on
    preprocess = transforms.Compose([
        transforms.Resize(436),
        transforms.CenterCrop(380),
    ])
    tensor_process = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    input_img = preprocess(base_img)
    tensor = tensor_process(input_img).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    # ── 4. RUN PREDICTION & BACKPROPAGATE ──
    print("Generating attention map...")
    model.zero_grad()
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]
    
    # Get the class the model is most confident in
    pred_idx = logits.argmax(dim=1).item()
    pred_class = class_names[pred_idx]
    pred_conf = probs[pred_idx].item() * 100
    print(f"Predicted Class: {pred_class} ({pred_conf:.1f}%)")

    # Ask PyTorch to calculate gradients backward from the winning class
    target_score = logits[0, pred_idx]
    target_score.backward()

    # ── 5. CALCULATE GRAD-CAM ──
    # Pull the saved features and gradients
    act = activation["features"][0]  # Shape: (Channels, Height, Width)
    grad = gradient["features"][0]   # Shape: (Channels, Height, Width)

    # Global Average Pool the gradients
    pooled_grads = torch.mean(grad, dim=[1, 2])
    
    # Multiply channels by the pooled gradients
    for i in range(act.shape[0]):
        act[i, :, :] *= pooled_grads[i]
        
    # Average the channels and apply ReLU (discard negative influence)
    heatmap = torch.mean(act, dim=0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    
    # Normalize between 0 and 1
    heatmap_max = np.max(heatmap)
    if heatmap_max > 0:
        heatmap /= heatmap_max

    # ── 6. OVERLAY ON ORIGINAL IMAGE ──
    # Resize the low-res heatmap back up to 380x380
    heatmap_img = Image.fromarray(heatmap * 255).convert("L")
    heatmap_img = heatmap_img.resize((380, 380), Image.Resampling.BILINEAR)
    heatmap_np = np.array(heatmap_img) / 255.0

    # Convert heatmap to a color overlay (JET colormap)
    cmap = cm.get_cmap("jet")
    overlay = cmap(heatmap_np)[:, :, :3] # Throw away alpha channel
    overlay = (overlay * 255).astype(np.uint8)

    # Blend original image with heatmap (60% image, 40% heatmap)
    original_np = np.array(input_img)
    blended = (0.6 * original_np + 0.4 * overlay).astype(np.uint8)

    # ── 7. SAVE THE PLOT ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(input_img)
    axes[0].set_title(f"Original Image\n(Center Cropped 380x380)")
    axes[0].axis("off")

    axes[1].imshow(blended)
    axes[1].set_title(f"Grad-CAM Heatmap\nPrediction: {pred_class} ({pred_conf:.1f}%)")
    axes[1].axis("off")

    out_file = "heatmap_output.jpg"
    plt.tight_layout()
    plt.savefig(out_file, dpi=150)
    print(f"Heatmap successfully saved to {out_file}!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python app/step7_generate_heatmap.py <image_path>")
        sys.exit(1)
        
    generate_heatmap(sys.argv[1])
