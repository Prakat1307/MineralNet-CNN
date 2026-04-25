# app/step3_train_v2.py


import os
import json
import time
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from collections import Counter

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DATA_DIR = "balanced_data"       # use balanced dataset
SAVE_DIR = "trained_model_v2"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4
PIN_MEMORY = True

# Progressive resizing stages
STAGES = [
    {"size": 224, "epochs": 15, "batch": 32, "lr": 1e-3, "freeze": True},
    {"size": 300, "epochs": 8,  "batch": 16, "lr": 3e-4, "freeze": False},  # reduced from 20
    {"size": 380, "epochs": 10, "batch": 8,  "lr": 1e-4, "freeze": False},  # reduced from 25
]

LABEL_SMOOTHING = 0.1
MIXUP_ALPHA = 0.2
GRAD_ACCUM_STEPS = 4


# ══════════════════════════════════════════════════════════
#  FOCAL LOSS (handles hard-to-classify minerals)
# ══════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss(
            reduction='none',
            label_smoothing=label_smoothing
        )

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


# ══════════════════════════════════════════════════════════
#  MIXUP AUGMENTATION
# ══════════════════════════════════════════════════════════

def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ══════════════════════════════════════════════════════════
#  DATA AUGMENTATION (AGGRESSIVE)
# ══════════════════════════════════════════════════════════

def get_transforms(img_size, is_train=True):
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(30),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.15
            ),
            transforms.RandomAffine(
                degrees=20,
                translate=(0.15, 0.15),
                scale=(0.8, 1.2),
                shear=10
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(int(img_size * 1.15)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])


# ══════════════════════════════════════════════════════════
#  BUILD MODEL — EfficientNetV2-S
# ══════════════════════════════════════════════════════════

def build_model(num_classes, freeze_backbone=True):
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
        # Unfreeze last 2 blocks always
        for param in model.features[-2:].parameters():
            param.requires_grad = True

    # Replace classifier with stronger head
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

    return model


# ══════════════════════════════════════════════════════════
#  WEIGHTED SAMPLER (for remaining class imbalance)
# ══════════════════════════════════════════════════════════

def get_weighted_sampler(dataset):
    targets = [s[1] for s in dataset.samples]
    class_counts = Counter(targets)
    weights = [1.0 / class_counts[t] for t in targets]
    return WeightedRandomSampler(weights, len(weights), replacement=True)


# ══════════════════════════════════════════════════════════
#  TEST-TIME AUGMENTATION
# ══════════════════════════════════════════════════════════

def predict_with_tta(model, image_tensor, num_augments=10):
    """Average predictions over multiple augmented versions"""
    model.eval()
    tta_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ])

    all_preds = []

    # Original prediction
    with torch.no_grad():
        pred = torch.softmax(model(image_tensor.unsqueeze(0).to(DEVICE)), dim=1)
        all_preds.append(pred)

    # Augmented predictions
    for _ in range(num_augments - 1):
        aug_tensor = tta_transforms(image_tensor)
        with torch.no_grad():
            pred = torch.softmax(model(aug_tensor.unsqueeze(0).to(DEVICE)), dim=1)
            all_preds.append(pred)

    # Average
    avg_pred = torch.stack(all_preds).mean(dim=0)
    return avg_pred


# ══════════════════════════════════════════════════════════
#  TRAINING LOOP
# ══════════════════════════════════════════════════════════

def train_one_stage(model, stage_config, class_names, stage_num, resume_epoch=0):
    img_size = stage_config["size"]
    epochs = stage_config["epochs"]
    batch_size = stage_config["batch"]
    lr = stage_config["lr"]
    freeze = stage_config["freeze"]

    print(f"\n{'═' * 60}")
    print(f"  STAGE {stage_num}: {img_size}px | {epochs} epochs | LR={lr}")
    print(f"  Backbone {'FROZEN' if freeze else 'UNFROZEN'}")
    if resume_epoch > 0:
        print(f"  ▶ Resuming from epoch {resume_epoch + 1}/{epochs}")
    print(f"{'═' * 60}")

    # Freeze/unfreeze
    if not freeze:
        for param in model.features.parameters():
            param.requires_grad = True

    # Data
    train_transform = get_transforms(img_size, is_train=True)
    val_transform = get_transforms(img_size, is_train=False)

    full_dataset = datasets.ImageFolder(DATA_DIR)
    total = len(full_dataset)
    train_size = int(0.8 * total)
    val_size = total - train_size

    train_set, val_set = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_set.dataset.transform = train_transform
    val_set_copy = copy.copy(val_set)
    val_set_copy.dataset = copy.copy(full_dataset)
    val_set_copy.dataset.transform = val_transform

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY, drop_last=True
    )
    val_loader = DataLoader(
        val_set_copy, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY
    )

    # Loss & Optimizer
    criterion = FocalLoss(alpha=1, gamma=2, label_smoothing=LABEL_SMOOTHING)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-7
    )

    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    patience = 8
    patience_counter = 0

    for epoch in range(resume_epoch, epochs):
        start = time.time()

        # ── TRAIN ──
        model.train()
        running_loss = 0.0
        correct = 0
        total_samples = 0
        optimizer.zero_grad()

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            # MixUp
            if random.random() < 0.5:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            loss = loss / GRAD_ACCUM_STEPS
            loss.backward()

            if (batch_idx + 1) % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * GRAD_ACCUM_STEPS * inputs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total_samples += labels.size(0)

        scheduler.step()

        train_loss = running_loss / total_samples
        train_acc = correct / total_samples

        # ── VALIDATE ──
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Progress bar
        bar_len = 30
        filled = int(bar_len * val_acc)
        bar = "█" * filled + "░" * (bar_len - filled)

        lr_current = scheduler.get_last_lr()[0]
        print(f"  Epoch {epoch+1:2d}/{epochs} │ "
              f"Train {train_acc:.1%} │ Val {val_acc:.1%} │ "
              f"[{bar}] │ LR={lr_current:.1e} │ {elapsed:.0f}s")

        # Best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"  ★ New best: {best_acc:.2%}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  ⚠ Early stopping at epoch {epoch+1}")
                break

        # Per-epoch checkpoint (Stage 3 only, so we can resume mid-stage)
        if stage_num == 3:
            epoch_ckpt_path = os.path.join(SAVE_DIR, f"stage3_epoch_{epoch+1}_ckpt.pth")
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_model_state_dict': best_model_wts,
                'class_names': class_names,
                'epoch': epoch + 1,
                'best_acc': best_acc,
                'architecture': 'efficientnet_v2_s',
            }, epoch_ckpt_path)
            print(f"  💾 Epoch checkpoint saved → {epoch_ckpt_path}")
            # Clean up previous epoch checkpoint to save disk space
            if epoch > 0:
                prev = os.path.join(SAVE_DIR, f"stage3_epoch_{epoch}_ckpt.pth")
                if os.path.exists(prev):
                    os.remove(prev)

    model.load_state_dict(best_model_wts)
    return model, best_acc, history


# ══════════════════════════════════════════════════════════
#  PER-CLASS ACCURACY ANALYSIS
# ══════════════════════════════════════════════════════════

def evaluate_per_class(model, data_dir, img_size, class_names):
    transform = get_transforms(img_size, is_train=False)
    dataset = datasets.ImageFolder(data_dir, transform=transform)

    _, val_set = torch.utils.data.random_split(
        dataset, [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))],
        generator=torch.Generator().manual_seed(SEED)
    )
    loader = DataLoader(val_set, batch_size=16, shuffle=False, num_workers=NUM_WORKERS)

    model.eval()
    class_correct = {c: 0 for c in class_names}
    class_total = {c: 0 for c in class_names}

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = outputs.max(1)
            for i in range(labels.size(0)):
                label = class_names[labels[i].item()]
                class_total[label] += 1
                if preds[i] == labels[i]:
                    class_correct[label] += 1

    print(f"\n{'═' * 60}")
    print(f"  PER-CLASS ACCURACY")
    print(f"{'═' * 60}")

    weak_classes = []
    for cls in class_names:
        if class_total[cls] > 0:
            acc = class_correct[cls] / class_total[cls]
            bar = "█" * int(acc * 30) + "░" * (30 - int(acc * 30))
            status = "✓" if acc >= 0.85 else "✗"
            print(f"  {status} {cls:20s} [{bar}] {acc:.1%}")
            if acc < 0.85:
                weak_classes.append((cls, acc))

    if weak_classes:
        print(f"\n  ⚠ WEAK CLASSES (need more/better data):")
        for cls, acc in weak_classes:
            print(f"    → {cls}: {acc:.1%}")

    return weak_classes


# ══════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("═" * 60)
    print("  HIGH ACCURACY MINERAL CLASSIFIER v2")
    print("  Target: 90%+ accuracy")
    print(f"  Device: {DEVICE}")
    print("═" * 60)

    # Get class names
    temp_dataset = datasets.ImageFolder(DATA_DIR)
    class_names = temp_dataset.classes
    num_classes = len(class_names)
    print(f"  Classes: {num_classes}")
    print(f"  Images : {len(temp_dataset)}")
    print(f"  Classes: {', '.join(class_names)}")

    # Build model
    model = build_model(num_classes, freeze_backbone=True).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params : {total_params:,} total, {train_params:,} trainable")

    # Progressive training through all stages
    # Auto-resume: detect the latest completed stage OR epoch checkpoint
    all_history = []
    start_stage = 1
    resume_epoch = 0  # used for Stage 3 mid-stage resume

    # First check for a Stage 3 epoch-level checkpoint
    stage3_epoch_ckpts = sorted([
        f for f in os.listdir(SAVE_DIR)
        if f.startswith("stage3_epoch_") and f.endswith("_ckpt.pth")
    ], key=lambda x: int(x.split("_")[2])) if os.path.isdir(SAVE_DIR) else []

    if stage3_epoch_ckpts:
        latest_epoch_ckpt = os.path.join(SAVE_DIR, stage3_epoch_ckpts[-1])
        epoch_num = int(stage3_epoch_ckpts[-1].split("_")[2])
        print(f"\n  ▶ Found Stage 3 epoch checkpoint: {latest_epoch_ckpt}")
        ckpt = torch.load(latest_epoch_ckpt, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        resume_epoch = epoch_num  # resume from next epoch
        start_stage = 3
        # Unfreeze backbone
        for param in model.features.parameters():
            param.requires_grad = True
        print(f"  ▶ Resuming Stage 3 from epoch {resume_epoch + 1}/{STAGES[2]['epochs']}")
        print(f"  ▶ Best accuracy so far: {ckpt.get('best_acc', 0.0):.2%}")
    else:
        # Fall back to per-stage checkpoint resume
        for i in range(len(STAGES), 0, -1):
            ckpt_path = os.path.join(SAVE_DIR, f"stage{i}_ckpt.pth")
            if os.path.exists(ckpt_path):
                print(f"\n  ▶ Resuming from Stage {i} checkpoint ({ckpt_path})")
                ckpt = torch.load(ckpt_path, map_location=DEVICE)
                model.load_state_dict(ckpt['model_state_dict'])
                start_stage = i + 1
                best_acc = ckpt.get('accuracy', 0.0)
                print(f"  ▶ Stage {i} best accuracy was: {best_acc:.2%}")
                # Ensure backbone is unfrozen if resuming past stage 1
                if i >= 1:
                    for param in model.features.parameters():
                        param.requires_grad = True
                break

    best_acc = 0.0
    for i, stage in enumerate(STAGES, 1):
        if i < start_stage:
            print(f"  ✓ Skipping Stage {i} (already completed)")
            continue

        model, best_acc, history = train_one_stage(
            model, stage, class_names, stage_num=i,
            resume_epoch=resume_epoch if i == 3 else 0
        )
        all_history.append(history)
        print(f"\n  Stage {i} Best Accuracy: {best_acc:.2%}")

        # Save per-stage checkpoint so we can resume if interrupted
        stage_ckpt_path = os.path.join(SAVE_DIR, f"stage{i}_ckpt.pth")
        torch.save({
            'model_state_dict': model.state_dict(),
            'class_names': class_names,
            'num_classes': num_classes,
            'accuracy': best_acc,
            'stage': i,
            'architecture': 'efficientnet_v2_s',
        }, stage_ckpt_path)
        print(f"  💾 Stage {i} checkpoint saved → {stage_ckpt_path}")

    # Final save
    print(f"\n{'═' * 60}")
    print(f"  SAVING FINAL MODEL")
    print(f"{'═' * 60}")

    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': num_classes,
        'accuracy': best_acc,
        'architecture': 'efficientnet_v2_s',
        'input_size': 380,
    }, os.path.join(SAVE_DIR, "mineral_model_v2.pth"))

    with open(os.path.join(SAVE_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    # Per-class analysis
    weak = evaluate_per_class(model, DATA_DIR, 380, class_names)

    # Plot training curves
    if all_history:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        for i, hist in enumerate(all_history):
            offset = sum(len(all_history[j]["train_acc"]) for j in range(i))
            x = range(offset, offset + len(hist["train_acc"]))
            axes[0].plot(x, hist["train_acc"], 'b-', alpha=0.7)
            axes[0].plot(x, hist["val_acc"], 'r-', alpha=0.7)
            axes[1].plot(x, hist["train_loss"], 'b-', alpha=0.7)
            axes[1].plot(x, hist["val_loss"], 'r-', alpha=0.7)
        axes[0].set_title("Accuracy"); axes[0].legend(["Train", "Val"])
        axes[0].axhline(y=0.9, color='g', linestyle='--', label='90% target')
        axes[1].set_title("Loss"); axes[1].legend(["Train", "Val"])
        plt.savefig(os.path.join(SAVE_DIR, "training_curves_v2.png"), dpi=150)

    print(f"""
{'═' * 60}
  TRAINING COMPLETE
{'═' * 60}
  Final Accuracy : {best_acc:.2%}
  Model saved to : {SAVE_DIR}/mineral_model_v2.pth
  Curves saved to: {SAVE_DIR}/training_curves_v2.png
  Target 90%     : {'✓ ACHIEVED!' if best_acc >= 0.90 else '✗ Need more work'}
{'═' * 60}
""")
