
import os
import random
from PIL import Image
from torchvision import transforms
import shutil

CLEAN_DIR = "unified_dataset/train"  # use unified 13 classes
BALANCED_DIR = "balanced_data"
TARGET_PER_CLASS = 2500  # aim for this many per class

# Clear destination to avoid doubling up images
if os.path.exists(BALANCED_DIR):
    print(f"Clearing existing {BALANCED_DIR}...")
    shutil.rmtree(BALANCED_DIR)
os.makedirs(BALANCED_DIR, exist_ok=True)

augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
])

print("=" * 60)
print("  CLASS BALANCING")
print("=" * 60)

for class_name in sorted(os.listdir(CLEAN_DIR)):
    src = os.path.join(CLEAN_DIR, class_name)
    dst = os.path.join(BALANCED_DIR, class_name)
    if not os.path.isdir(src):
        continue
    os.makedirs(dst, exist_ok=True)

    images = [f for f in os.listdir(src) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    current = len(images)

    if current == 0:
        print(f"  {class_name:20s} SKIP: 0 images found")
        continue

    # Copy all originals
    for img_name in images:
        shutil.copy2(os.path.join(src, img_name), os.path.join(dst, img_name))

    # Oversample if needed
    if current < TARGET_PER_CLASS:
        needed = TARGET_PER_CLASS - current
        for i in range(needed):
            src_img = random.choice(images)
            img = Image.open(os.path.join(src, src_img)).convert("RGB")
            img = augment(img)
            new_name = f"aug_{i:04d}_{src_img}"
            img.save(os.path.join(dst, new_name))

    # Undersample if way too many
    elif current > TARGET_PER_CLASS * 1.5:
        all_files = os.listdir(dst)
        to_remove = random.sample(all_files, current - TARGET_PER_CLASS)
        for f in to_remove:
            os.remove(os.path.join(dst, f))

    final_count = len(os.listdir(dst))
    bar = "█" * (final_count // 100)
    print(f"  {class_name:20s} {current:5d} → {final_count:5d}  {bar}")

print("=" * 60)
print("  All classes balanced!")
print("=" * 60)
