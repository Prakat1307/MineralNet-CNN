import torch
import numpy as np
import shutil
import argparse
from pathlib import Path
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATASET_ROOT = Path('E:/Mineral Prediction Project/unified_dataset')
OUTLIER_DIR = Path('E:/Mineral Prediction Project/outliers_detected')
CONTAMINATION_RATE = 0.08
BATCH_SIZE = 32
NUM_WORKERS = 0
TARGET_CLASSES = ['Coal', 'Bauxite', 'Limestone', 'Chalk', 'Manganese', 'Granite', 'Sandstone']

def build_feature_extractor():
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()
    model = model.to(DEVICE).eval()
    return model

def extract_features(split='train'):
    print(f'\nExtracting features from [{split}] split...')
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    dataset = datasets.ImageFolder(DATASET_ROOT / split, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model = build_feature_extractor()
    all_features = []
    with torch.no_grad():
        for i, (inputs, _) in enumerate(loader):
            inputs = inputs.to(DEVICE)
            feats = model(inputs).cpu().numpy()
            all_features.append(feats)
            if (i + 1) % 20 == 0:
                print(f'  Processed {(i + 1) * BATCH_SIZE}/{len(dataset)} images...', end='\r')
    features = np.vstack(all_features)
    sample_paths = [s[0] for s in dataset.samples]
    class_labels = [s[1] for s in dataset.samples]
    class_names = dataset.classes
    print(f'  ✅ Feature extraction complete: {features.shape}')
    return (features, sample_paths, class_labels, class_names)

def detect_and_move_outliers(split='train', dry_run=False):
    print('=' * 60)
    print('PHASE 1.3 — AUTOMATED OUTLIER DETECTION')
    if dry_run:
        print('DRY RUN — no files will be moved')
    print('=' * 60)
    print(f'  Device        : {DEVICE}')
    print(f'  Contamination : {CONTAMINATION_RATE:.0%}')
    print(f'  Split         : {split}')
    features, paths, labels, class_names = extract_features(split)
    class_indices = {}
    for idx, label in enumerate(labels):
        class_indices.setdefault(label, []).append(idx)
    total_flagged = 0
    results = []
    for class_id, indices in sorted(class_indices.items()):
        class_name = class_names[class_id]
        if TARGET_CLASSES and class_name not in TARGET_CLASSES:
            results.append((class_name, len(indices), 0))
            continue
        class_features = features[indices]
        n_components = min(50, class_features.shape[0] - 1, class_features.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        reduced = pca.fit_transform(class_features)
        iso = IsolationForest(contamination=CONTAMINATION_RATE, n_estimators=200, random_state=42, n_jobs=-1)
        predictions = iso.fit_predict(reduced)
        outlier_mask = predictions == -1
        outlier_indices = [indices[i] for i, is_out in enumerate(outlier_mask) if is_out]
        count = len(outlier_indices)
        total_flagged += count
        results.append((class_name, len(indices), count))
        print(f'\n  [{class_name}] {len(indices)} images → {count} outliers flagged ({count / len(indices) * 100:.1f}%)')
        if not dry_run:
            out_dir = OUTLIER_DIR / split / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx in outlier_indices:
                src = Path(paths[idx])
                dst = out_dir / src.name
                if src.exists():
                    shutil.move(str(src), dst)
                    print(f'    Moved: {src.name}')
    print('\n' + '=' * 60)
    print('SUMMARY')
    print(f"  {'Class':<22} {'Total':>7} {'Flagged':>9} {'%':>6}")
    print('  ' + '-' * 48)
    for class_name, total, flagged in results:
        pct = f'{flagged / total * 100:.1f}%' if total > 0 else '—'
        print(f'  {class_name:<22} {total:>7} {flagged:>9} {pct:>7}')
    print('  ' + '-' * 48)
    print(f"  {'TOTAL':<22} {sum((r[1] for r in results)):>7} {total_flagged:>9}")
    if not dry_run:
        print(f'\n✅ Moved {total_flagged} outliers to {OUTLIER_DIR}')
        print('\nNEXT STEPS:')
        print('  1. Review outliers_detected/ in File Explorer')
        print('  2. Delete the ones that are genuinely bad')
        print('  3. Move any good ones back to the dataset:')
        print('     python tools/detect_outliers.py --restore')
        print('  4. Retrain the model')
    else:
        print(f'\n✅ Dry run complete. {total_flagged} images would be flagged.')
        print('   Run without --dry-run to actually move them.')

def restore_outliers(split='train'):
    print('Restoring flagged images back to dataset...')
    restored = 0
    for class_dir in (OUTLIER_DIR / split).iterdir():
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        target_dir = DATASET_ROOT / split / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for img in class_dir.iterdir():
            if img.is_file():
                shutil.move(str(img), target_dir / img.name)
                restored += 1
    print(f'✅ Restored {restored} images back to {DATASET_ROOT / split}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Per-class outlier detector')
    parser.add_argument('--split', default='train', help='Dataset split to scan (train/val/test)')
    parser.add_argument('--dry-run', action='store_true', help="Report only, don't move files")
    parser.add_argument('--restore', action='store_true', help='Move outliers back to dataset')
    parser.add_argument('--all', action='store_true', help='Run on all classes, not just problem ones')
    args = parser.parse_args()
    if args.all:
        TARGET_CLASSES = None
    if args.restore:
        restore_outliers(args.split)
    else:
        detect_and_move_outliers(args.split, dry_run=args.dry_run)