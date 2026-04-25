import os
import sys
import shutil
import random
import argparse
from pathlib import Path
DATASET_ROOT = Path('E:/Mineral Prediction Project/unified_dataset')
AUDIT_DIR = Path('E:/Mineral Prediction Project/audit_samples')
SPLITS = ['train', 'val', 'test']
SAMPLE_COUNT = 50
PROBLEM_CLASSES = ['Coal', 'Bauxite', 'Limestone', 'Chalk', 'Manganese', 'Granite', 'Sandstone', 'Basalt']

def sample_for_audit():
    print('=' * 60)
    print('PHASE 1.1 — IMAGE AUDIT SAMPLER')
    print('=' * 60)
    total_copied = 0
    for split in SPLITS:
        for class_name in PROBLEM_CLASSES:
            class_path = DATASET_ROOT / split / class_name
            if not class_path.exists():
                continue
            images = list(class_path.glob('*.jpg')) + list(class_path.glob('*.jpeg')) + list(class_path.glob('*.png')) + list(class_path.glob('*.webp'))
            if not images:
                continue
            samples = random.sample(images, min(SAMPLE_COUNT, len(images)))
            output_dir = AUDIT_DIR / split / class_name
            output_dir.mkdir(parents=True, exist_ok=True)
            for img in samples:
                shutil.copy2(img, output_dir / img.name)
            total_copied += len(samples)
            print(f'  [{split}] {class_name:20s} → copied {len(samples)} samples')
    print(f'\n✅ Total copied: {total_copied} images → {AUDIT_DIR}')
    print('\n' + '=' * 60)
    print('📋 REVIEW CHECKLIST:')
    print('  Open audit_samples/ in Windows Explorer (File Explorer)')
    print('  For EACH class, delete any images that are:')
    print('    ❌ Mining equipment / trucks / conveyor belts')
    print('    ❌ Processed/refined material (want RAW rocks only)')
    print('    ❌ Very blurry or low resolution')
    print('    ❌ Images with large text overlays')
    print('    ❌ Stock photos of buildings/roads made FROM the mineral')
    print('    ❌ Cannot visually distinguish from another class')
    print('\nAfter deleting bad samples, run:')
    print('  python tools/audit_images.py --apply')
    print('=' * 60)

def apply_audit():
    print('=' * 60)
    print('PHASE 1.1 — APPLYING AUDIT (Removing bad originals)')
    print('=' * 60)
    if not AUDIT_DIR.exists():
        print('❌ audit_samples/ folder not found. Run without --apply first.')
        return
    removed_count = 0
    quarantine_dir = Path('E:/Mineral Prediction Project/quarantine_bad')
    for split in SPLITS:
        for class_name in PROBLEM_CLASSES:
            audit_class_dir = AUDIT_DIR / split / class_name
            dataset_class_dir = DATASET_ROOT / split / class_name
            if not audit_class_dir.exists() or not dataset_class_dir.exists():
                continue
            kept_names = {f.name for f in audit_class_dir.iterdir() if f.is_file()}
            all_original = list(dataset_class_dir.glob('*.jpg')) + list(dataset_class_dir.glob('*.jpeg')) + list(dataset_class_dir.glob('*.png')) + list(dataset_class_dir.glob('*.webp'))
            for img_path in all_original:
                if img_path.name not in kept_names:
                    q_dir = quarantine_dir / split / class_name
                    q_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(img_path), q_dir / img_path.name)
                    removed_count += 1
    print(f'\n✅ Moved {removed_count} bad images to quarantine/')
    print(f'   Location: {quarantine_dir}')
    print('   (Images are quarantined, not permanently deleted — review before wiping)')
    print('\nNext step: python tools/detect_outliers.py')

def print_class_stats():
    print('\n📊 DATASET STATS:')
    print(f"  {'Class':<22} {'Train':>7} {'Val':>7} {'Test':>7}  {'Total':>8}")
    print('  ' + '-' * 55)
    for class_name in sorted(os.listdir(DATASET_ROOT / 'train')):
        counts = []
        for split in SPLITS:
            p = DATASET_ROOT / split / class_name
            counts.append(len(list(p.glob('*.*'))) if p.exists() else 0)
        total = sum(counts)
        flag = ' 🚨' if total < 1500 else ' ⚠️' if total < 2500 else ''
        print(f'  {class_name:<22} {counts[0]:>7} {counts[1]:>7} {counts[2]:>7}  {total:>8}{flag}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mineral dataset audit tool')
    parser.add_argument('--apply', action='store_true', help="Apply audit: move deleted samples' originals to quarantine")
    parser.add_argument('--stats', action='store_true', help='Print current class image counts')
    args = parser.parse_args()
    if args.stats:
        print_class_stats()
    elif args.apply:
        apply_audit()
        print_class_stats()
    else:
        sample_for_audit()
        print_class_stats()