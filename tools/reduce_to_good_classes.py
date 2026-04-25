from pathlib import Path
import shutil
import sys
DATASET_ROOT = Path('E:/Mineral Prediction Project/unified_dataset')
BACKUP_DIR = Path('E:/Mineral Prediction Project/removed_classes_backup')
SPLITS = ['train', 'val', 'test']
REMOVE_CLASSES = ['Basalt', 'Bauxite', 'Chalk', 'Coal', 'Iron_Ore', 'Limestone', 'Manganese']
KEEP_CLASSES = ['Clay_Soil', 'Granite', 'Laterite', 'Sandstone', 'Silicate_Mineral', 'Unclassified']

def check_dataset():
    for split in SPLITS:
        split_dir = DATASET_ROOT / split
        if not split_dir.exists():
            print(f'[ERROR] Missing split directory: {split_dir}')
            sys.exit(1)
    print('[OK] Dataset root verified.')

def count_images(class_dir: Path) -> int:
    return len(list(class_dir.rglob('*.jpg'))) + len(list(class_dir.rglob('*.jpeg'))) + len(list(class_dir.rglob('*.png'))) + len(list(class_dir.rglob('*.webp')))

def reduce_dataset(dry_run: bool=False):
    print('=' * 60)
    print('  PATH A: Reducing to 6 High-Quality Classes')
    print('=' * 60)
    print(f"  Mode        : {('DRY RUN (no changes)' if dry_run else 'LIVE')}")
    print(f'  Backup dir  : {BACKUP_DIR}')
    print()
    check_dataset()
    total_moved = 0
    total_images_moved = 0
    for split in SPLITS:
        print(f'--- Split: {split} ---')
        for class_name in REMOVE_CLASSES:
            src = DATASET_ROOT / split / class_name
            dst = BACKUP_DIR / split / class_name
            if not src.exists():
                print(f'  [SKIP] {class_name:<22s} — not found in {split}')
                continue
            n_imgs = count_images(src)
            if dry_run:
                print(f'  [DRY]  Would move {class_name:<22s} ({n_imgs} images) -> {dst}')
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                print(f'  [MOVED] {class_name:<22s} ({n_imgs} images) -> backup')
            total_moved += 1
            total_images_moved += n_imgs
        print()
    print('=' * 60)
    if dry_run:
        print(f'  DRY RUN complete.')
        print(f'  Would move {total_moved} class folders ({total_images_moved:,} images total).')
        print()
        print('  Re-run without --dry-run to apply changes:')
        print('    python tools/reduce_to_good_classes.py')
    else:
        print(f'  Done! Moved {total_moved} class folders ({total_images_moved:,} images).')
        print()
        print('  Kept classes:')
        for cls in KEEP_CLASSES:
            kept_imgs = sum((count_images(DATASET_ROOT / split / cls) for split in SPLITS if (DATASET_ROOT / split / cls).exists()))
            print(f'    {cls:<22s} — {kept_imgs:,} images across all splits')
        print()
        print('  Next steps:')
        print('    1. Delete old checkpoint (optional but recommended):')
        print('       del E:\\Mineral Prediction Project\\saved_model_v4\\latest_checkpoint.pth')
        print('    2. Retrain:')
        print('       python model/step3_train_v4_clean.py')
        print()
        print('  To UNDO (restore all classes):')
        print('    python tools/restore_classes.py')
    print('=' * 60)
if __name__ == '__main__':
    dry_run = '--dry-run' in sys.argv or '-n' in sys.argv
    if dry_run:
        reduce_dataset(dry_run=True)
    else:
        print('This will MOVE the following classes to backup:')
        for c in REMOVE_CLASSES:
            print(f'  - {c}')
        print(f'\nBackup location: {BACKUP_DIR}')
        ans = input('\nContinue? [y/N]: ').strip().lower()
        if ans == 'y':
            reduce_dataset(dry_run=False)
        else:
            print('Aborted. No changes made.')