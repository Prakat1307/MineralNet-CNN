from pathlib import Path
import shutil
import sys
DATASET_ROOT = Path('E:/Mineral Prediction Project/unified_dataset')
BACKUP_DIR = Path('E:/Mineral Prediction Project/removed_classes_backup')
SPLITS = ['train', 'val', 'test']

def restore_dataset():
    print('=' * 60)
    print('  Restoring Removed Classes to unified_dataset')
    print('=' * 60)
    if not BACKUP_DIR.exists():
        print(f'[ERROR] Backup directory not found: {BACKUP_DIR}')
        print('  Nothing to restore.')
        sys.exit(1)
    total_restored = 0
    for split in SPLITS:
        split_backup = BACKUP_DIR / split
        if not split_backup.exists():
            continue
        print(f'--- Split: {split} ---')
        for class_dir in sorted(split_backup.iterdir()):
            if not class_dir.is_dir():
                continue
            dst = DATASET_ROOT / split / class_dir.name
            if dst.exists():
                print(f'  [SKIP] {class_dir.name:<22s} — already exists in dataset')
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(class_dir), str(dst))
            print(f'  [RESTORED] {class_dir.name:<22s} -> {dst}')
            total_restored += 1
        print()
    print(f'  Done! Restored {total_restored} class folders.')
    print()
    print('  Remember to delete saved_model_v4/latest_checkpoint.pth')
    print('  before retraining on the full 13-class dataset.')
    print('=' * 60)
if __name__ == '__main__':
    ans = input('Restore ALL backed-up classes to unified_dataset? [y/N]: ').strip().lower()
    if ans == 'y':
        restore_dataset()
    else:
        print('Aborted.')