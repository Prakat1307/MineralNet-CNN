from pathlib import Path
DATASET_ROOT = Path('E:/Mineral Prediction Project/unified_dataset')
SPLITS = ['train', 'val', 'test']
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum((1 for f in folder.rglob('*') if f.suffix.lower() in IMG_EXTS))

def main():
    print('=' * 65)
    print('  Image Count per Class')
    print('=' * 65)
    all_classes = set()
    for split in SPLITS:
        split_dir = DATASET_ROOT / split
        if split_dir.exists():
            all_classes.update((d.name for d in split_dir.iterdir() if d.is_dir()))
    all_classes = sorted(all_classes)
    header = f"  {'Class':<22s}"
    for split in SPLITS:
        header += f'  {split:>8s}'
    header += f"  {'Total':>8s}"
    print(header)
    print('  ' + '-' * 60)
    grand_total = 0
    for cls in all_classes:
        counts = {}
        for split in SPLITS:
            counts[split] = count_images(DATASET_ROOT / split / cls)
        total = sum(counts.values())
        grand_total += total
        row = f'  {cls:<22s}'
        for split in SPLITS:
            row += f'  {counts[split]:>8,}'
        row += f'  {total:>8,}'
        print(row)
    print('  ' + '-' * 60)
    print(f"  {'TOTAL':<22s}  {'':>8s}  {'':>8s}  {'':>8s}  {grand_total:>8,}")
    print()
    print(f'  Classes found: {len(all_classes)}')
    print(f'  Grand total  : {grand_total:,} images')
    print('=' * 65)
if __name__ == '__main__':
    main()