import os
import random
import shutil
from pathlib import Path
TRAIN_DIR = Path('E:/Mineral Prediction Project/unified_dataset/train')
VAL_DIR = Path('E:/Mineral Prediction Project/unified_dataset/val')
TEST_DIR = Path('E:/Mineral Prediction Project/unified_dataset/test')
TARGET_CLASSES = ['Basalt', 'Bauxite', 'Chalk', 'Coal', 'Iron_Ore', 'Limestone', 'Manganese']

def split_class(cls_name):
    train_cls_dir = TRAIN_DIR / cls_name
    val_cls_dir = VAL_DIR / cls_name
    test_cls_dir = TEST_DIR / cls_name
    val_cls_dir.mkdir(parents=True, exist_ok=True)
    test_cls_dir.mkdir(parents=True, exist_ok=True)
    all_images = list(train_cls_dir.glob('*.jpg')) + list(train_cls_dir.glob('*.png')) + list(train_cls_dir.glob('*.jpeg'))
    if len(list(val_cls_dir.glob('*.*'))) > 0:
        print(f'Skipping {cls_name}: Val directory already populated.')
        return
    total = len(all_images)
    if total < 10:
        print(f'Skipping {cls_name}: Not enough images ({total}).')
        return
    random.seed(42)
    random.shuffle(all_images)
    num_test = int(total * 0.1)
    num_val = int(total * 0.1)
    val_images = all_images[:num_val]
    test_images = all_images[num_val:num_val + num_test]
    moved_val = 0
    moved_test = 0
    for img in val_images:
        shutil.move(str(img), str(val_cls_dir / img.name))
        moved_val += 1
    for img in test_images:
        shutil.move(str(img), str(test_cls_dir / img.name))
        moved_test += 1
    print(f'[{cls_name}] Total: {total} -> Moved {moved_val} to Val, {moved_test} to Test. Train kept {total - moved_val - moved_test}.')
if __name__ == '__main__':
    print('Redistributing newly scraped data into Train/Val/Test clusters...')
    for cls in TARGET_CLASSES:
        split_class(cls)
    print('Done!')