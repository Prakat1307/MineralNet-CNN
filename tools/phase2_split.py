import os
from pathlib import Path
from sklearn.model_selection import train_test_split
CLEAN_DIR = Path('E:/Mineral Prediction Project/data/minerals_cleaned')
DATA_DIR = Path('E:/Mineral Prediction Project/data')

def main():
    print('=' * 50)
    print('Phase 2: Train/Val/Test Split')
    all_files = []
    labels = []
    for cls_dir in CLEAN_DIR.iterdir():
        if cls_dir.is_dir():
            for img_path in cls_dir.glob('*.jpg'):
                all_files.append(str(img_path))
                labels.append(cls_dir.name)
    if len(all_files) == 0:
        print('ERROR: No files found in minerals_cleaned!')
        return
    X_tr, X_temp, y_tr, y_temp = train_test_split(all_files, labels, test_size=0.3, stratify=labels, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    with open(DATA_DIR / 'split_train.txt', 'w', encoding='utf-8') as f:
        for p in X_tr:
            f.write(p + '\n')
    with open(DATA_DIR / 'split_val.txt', 'w', encoding='utf-8') as f:
        for p in X_val:
            f.write(p + '\n')
    with open(DATA_DIR / 'split_test.txt', 'w', encoding='utf-8') as f:
        for p in X_test:
            f.write(p + '\n')
    print(f'Total split: Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_test)}')
    print('Phase 2 Complete.')
    print('=' * 50)
if __name__ == '__main__':
    main()