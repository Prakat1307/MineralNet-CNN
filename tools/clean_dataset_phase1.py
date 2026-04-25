import cv2
import numpy as np
import os
import shutil
from pathlib import Path
from tqdm import tqdm
SOURCE_DIR = Path('E:/Mineral Prediction Project/unified_dataset')
DEST_DIR = Path('E:/Mineral Prediction Project/data/minerals_cleaned')
WEAK_CLASSES = {'Bauxite', 'Chalk', 'Coal', 'Basalt', 'Limestone', 'Iron_Ore', 'Manganese'}
ALL_CLASSES = {'Basalt', 'Bauxite', 'Chalk', 'Clay_Soil', 'Coal', 'Granite', 'Iron_Ore', 'Laterite', 'Limestone', 'Manganese', 'Sandstone', 'Silicate_Mineral', 'Unclassified'}

def setup_dirs():
    if DEST_DIR.exists():
        shutil.rmtree(DEST_DIR)
    for c in ALL_CLASSES:
        (DEST_DIR / c).mkdir(parents=True, exist_ok=True)

def is_corrupted(file_path):
    if os.path.getsize(file_path) < 2048:
        return True
    return False

def check_heuristics(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if lap_var < 100:
        return (False, f'Blurry (Laplacian var: {lap_var:.2f})')
    mean_val = np.mean(gray)
    if mean_val < 40 or mean_val > 240:
        return (False, f'Extreme intensity (Mean: {mean_val:.2f})')
    var_val = np.var(gray)
    if var_val < 200:
        return (False, f'Low contrast (Var: {var_val:.2f})')
    return (True, 'Pass')

def fallback_otsu(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = img.shape[:2]
    cx, cy = (w // 2, h // 2)
    if thresh[cy, cx] == 0:
        thresh = cv2.bitwise_not(thresh)
    mask2 = (thresh // 255).astype('uint8')
    if np.sum(mask2) == 0:
        return (False, None)
    fg = cv2.bitwise_and(img, img, mask=mask2)
    inv_mask = 1 - mask2
    bg = np.full_like(img, 128)
    bg = cv2.bitwise_and(bg, bg, mask=inv_mask)
    res = cv2.add(fg, bg)
    if np.mean(fg) < 5:
        return (False, None)
    return (True, res)

def main():
    setup_dirs()
    all_images = list(SOURCE_DIR.rglob('*.jpg')) + list(SOURCE_DIR.rglob('*.png')) + list(SOURCE_DIR.rglob('*.jpeg'))
    deleted_log = open('E:/Mineral Prediction Project/cleaning_deleted_log.txt', 'w', encoding='utf-8')
    skip_log = open('E:/Mineral Prediction Project/cleaning_skip_log.txt', 'w', encoding='utf-8')
    processed_count = 0
    fail_count = 0
    pbar = tqdm(total=len(all_images))
    for file_path in all_images:
        cls_name = file_path.parent.name
        if cls_name not in ALL_CLASSES:
            cls_name = file_path.parent.parent.name
            if cls_name not in ALL_CLASSES:
                pbar.update(1)
                continue
        pbar.set_description(f'Cleaning [{cls_name}]')
        if is_corrupted(file_path):
            if cls_name in WEAK_CLASSES:
                deleted_log.write(f'DELETED (Corrupt) | Class: {cls_name} | File: {file_path.name}\n')
                fail_count += 1
                pbar.update(1)
                continue
        img = cv2.imread(str(file_path))
        if img is None:
            if cls_name in WEAK_CLASSES:
                deleted_log.write(f'DELETED (Unreadable) | Class: {cls_name} | File: {file_path.name}\n')
            else:
                skip_log.write(f'SKIPPED (Unreadable) | Class: {cls_name} | File: {file_path.name}\n')
            fail_count += 1
            pbar.update(1)
            continue
        if cls_name in WEAK_CLASSES:
            passed, reason = check_heuristics(img)
            if not passed:
                deleted_log.write(f'DELETED ({reason}) | Class: {cls_name} | File: {file_path.name}\n')
                fail_count += 1
                pbar.update(1)
                continue
        success, res_img = fallback_otsu(img)
        if not success or res_img is None:
            skip_log.write(f'SKIPPED (Otsu Threshold Failed) | Class: {cls_name} | File: {file_path.name}\n')
            fail_count += 1
            pbar.update(1)
            continue
        base_name = f'clean_{file_path.stem}.jpg'
        split_name = file_path.parent.parent.name
        new_name = f'clean_{split_name}_{file_path.stem}.jpg'
        out_path = DEST_DIR / cls_name / new_name
        cv2.imwrite(str(out_path), res_img)
        processed_count += 1
        pbar.update(1)
    pbar.close()
    deleted_log.close()
    skip_log.close()
    print('=' * 50)
    print('Phase 1 Data Audit & Cleaning Complete.')
    print(f'Total Source Images Found:  {len(all_images)}')
    print(f'Total Successfully Dropped/Skipped: {fail_count}')
    print(f'Total Clean Images Emitted: {processed_count}')
    print('=' * 50)
if __name__ == '__main__':
    main()