# -*- coding: utf-8 -*-
"""
step0c_rebalance_for_training.py
---------------------------------
Produces unified_dataset_balanced/ from unified_dataset/ by:
  1. Capping Silicate_Mineral to MAX_CAP images (random sample).
  2. Over-sampling rare classes (< MIN_FLOOR) via repetition.
  3. Preserving val/ and test/ splits unchanged (full copies).

Run:
    mineral_env\Scripts\python app\step0c_rebalance_for_training.py
"""

import shutil
import random
import json
from pathlib import Path
from collections import defaultdict

# ── Configuration ──────────────────────────────────────────────────────────────
SRC_ROOT = Path("E:/Mineral Prediction Project/unified_dataset")
DST_ROOT = Path("E:/Mineral Prediction Project/unified_dataset_balanced")

MAX_CAP   = 3000   # Cap over-represented classes at this many images
MIN_FLOOR = 800    # Over-sample classes below this to reach the floor

random.seed(42)
# ───────────────────────────────────────────────────────────────────────────────


def copy_with_rename(src: Path, dst_dir: Path, prefix: str = "") -> None:
    """Copy src file into dst_dir, adding a prefix to avoid name collisions."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}{src.stem}" if prefix else src.stem
    dst = dst_dir / f"{stem}{src.suffix}"
    if not dst.exists():
        shutil.copy2(src, dst)


def rebalance_split(split: str) -> dict:
    src_split = SRC_ROOT / split
    dst_split = DST_ROOT / split
    stats = {}

    for cls_dir in sorted(src_split.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_name = cls_dir.name
        images = list(cls_dir.glob("*.*"))
        images = [p for p in images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        dst_cls = dst_split / cls_name

        if len(images) == 0:
            print(f"  [{split}] {cls_name}: 0 images — skipped")
            stats[cls_name] = 0
            continue

        if split == "train":
            # ── Cap over-large classes ────────────────────────────────────────
            if len(images) > MAX_CAP:
                images = random.sample(images, MAX_CAP)
                print(f"  [cap]   {cls_name}: capped to {MAX_CAP}")

            # ── Over-sample rare classes ──────────────────────────────────────
            if len(images) < MIN_FLOOR:
                target = MIN_FLOOR
                augmented = list(images)
                idx = 0
                while len(augmented) < target:
                    src_img = images[idx % len(images)]
                    copy_num = idx // len(images) + 1
                    dst_cls.mkdir(parents=True, exist_ok=True)
                    copy_with_rename(src_img, dst_cls, prefix=f"dup{copy_num:03d}_")
                    idx += 1
                    augmented.append(src_img)  # track count only
                print(f"  [boost] {cls_name}: {len(images)} -> {len(augmented)}")
                images_to_copy = images  # copy originals separately below
                # Write originals
                for img in images_to_copy:
                    copy_with_rename(img, dst_cls)
                stats[cls_name] = target
                continue

        # ── Default: copy all images as-is ───────────────────────────────────
        print(f"  [copy]  {cls_name}: {len(images)} images")
        for img in images:
            copy_with_rename(img, dst_cls)
        stats[cls_name] = len(images)

    return stats


def main():
    if DST_ROOT.exists():
        print(f"Destination {DST_ROOT} already exists — removing and rebuilding...")
        shutil.rmtree(DST_ROOT)

    DST_ROOT.mkdir(parents=True, exist_ok=True)
    all_stats = {}

    for split in ["train", "val", "test"]:
        print(f"\n{'='*55}")
        print(f"  Processing split: {split.upper()}")
        print(f"{'='*55}")
        all_stats[split] = rebalance_split(split)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n\n" + "=" * 55)
    print("  REBALANCING SUMMARY")
    print("=" * 55)
    for split, stats in all_stats.items():
        print(f"\n  [{split.upper()}]")
        total = 0
        for cls, cnt in sorted(stats.items()):
            print(f"    {cls:<22s}: {cnt:>5d}")
            total += cnt
        print(f"    {'TOTAL':<22s}: {total:>5d}")

    out_json = DST_ROOT / "rebalancing_stats.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\n  Stats saved -> {out_json}")
    print("\nDone. Use unified_dataset_balanced/ for training.")


if __name__ == "__main__":
    main()
