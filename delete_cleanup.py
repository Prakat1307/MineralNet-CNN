import os
import shutil
from pathlib import Path

# The core project directory
BASE_PATH = Path("E:/Mineral Prediction Project")

# 1. Obsolete Directories to Remove
dirs_to_remove = [
    "unified_dataset", "unified_dataset_balanced", "audit_samples",
    "outliers_detected", "removed_classes_backup", "real_test_dataset",
    "real_test_results", "clean_data", "exported", "raw_data", "data_pipeline",
    "saved_model", "saved_model_v3", "saved_model_v4", "saved_model_v7",
    "saved_model_v7b", "saved_model_v7c", "saved_model_ultimate",
    "trained_model_v2", "training_logs", "model"
]

# 2. Obsolete Scripts / Clutter to Remove
files_to_remove = [
    "advanced_mineral_scraper.py", "collect_real_test_dataset.py", "download_bauxite.py",
    "download_missing.py", "download_v3.py", "download_v3_boost.py", "download_v3_fixed.py",
    "geo_image_download.py", "get_final_report.py", "icrawler_download.py", "mock_downloads.py",
    "multi_source_download.py", "scraper_report.py", "test_all.py", 
    "wikimedia_api_download.py", "wikimedia_category_download.py",
    "evaluate_test.py", "count_images.py", "confusion_matrix.png", "heatmap_output.jpg", "images.jpg", "test_bauxite.jpg",
    "cleaning_summary.json"
]

def main():
    print("=" * 60)
    print("  PROJECT WORKSPACE PURGE SEQUENCE INITIATED")
    print("=" * 60)

    total_bytes_cleared = 0

    # Purging Directories
    for d_name in dirs_to_remove:
        d_path = BASE_PATH / d_name
        if d_path.exists() and d_path.is_dir():
            print(f"[TRASH] Deleting Folder: {d_name} ...", end=" ")
            try:
                # Calculate size before deletion
                for dirpath, _, filenames in os.walk(d_path):
                    for f in filenames:
                        fp = os.path.join(dirpath, f)
                        if not os.path.islink(fp):
                            total_bytes_cleared += os.path.getsize(fp)
                
                shutil.rmtree(d_path)
                print("Done!")
            except Exception as e:
                print(f"Failed. ({e})")

    # Purging Explicit Files
    for f_name in files_to_remove:
        f_path = BASE_PATH / f_name
        if f_path.exists() and f_path.is_file():
            print(f"[TRASH] Deleting Legacy Script: {f_name}")
            total_bytes_cleared += f_path.stat().st_size
            f_path.unlink()

    # Purging tmp_*.py, *.log, *.txt (except requirements.txt, mineral_paper_updated.tex, run_pipeline.ps1)
    for ext in ['*.txt', '*.log', 'tmp_*.py', 'eval_*.txt']:
        for file in BASE_PATH.glob(ext):
            if file.name == 'requirements.txt' or file.name == 'project_outcomes.md':
                continue
            if file.is_file():
                print(f"[TRASH] Deleting Cache Log: {file.name}")
                total_bytes_cleared += file.stat().st_size
                file.unlink()

    mb_cleared = total_bytes_cleared / (1024 * 1024)
    gb_cleared = total_bytes_cleared / (1024 * 1024 * 1024)
    print("=" * 60)
    if gb_cleared > 1:
        print(f"   WORKSPACE CLEARED SUCCESFULLY! Reclaimed: {gb_cleared:.2f} GB")
    else:
        print(f"   WORKSPACE CLEARED SUCCESFULLY! Reclaimed: {mb_cleared:.2f} MB")
    print("=" * 60)

if __name__ == "__main__":
    main()
