$env:PYTHONIOENCODING="utf-8"

Write-Host "============================================="
Write-Host "🚀 LAUNCHING MINERAL PREDICTION PIPELINE v8"
Write-Host "============================================="

Write-Host "`n---> Starting Phase 1: Data Audit & GrabCut Background Cleansing..."
.\mineral_env\Scripts\python.exe tools\clean_dataset_phase1.py
if ($LASTEXITCODE -ne 0) { Write-Host "Phase 1 Failed!"; exit 1 }

Write-Host "`n---> Starting Phase 2: Stratified Train/Val/Test Split Generation..."
.\mineral_env\Scripts\python.exe tools\phase2_split.py
if ($LASTEXITCODE -ne 0) { Write-Host "Phase 2 Failed!"; exit 1 }

Write-Host "`n---> Starting Phase 3, 4, 5: Model Training & Threshold Sweeping..."
.\mineral_env\Scripts\python.exe tools\phase3_train.py
if ($LASTEXITCODE -ne 0) { Write-Host "Phase 3/4/5 Failed!"; exit 1 }

Write-Host "`n✅ PIPELINE COMPLETED FULLY!"
