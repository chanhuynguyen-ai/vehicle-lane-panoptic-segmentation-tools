# Vehicle & Lane Panoptic Segmentation Dataset Tools

Python tools for refining and rebuilding a road-scene segmentation dataset exported from Roboflow.

This project improves the `vehicle` segmentation class while preserving the original lane and lane-divider classes. The final output is a full YOLO Segmentation dataset containing all classes, where `vehicle` masks are replaced by a smoother updated version.

---

## 1. Project Purpose

This repository contains scripts for:

- Refining `vehicle` segmentation masks using GrabCut and contour smoothing.
- Rebuilding the full all-class segmentation dataset.
- Preserving lane and lane-divider annotations from the original COCO dataset.
- Removing unwanted / trash classes.
- Generating semantic-style preview images for review.
- Uploading the final dataset to Roboflow.

This repository should contain **code and documentation only**. The image dataset and generated labels should not be committed to GitHub.

---

## 2. Final Classes

The final dataset contains 9 classes:

```text
0: dashed-white
1: dashed-yellow
2: double-solid-white
3: main-lane
4: other-lane
5: solid-white
6: solid-yellow
7: turn-lane
8: vehicle
```

Ignored / removed classes from the original dataset:

```text
dataset-classes-vehicle-lane-divider
0
4
```

---

## 3. Repository Structure

```text
vehicle-lane-panoptic-segmentation-tools/
├── README.md
├── requirements.txt
├── .gitignore
├── scripts/
│   ├── 01_make_vehicle_smooth.py
│   ├── 02_rebuild_all_classes_dataset.py
│   ├── 03_make_semantic_review.py
│   ├── 04_upload_to_roboflow.py
│   └── utils_review_all_segmentation.py
├── configs/
│   ├── class_names.yaml
│   └── vehicle_smooth_config.yaml
├── docs/
└── examples/
```

---

## 4. Processing Pipeline

```text
Original Roboflow COCO Segmentation Dataset
        ↓
Extract and refine vehicle masks
        ↓
Create vehicle-only smooth dataset
        ↓
Rebuild full all-class YOLO segmentation dataset
        ↓
Generate semantic-style review previews
        ↓
Upload final dataset to Roboflow
```

The `vehicle` class is refined using:

- COCO polygon to binary mask conversion
- GrabCut edge-aware mask refinement
- Morphological smoothing
- Hole filling
- Contour resampling
- Chaikin smoothing
- Polygon simplification
- YOLO Segmentation export

---

## 5. Requirements

Install dependencies:

```powershell
pip install -r requirements.txt
```

Recommended `requirements.txt`:

```text
opencv-python
numpy
pyyaml
tqdm
roboflow
```

Optional for YOLO training:

```text
ultralytics
```

---

## 6. Expected Input Dataset

The original dataset should be exported from Roboflow in **COCO Segmentation** format.

Expected structure:

```text
dataset-classes-vehicle-lane-divider.coco-segmentation/
├── train/
│   ├── _annotations.coco.json
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
```

The main annotation file should be:

```text
train/_annotations.coco.json
```

---

## 7. Recommended Path Setup on Windows

Example:

```powershell
$repo="C:\Users\ADMIN\Downloads\vehicle-lane-panoptic-segmentation-tools"
$data="C:\Users\ADMIN\Downloads\dataset-classes-vehicle-lane-divider.coco-segmentation"
```

Check that the original COCO annotation exists:

```powershell
Test-Path "$data\train\_annotations.coco.json"
```

Expected output:

```text
True
```

Do not use `--src .` unless you are currently inside the original dataset folder.

---

## 8. Step 1 — Create Smooth Vehicle Dataset

This step processes only the `vehicle` class.

Script:

```text
scripts/01_make_vehicle_smooth.py
```

Run:

```powershell
python "$repo\scripts\01_make_vehicle_smooth.py" `
  --src "$data" `
  --out "$data\dataset_vehicle_grabcut_smooth" `
  --overwrite 1 `
  --val-ratio 0.15 `
  --test-ratio 0.05 `
  --negative-ratio 0.10 `
  --preview 300 `
  --grabcut-min-area 700 `
  --grabcut-pad-ratio 0.10 `
  --grabcut-iter 4 `
  --core-erode 5 `
  --allowed-expand 5 `
  --close-kernel 5 `
  --open-kernel 1 `
  --blur-ksize 3 `
  --min-component-area 10 `
  --resample-points 220 `
  --chaikin-iter 3 `
  --epsilon-ratio 0.002 `
  --min-area 10 `
  --min-points 14 `
  --max-points 260 `
  --opacity 0.32 `
  --line-thickness 2
```

Expected output:

```text
dataset_vehicle_grabcut_smooth/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── preview/
└── data.yaml
```

This dataset contains only one class:

```text
vehicle
```

This is an intermediate dataset. Do not upload it to Roboflow if the goal is to upload all classes.

---

## 9. Why the Vehicle Dataset Has Fewer Images

The original dataset has 4492 images, but the intermediate vehicle dataset may contain fewer images.

This is expected because the script selects:

```text
all images with vehicle
+
a percentage of negative images without vehicle
```

The negative image percentage is controlled by:

```powershell
--negative-ratio 0.10
```

In this project, the intermediate vehicle dataset had 3093 selected images. This is correct.

---

## 10. Step 2 — Rebuild Full All-Class Dataset

This step creates the final dataset containing all classes.

Script:

```text
scripts/02_rebuild_all_classes_dataset.py
```

Logic:

```text
Original COCO dataset
+ lane and lane-divider annotations from COCO
- old vehicle annotations
+ smooth vehicle annotations
= final all-class YOLO Segmentation dataset
```

Run:

```powershell
python "$repo\scripts\02_rebuild_all_classes_dataset.py" `
  --src "$data" `
  --vehicle "$data\dataset_vehicle_grabcut_smooth" `
  --out "$data\dataset_all_seg_with_smooth_vehicle_FULL" `
  --overwrite 1 `
  --val-ratio 0.15 `
  --test-ratio 0.05 `
  --preview 500
```

Expected output:

```text
dataset_all_seg_with_smooth_vehicle_FULL/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── preview_all/
└── data.yaml
```

Expected final count:

```text
Train images: 3595
Val images:   673
Test images:  224
Total images: 4492
```

This is the dataset that should be uploaded to Roboflow.

---

## 11. Step 3 — Verify Final Dataset Count

Run:

```powershell
$ds="$data\dataset_all_seg_with_smooth_vehicle_FULL"

$train_imgs=(Get-ChildItem "$ds\images\train" -File | Where-Object {$_.Extension -match "\.(jpg|jpeg|png|bmp|webp)$"}).Count
$val_imgs=(Get-ChildItem "$ds\images\val" -File | Where-Object {$_.Extension -match "\.(jpg|jpeg|png|bmp|webp)$"}).Count
$test_imgs=(Get-ChildItem "$ds\images\test" -File | Where-Object {$_.Extension -match "\.(jpg|jpeg|png|bmp|webp)$"}).Count

Write-Host "Images train:" $train_imgs
Write-Host "Images val:  " $val_imgs
Write-Host "Images test: " $test_imgs
Write-Host "Images total:" ($train_imgs+$val_imgs+$test_imgs)
```

Expected:

```text
Images total: 4492
```

Do not upload to Roboflow until the count is correct.

---

## 12. Step 4 — Generate Semantic Review Images

This step creates colored preview images similar to semantic segmentation maps.

Script:

```text
scripts/03_make_semantic_review.py
```

Run:

```powershell
python "$repo\scripts\03_make_semantic_review.py" `
  --dataset "$data\dataset_all_seg_with_smooth_vehicle_FULL" `
  --out "$data\semantic_style_review_colored_FULL" `
  --overwrite 1 `
  --preview 500 `
  --background-brightness 0.30 `
  --fill-alpha 1.0 `
  --show-outlines 0 `
  --show-labels 0
```

Expected output:

```text
semantic_style_review_colored_FULL/
├── train/
├── val/
└── test/
```

This folder is only for visual inspection. Do not upload it as a training dataset.

---

## 13. Step 5 — Upload Final Dataset to Roboflow

The correct folder to upload is:

```text
dataset_all_seg_with_smooth_vehicle_FULL
```

Do not upload:

```text
dataset_vehicle_grabcut_smooth
semantic_style_review_colored_FULL
preview_all
```

Set the Roboflow API key as an environment variable:

```powershell
$env:ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
```

Never hard-code the API key inside Python files.

Run:

```powershell
python "$repo\scripts\04_upload_to_roboflow.py"
```

Recommended Roboflow project type:

```text
instance-segmentation
```

Recommended project name:

```text
computervisionrospi5-all-classes-smooth-v2-full
```

After uploading, check Roboflow:

```text
Dataset count: 4492 images
Class count: 9
Vehicle masks: smooth updated version
Lane/divider classes: preserved
Trash classes: removed
```

Do not generate a Roboflow version until you confirm:

- The image count is correct.
- The class count is correct.
- Vehicle masks are smooth.
- Lane and divider annotations are still present.
- Unwanted classes are removed.

---

## 14. Script Descriptions

### `01_make_vehicle_smooth.py`

Creates a smooth `vehicle` segmentation dataset.

Main operations:

- Reads original COCO segmentation annotations.
- Extracts `vehicle` masks.
- Refines masks using GrabCut.
- Smooths contours.
- Exports YOLO Segmentation labels.

Output:

```text
dataset_vehicle_grabcut_smooth
```

### `02_rebuild_all_classes_dataset.py`

Builds the final all-class dataset.

Main operations:

- Reads the original COCO dataset.
- Preserves lane and lane-divider annotations.
- Removes old vehicle annotations.
- Inserts updated smooth vehicle annotations.
- Removes trash classes.
- Exports a full YOLO Segmentation dataset.

Output:

```text
dataset_all_seg_with_smooth_vehicle_FULL
```

### `03_make_semantic_review.py`

Creates semantic-style review images.

Main operations:

- Reads YOLO Segmentation labels.
- Draws colored segmentation masks.
- Uses a darkened background for easier visual inspection.

Output:

```text
semantic_style_review_colored_FULL
```

### `04_upload_to_roboflow.py`

Uploads the final all-class dataset to Roboflow.

Main operations:

- Checks local dataset structure.
- Counts images and labels.
- Uploads the dataset using the Roboflow Python SDK.
- Uses an API key from the `ROBOFLOW_API_KEY` environment variable.

### `utils_review_all_segmentation.py`

Utility script for reviewing all segmentation classes with the updated vehicle class.

---

## 15. Dataset Folders

Intermediate vehicle-only dataset:

```text
dataset_vehicle_grabcut_smooth
```

Purpose:

```text
Used only for smoothing vehicle masks.
Not for final Roboflow upload.
```

Final all-class dataset:

```text
dataset_all_seg_with_smooth_vehicle_FULL
```

Purpose:

```text
Final dataset containing all classes.
This is the folder to upload to Roboflow.
```

Semantic review dataset:

```text
semantic_style_review_colored_FULL
```

Purpose:

```text
Visual inspection only.
Not for training.
Not for Roboflow upload.
```

---

## 16. Recommended `.gitignore`

```gitignore
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.venv/
venv/
env/

# Dataset folders
train/
valid/
test/
dataset_*/
semantic_style_review*/
preview/
preview_all/

# YOLO / training outputs
runs/
weights/
*.pt
*.onnx
*.engine
*.tflite

# Archives
*.zip
*.rar
*.7z
*.tar
*.gz

# Secrets
.env
*.env
secrets.json
credentials.json
api_key.txt
roboflow_key.txt

# OS / editor
.DS_Store
Thumbs.db
.vscode/
.idea/

# Logs
*.log
```

---

## 17. Troubleshooting

### Error: `FileNotFoundError: Không tìm thấy _annotations.coco.json`

Cause:

```text
--src does not point to the original COCO Segmentation dataset.
```

Fix:

```powershell
python "$repo\scripts\01_make_vehicle_smooth.py" --src "$data" --out "$data\dataset_vehicle_grabcut_smooth" --overwrite 1
```

### Error: Roboflow only shows a few hundred images

Cause:

```text
An incomplete dataset folder was uploaded.
```

Fix:

Upload only:

```text
dataset_all_seg_with_smooth_vehicle_FULL
```

Check the image count first:

```text
Images total: 4492
```

### Error: `dataset_vehicle_grabcut_smooth` has only vehicle

This is expected.

```text
dataset_vehicle_grabcut_smooth = intermediate vehicle-only dataset
dataset_all_seg_with_smooth_vehicle_FULL = final all-class dataset
```

Only upload the final all-class dataset.

### Error: Terminal seems stuck

The smoothing step can take a long time because it uses GrabCut.

Do not press:

```text
Ctrl + C
```

Wait until the script prints:

```text
DONE - FINISHED SUCCESSFULLY
```

### Error: API key exposed

If a Roboflow API key was accidentally shared, revoke it immediately:

```text
Roboflow Account Settings
→ API Keys
→ Revoke old key
→ Create new key
```

Use environment variables only:

```powershell
$env:ROBOFLOW_API_KEY="YOUR_KEY"
```

---

## 18. Security Notes

Never commit:

```text
Roboflow API keys
.env files
credentials.json
secrets.json
private keys
```

The upload script should read the key like this:

```python
import os

api_key = os.environ.get("ROBOFLOW_API_KEY")
```

---

## 19. GitHub Usage

Initialize and push the repository:

```powershell
cd C:\Users\ADMIN\Downloads\vehicle-lane-panoptic-segmentation-tools

git init
git branch -M main
git add .
git commit -m "Add vehicle and lane segmentation dataset tools"
```

Create and push to GitHub with GitHub CLI:

```powershell
gh auth login
gh repo create chanhuynguyen-ai/vehicle-lane-panoptic-segmentation-tools --public --source . --remote origin --push
```

If you do not have permission to create a repository under `chanhuynguyen-ai`, create it under the currently authenticated GitHub account:

```powershell
gh repo create vehicle-lane-panoptic-segmentation-tools --public --source . --remote origin --push
```

---

## 20. Final Checklist Before Roboflow Upload

Before uploading, confirm:

```text
[ ] dataset_all_seg_with_smooth_vehicle_FULL exists
[ ] data.yaml exists
[ ] images/train exists
[ ] images/val exists
[ ] images/test exists
[ ] labels/train exists
[ ] labels/val exists
[ ] labels/test exists
[ ] total images = 4492
[ ] class count = 9
[ ] vehicle mask is smooth
[ ] lane classes are preserved
[ ] trash classes are removed
[ ] API key is not inside the code
```

---

## 21. Final Output Summary

Final dataset:

```text
dataset_all_seg_with_smooth_vehicle_FULL
```

Expected final count:

```text
Train images: 3595
Val images:   673
Test images:  224
Total images: 4492
```

Final classes:

```text
dashed-white
dashed-yellow
double-solid-white
main-lane
other-lane
solid-white
solid-yellow
turn-lane
vehicle
```

The `vehicle` class is the updated smooth version.

---

## 22. Author

Developed for a road-scene computer vision and robotics dataset workflow.

GitHub:

```text
https://github.com/chanhuynguyen-ai
```

---

## 23. License

MIT License is recommended for this repository unless your dataset or source annotations have a different license restriction.
