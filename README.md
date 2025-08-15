# Clean or Dirty Bed

This project classifies whether a bed is clean or dirty using a YOLOv8 classification model (`best.pt`).

## Project Structure

- `best.pt` — Trained YOLOv8 classification model.
- `crop.py` — Script for cropping images.
- `delete_incorrect.py` — Removes incorrectly labeled or unwanted images.
- `siglip_checker.py` — Utility for checking images with SigLIP.
- `siglip_sort_folder.py` — Sorts images using SigLIP features.
- `split_train_val.py` — Splits dataset into training and validation sets.
- `dataset/` — Contains images and dataset configuration.
- `runs/` — Stores training and prediction results.
- `uncropped/` — Raw images before cropping.

## How to Run Inference with `best.pt`

1. **Install Requirements**
   ```bash
   pip install ultralytics
   ```

2. **Run Inference**
   You can use the YOLOv8 CLI or Python API. Example with CLI:
   ```bash
   yolo classify predict model=best.pt source=path/to/images
   ```
   Or with Python:
   ```python
   from ultralytics import YOLO
   model = YOLO('best.pt')
   results = model('path/to/image_or_folder')
   print(results)
   ```
   Replace `path/to/images` with your image or folder path.

3. **View Results**
   - Predictions will be saved in the `runs/classify/predict/` directory by default.

## Training the Model

To retrain or fine-tune the model:
```bash
python train_yolo_cls.py
```
Or use the YOLOv8 CLI:
```bash
yolo classify train data=dataset/data.yaml model=yolov8n-cls.pt
```

## Dataset Structure

- `dataset/train/clean/` — cropped clean bed images
- `dataset/train/dirty/` — cropped dirty bed images
- `dataset/val/clean/` — cropped clean bed validation images.
- `dataset/val/dirty/` — cropped dirty bed validation images.

## Stats

- **Number of training images:** ~354
- **Number of validation images:** ~88
- **Classes:** clean, dirty

<img src="results.png">
<img src="confusion_matrix_normalized.png">

## Utilities

- Use `crop.py` to crop images before training.
- Use `delete_incorrect.py` to clean up mislabeled data.
- Use `siglip_checker.py` and `siglip_sort_folder.py` for advanced dataset curation.
- Use `split_train_val.py` to split your dataset.
