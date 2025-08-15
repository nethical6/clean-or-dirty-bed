from ultralytics import YOLO
import cv2
import os

# Load a pretrained YOLO model (COCO dataset has "bed" class)
model = YOLO("yolov8n.pt")  # small & fast, you can use yolov8m or yolov8l for better accuracy

# Input and output folders
input_folder = "/home/chime/Documents/BlankPhone/aisnapdata/reddit"
output_folder = "cropped"

# Make sure output folder exists
os.makedirs(output_folder, exist_ok=True)

# COCO "bed" class id
BED_CLASS_ID = 59  # from COCO dataset

# Get all image files in the input folder
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith((".jpg", ".jpeg", ".png",".webp"))]
image_files.sort()  # sort for numerical order

# Prepare output subfolder
items_folder = os.path.join(output_folder, os.path.basename(input_folder), "items")
os.makedirs(items_folder, exist_ok=True)

crop_count = 0
for img_file in image_files:
    img_path = os.path.join(input_folder, img_file)
    results = model(img_path)
    for r in results:
        img = cv2.imread(r.path)
        for box in r.boxes:
            cls_id = int(box.cls[0])
            if cls_id == BED_CLASS_ID:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cropped = img[y1:y2, x1:x2]
                save_path = os.path.join(items_folder, f"{crop_count}.jpg")
                cv2.imwrite(save_path, cropped)
                crop_count += 1

print(f"All beds cropped and saved to {items_folder}/ in numerical order.")
