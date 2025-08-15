from transformers import pipeline
from PIL import Image
import os
import shutil

# SigLIP checkpoint
ckpt = "google/siglip2-base-patch16-224"

image_classifier = pipeline(
    task="zero-shot-image-classification",
    model=ckpt,
)

reddit_items = os.path.join("cropped", "raw_data", "items")
clean_items = os.path.join("cropped", "clean", "items")
dirty_items = os.path.join("cropped", "dirty", "items")
os.makedirs(clean_items, exist_ok=True)
os.makedirs(dirty_items, exist_ok=True)

image_files = [f for f in os.listdir(reddit_items) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
image_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)

for img_file in image_files:
    img_path = os.path.join(reddit_items, img_file)
    image = Image.open(img_path).convert("RGB")
    candidate_labels = ["clean bed", "messy bed"]
    outputs = image_classifier(image, candidate_labels=candidate_labels)
    clean_score = next((o['score'] for o in outputs if o['label'] == 'clean bed'), 0)
    messy_score = next((o['score'] for o in outputs if o['label'] == 'messy bed'), 0)
    if clean_score > messy_score:
        # Find a unique filename in clean_items
        base, ext = os.path.splitext(img_file)
        dest = os.path.join(clean_items, img_file)
        count = 1
        while os.path.exists(dest):
            dest = os.path.join(clean_items, f"{base}_copy{count}{ext}")
            count += 1
        shutil.move(img_path, dest)
        print(f"Moved {img_file} to clean as {os.path.basename(dest)}")
    else:
        # Find a unique filename in dirty_items
        base, ext = os.path.splitext(img_file)
        dest = os.path.join(dirty_items, img_file)
        count = 1
        while os.path.exists(dest):
            dest = os.path.join(dirty_items, f"{base}_copy{count}{ext}")
            count += 1
        shutil.move(img_path, dest)
        print(f"Moved {img_file} to dirty as {os.path.basename(dest)}")
print("Done sorting reddit images into clean and dirty.")
