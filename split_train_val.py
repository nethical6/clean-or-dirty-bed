import os
import random
import shutil

random.seed(42)  # For reproducibility

base_dir = "dataset"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

for cls in ["clean", "dirty"]:
    src = os.path.join(train_dir, cls)
    dst = os.path.join(val_dir, cls)
    os.makedirs(dst, exist_ok=True)
    images = [f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    images.sort()
    n_val = max(1, int(0.2 * len(images)))
    val_images = random.sample(images, n_val)
    for img in val_images:
        shutil.move(os.path.join(src, img), os.path.join(dst, img))
        print(f"Moved {img} from {src} to {dst}")
print("Validation set prepared (20% of each class moved to val/)")
