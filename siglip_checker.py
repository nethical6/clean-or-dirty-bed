from transformers import pipeline
from PIL import Image
import os

# Choose your favorite SigLIP 2 checkpoint
ckpt = "google/siglip2-base-patch16-224"  # or patch16-512, etc.

image_classifier = pipeline(
    task="zero-shot-image-classification",
    model=ckpt,
)

def evaluate_folder(folder_path, label):
    items_folder = os.path.join(folder_path, "items")
    image_files = [f for f in os.listdir(items_folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    image_files.sort(key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else x)
    correct = 0
    incorrect = []
    raw_results = []
    for img_file in image_files:
        print(f"Processing {img_file} for {label} classification...")
        img_path = os.path.join(items_folder, img_file)
        image = Image.open(img_path).convert("RGB")
        candidate_labels = ["clean bed", "messy bed"]
        outputs = image_classifier(image, candidate_labels=candidate_labels)
        raw_results.append(f"{img_file}: {outputs}\n")
        clean_score = next((o['score'] for o in outputs if o['label'] == 'clean bed'), 0)
        messy_score = next((o['score'] for o in outputs if o['label'] == 'messy bed'), 0)
        if label == "clean":
            if clean_score > messy_score:
                correct += 1
            else:
                incorrect.append(img_file)
        else:
            if messy_score > clean_score:
                correct += 1
            else:
                incorrect.append(img_file)
    return correct, len(image_files), incorrect, raw_results

results_log = []
for label in ["clean", "dirty"]:
    folder_path = os.path.join("cropped", label)
    if not os.path.exists(folder_path):
        continue
    correct, total, incorrect, raw_results = evaluate_folder(folder_path, label)
    results_log.append(f"{label}: {correct}/{total} correct\n")
    if incorrect:
        results_log.append(f"Incorrectly classified in {label}: {incorrect}\n")
    with open(f"siglip_raw_{label}.txt", "w") as f:
        f.writelines(raw_results)

with open("siglip_results_summary.txt", "w") as f:
    f.writelines(results_log)

print("Evaluation complete. See siglip_results_summary.txt and siglip_raw_{label}.txt for details.")
