import os
import ast

# Path to the summary file
txt_path = "siglip_results_summary.txt"

with open(txt_path, "r") as f:
    lines = f.readlines()

for line in lines:
    if line.startswith("Incorrectly classified in clean:"):
        clean_list = ast.literal_eval(line.split(": ")[1])
        for fname in clean_list:
            fpath = os.path.join("cropped", "clean", "items", fname)
            if os.path.exists(fpath):
                os.remove(fpath)
                print(f"Deleted {fpath}")
    if line.startswith("Incorrectly classified in dirty:"):
        dirty_list = ast.literal_eval(line.split(": ")[1])
        for fname in dirty_list:
            fpath = os.path.join("cropped", "dirty", "items", fname)
            if os.path.exists(fpath):
                os.remove(fpath)
                print(f"Deleted {fpath}")
print("Done deleting incorrectly classified files.")
