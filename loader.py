import random
import shutil
from pathlib import Path

# =====================================================
# CONFIG
# =====================================================

IMAGE_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_data/dt/images"
LABEL_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_data/dt/labels"

OUTPUT_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_dataset"

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42

# =====================================================

random.seed(SEED)

image_dir = Path(IMAGE_DIR)
label_dir = Path(LABEL_DIR)
output_dir = Path(OUTPUT_DIR)

# Create folders
for split in ["train", "val", "test"]:
    (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

# Supported image formats
extensions = [".jpg", ".jpeg", ".png"]

valid_files = []

for img_path in image_dir.iterdir():

    if img_path.suffix.lower() not in extensions:
        continue

    label_path = label_dir / f"{img_path.stem}.txt"

    if label_path.exists():
        valid_files.append(img_path.stem)

print(f"\nValid image-label pairs: {len(valid_files)}")

# Shuffle
random.shuffle(valid_files)

# Split
total = len(valid_files)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_files = valid_files[:train_end]
val_files = valid_files[train_end:val_end]
test_files = valid_files[val_end:]

print(f"Train : {len(train_files)}")
print(f"Val   : {len(val_files)}")
print(f"Test  : {len(test_files)}")

# =====================================================
# COPY FILES
# =====================================================

def copy_split(files, split):

    for stem in files:

        img = None

        for ext in extensions:
            p = image_dir / f"{stem}{ext}"
            if p.exists():
                img = p
                break

        lbl = label_dir / f"{stem}.txt"

        shutil.copy2(
            img,
            output_dir / "images" / split / img.name
        )

        shutil.copy2(
            lbl,
            output_dir / "labels" / split / lbl.name
        )

for split, files in [
    ("train", train_files),
    ("val", val_files),
    ("test", test_files),
]:
    copy_split(files, split)

print("\nDataset split completed successfully.")