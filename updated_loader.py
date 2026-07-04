import random
import shutil
from pathlib import Path
from math import ceil

# =====================================================
# CONFIG
# =====================================================

IMAGE_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_augmented_data/images"
LABEL_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_augmented_data/labels"

OUTPUT_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/updated_augmented_dataset"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Number of consecutive frames kept together
BLOCK_SIZE = 10

SEED = 42

# =====================================================

random.seed(SEED)

image_dir = Path(IMAGE_DIR)
label_dir = Path(LABEL_DIR)
output_dir = Path(OUTPUT_DIR)

# =====================================================
# CLEAN OUTPUT DIRECTORY
# =====================================================

if output_dir.exists():
    shutil.rmtree(output_dir)

# =====================================================
# CREATE FOLDERS
# =====================================================

for split in ["train", "val", "test"]:
    (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

# =====================================================
# FIND VALID IMAGE-LABEL PAIRS
# =====================================================

extensions = [".jpg", ".jpeg", ".png"]

valid_files = []

for img_path in image_dir.iterdir():

    if img_path.suffix.lower() not in extensions:
        continue

    label_path = label_dir / f"{img_path.stem}.txt"

    if label_path.exists():
        valid_files.append(img_path.stem)

# Sort sequentially
valid_files = sorted(valid_files)

print(f"\nValid image-label pairs: {len(valid_files)}")

# =====================================================
# CREATE FRAME BLOCKS
# =====================================================

blocks = []

for i in range(0, len(valid_files), BLOCK_SIZE):
    blocks.append(valid_files[i:i + BLOCK_SIZE])

print(f"Total blocks: {len(blocks)}")

# Shuffle blocks, NOT individual frames
random.shuffle(blocks)

# =====================================================
# SPLIT BLOCKS
# =====================================================

total_blocks = len(blocks)

train_end = int(total_blocks * TRAIN_RATIO)
val_end = train_end + int(total_blocks * VAL_RATIO)

train_blocks = blocks[:train_end]
val_blocks = blocks[train_end:val_end]
test_blocks = blocks[val_end:]

train_files = [f for block in train_blocks for f in block]
val_files = [f for block in val_blocks for f in block]
test_files = [f for block in test_blocks for f in block]

print(f"\nTrain : {len(train_files)}")
print(f"Val   : {len(val_files)}")
print(f"Test  : {len(test_files)}")

# =====================================================
# COPY FUNCTION
# =====================================================

def copy_split(files, split):

    copied = 0

    for stem in files:

        img = None

        for ext in extensions:
            p = image_dir / f"{stem}{ext}"

            if p.exists():
                img = p
                break

        if img is None:
            continue

        lbl = label_dir / f"{stem}.txt"

        shutil.copy2(
            img,
            output_dir / "images" / split / img.name
        )

        shutil.copy2(
            lbl,
            output_dir / "labels" / split / lbl.name
        )

        copied += 1

    print(f"{split}: copied {copied} files")

# =====================================================
# COPY DATA
# =====================================================

copy_split(train_files, "train")
copy_split(val_files, "val")
copy_split(test_files, "test")

# =====================================================
# SUMMARY
# =====================================================

print("\n===================================")
print("DATASET SPLIT COMPLETED")
print("===================================")

print(f"Train Images : {len(train_files)}")
print(f"Val Images   : {len(val_files)}")
print(f"Test Images  : {len(test_files)}")