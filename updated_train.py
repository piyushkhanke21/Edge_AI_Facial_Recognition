from ultralytics import YOLO
from pathlib import Path
import shutil
import os

# ============================================================
# CONFIG
# ============================================================

YAML_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/dataset.yaml"

MODEL_PATH = "yolo26n.pt"

EPOCHS = 200
IMG_SIZE = 640
BATCH_SIZE = 32

PROJECT_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/yolo_results"
RUN_NAME = "person_safety_7class"

DEVICE = 0

# ============================================================
# YOLO OUTPUT PATHS
# ============================================================

RUN_DIR = Path(PROJECT_PATH) / RUN_NAME
WEIGHTS_DIR = RUN_DIR / "weights"

LAST_CKPT = WEIGHTS_DIR / "last.pt"
BEST_CKPT = WEIGHTS_DIR / "best.pt"

# ============================================================
# CHECKPOINT BACKUP DIRECTORY
# ============================================================

CHECKPOINT_DIR = Path(
    "/data/WORKSPACE_PIYUSH/manufacturing/checkpoints_updated"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# TRAINING
# ============================================================

def train():

    print("\n===================================")
    print("YOLOv8 PPE TRAINING STARTED")
    print("===================================\n")

    # --------------------------------------------------------
    # LOAD EXISTING WEIGHTS OR START FRESH
    # --------------------------------------------------------

    if LAST_CKPT.exists():

        print(f"Previous weights found:\n{LAST_CKPT}")
        print("Starting NEW training from existing weights...\n")

        model = YOLO(str(LAST_CKPT))

    else:

        print("No checkpoint found.")
        print("Starting fresh training...\n")

        model = YOLO(MODEL_PATH)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train(

        data=YAML_PATH,

        epochs=EPOCHS,

        imgsz=IMG_SIZE,

        batch=BATCH_SIZE,

        device=DEVICE,

        workers=16,

        pretrained=True,

        amp=True,

        cache=False,

        project=PROJECT_PATH,

        name=RUN_NAME,

        save=True,

        save_period=1,

        patience=20,

        cos_lr=True,

        optimizer="AdamW",

        lr0=0.001,

        weight_decay=0.0005,

        verbose=True,

        plots=True
    )

    # --------------------------------------------------------
    # COPY BEST AND LAST CHECKPOINTS
    # --------------------------------------------------------

    if BEST_CKPT.exists():

        shutil.copy2(
            BEST_CKPT,
            CHECKPOINT_DIR / f"{RUN_NAME}_best.pt"
        )

        print(
            f"\nBest checkpoint copied to:\n"
            f"{CHECKPOINT_DIR / f'{RUN_NAME}_best.pt'}"
        )

    if LAST_CKPT.exists():

        shutil.copy2(
            LAST_CKPT,
            CHECKPOINT_DIR / f"{RUN_NAME}_last.pt"
        )

        print(
            f"\nLast checkpoint copied to:\n"
            f"{CHECKPOINT_DIR / f'{RUN_NAME}_last.pt'}"
        )

    print("\n===================================")
    print("TRAINING COMPLETE")
    print("===================================\n")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    if not os.path.exists(YAML_PATH):

        print("\nERROR:")
        print(f"Dataset YAML not found:\n{YAML_PATH}")

    else:

        train()