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
BATCH_SIZE = -1

PROJECT_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/yolo_results"
RUN_NAME = "ppe_detection"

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
    "/data/WORKSPACE_PIYUSH/manufacturing/checkpoints"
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
    print("YOLO26 PPE TRAINING STARTED")
    print("===================================\n")

    # --------------------------------------------------------
    # RESUME TRAINING
    # --------------------------------------------------------

    if LAST_CKPT.exists():

        print(f"Checkpoint found:\n{LAST_CKPT}")
        print("Resuming training...\n")

        model = YOLO(str(LAST_CKPT))

        model.train(
            resume=True
        )

    else:

        print("No checkpoint found.")
        print("Starting fresh training...\n")

        model = YOLO(MODEL_PATH)

        results = model.train(

            # Dataset
            data=YAML_PATH,

            # Training
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,

            # Hardware
            device=DEVICE,
            workers=16,
            amp=True,

            # Data loading
            cache=True,

            # Output
            project=PROJECT_PATH,
            name=RUN_NAME,

            # Checkpoints
            save=True,
            save_period=10,

            # Optimization
            optimizer="auto",
            cos_lr=True,
            patience=20,

            # Augmentation
            close_mosaic=10,

            # Reproducibility
            seed=42,
            deterministic=True,

            # Logging
            plots=True,
            verbose=True
        )

    # --------------------------------------------------------
    # COPY BEST AND LAST CHECKPOINTS
    # --------------------------------------------------------

    if BEST_CKPT.exists():

        backup_best = CHECKPOINT_DIR / f"{RUN_NAME}_best.pt"

        shutil.copy2(
            BEST_CKPT,
            backup_best
        )

        print(
            f"\nBest checkpoint copied to:\n{backup_best}"
        )

    if LAST_CKPT.exists():

        backup_last = CHECKPOINT_DIR / f"{RUN_NAME}_last.pt"

        shutil.copy2(
            LAST_CKPT,
            backup_last
        )

        print(
            f"\nLast checkpoint copied to:\n{backup_last}"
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