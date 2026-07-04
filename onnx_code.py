from ultralytics import YOLO
from pathlib import Path
import shutil

MODEL_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/yolo_results/person_safety_7class/weights/best.pt"

EXPORT_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/checkpoints_updated"

model = YOLO(MODEL_PATH)

onnx_path = model.export(
    format="onnx",
    imgsz=640,
    opset=13,
    dynamic=True,
    simplify=True,
    half=True
)

Path(EXPORT_DIR).mkdir(parents=True, exist_ok=True)

destination = Path(EXPORT_DIR) / "person_safety_7class_best.onnx"

shutil.move(onnx_path, destination)

print(f"ONNX saved at:\n{destination}")