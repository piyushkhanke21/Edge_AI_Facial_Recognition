from ultralytics import YOLO
from pathlib import Path
import cv2

MODEL_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/yolo_results/ppe_detection5/weights/best.pt"

IMAGE_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/dataset/images/test/29.jpg"

OUTPUT_DIR = "/data/WORKSPACE_PIYUSH/manufacturing/inference_result"

CONFIDENCE = 0.25

CLASS_MAP = {
    0: "helmet",
    1: "person",
    2: "gloves",
    3: "without_gloves",
    4: "without_helmet",
    5: "mobile"
}

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

results = model.predict(
    source=IMAGE_PATH,
    conf=CONFIDENCE,
    save=False,
    verbose=False
)

result = results[0]

print("\n========== DETECTIONS ==========")

for i, box in enumerate(result.boxes, start=1):

    cls_id = int(box.cls[0])
    conf = float(box.conf[0])

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    print(
        f"{i}. "
        f"{CLASS_MAP[cls_id]} "
        f"({conf:.3f}) "
        f"[{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]"
    )

annotated = result.plot()

save_path = Path(OUTPUT_DIR) / f"prediction_{Path(IMAGE_PATH).name}"

cv2.imwrite(str(save_path), annotated)

print(f"\nSaved: {save_path}")