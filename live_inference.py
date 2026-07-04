from ultralytics import YOLO
from pathlib import Path
import cv2
import time

# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/video_dataset/DATASET/videoplayback-2.mp4"

VIDEO_PATH = "/data/WORKSPACE_PIYUSH/manufacturing/video_dataset/DATASET/cropped.mp4"

OUTPUT_DIR = "/data/WORKSPACE_PIYUSH/manufacturing"

BASE_CONFIDENCE = 0.10
NMS_IOU = 0.45

# ============================================================
# CLASS NAMES
# ============================================================

CLASS_MAP = {
    0: "helmet",
    1: "person",
    2: "gloves",
    3: "without_gloves",
    4: "without_helmet",
    5: "mobile",
    6: "shoes"
}

# ============================================================
# CLASS-WISE THRESHOLDS
# ============================================================

CLASS_THRESHOLDS = {
    0: 0.25,  # helmet
    1: 0.25,  # person
    2: 0.30,  # gloves
    3: 0.20,  # without_gloves
    4: 0.20,  # without_helmet
    5: 0.10,  # mobile
    6: 0.20   # shoes
}

# ============================================================
# SETUP
# ============================================================

Path(OUTPUT_DIR).mkdir(
    parents=True,
    exist_ok=True
)

output_video_path = (
    Path(OUTPUT_DIR)
    / f"inference_{Path(VIDEO_PATH).stem}.mp4"
)

print("\n===================================")
print("LOADING MODEL")
print("===================================\n")

model = YOLO(MODEL_PATH)

# ============================================================
# OPEN VIDEO
# ============================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise ValueError(
        f"Cannot open video:\n{VIDEO_PATH}"
    )

video_fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

print(f"Video FPS     : {video_fps}")
print(f"Resolution    : {width} x {height}")
print(f"Total Frames  : {total_frames}")

# ============================================================
# VIDEO WRITER
# ============================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(output_video_path),
    fourcc,
    video_fps,
    (width, height)
)

# ============================================================
# COLORS
# ============================================================

GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)

# ============================================================
# STATS
# ============================================================

frame_count = 0
total_inference_time = 0.0

# ============================================================
# WINDOW
# ============================================================

cv2.namedWindow(
    "YOLO PPE Detection",
    cv2.WINDOW_NORMAL
)

# ============================================================
# INFERENCE LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    start_time = time.perf_counter()

    results = model.predict(
        source=frame,
        conf=BASE_CONFIDENCE,
        iou=NMS_IOU,
        verbose=False
    )

    end_time = time.perf_counter()

    inference_time = end_time - start_time

    total_inference_time += inference_time

    inference_ms = inference_time * 1000

    fps_current = (
        1.0 / inference_time
        if inference_time > 0
        else 0
    )

    avg_fps = (
        frame_count / total_inference_time
        if total_inference_time > 0
        else 0
    )

    result = results[0]

    annotated_frame = frame.copy()

    # ========================================================
    # DRAW DETECTIONS
    # ========================================================

    for box in result.boxes:

        cls_id = int(box.cls[0])
        conf = float(box.conf[0])

        required_conf = CLASS_THRESHOLDS.get(
            cls_id,
            0.25
        )

        if conf < required_conf:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        class_name = CLASS_MAP.get(
            cls_id,
            str(cls_id)
        )

        # ----------------------------------------------------
        # COLOR
        # ----------------------------------------------------

        if class_name in [
            "without_gloves",
            "without_helmet"
        ]:
            color = RED

        elif class_name == "mobile":
            color = BLUE

        else:
            color = GREEN

        # ----------------------------------------------------
        # BOX
        # ----------------------------------------------------

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = f"{class_name} {conf:.2f}"

        (tw, th), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )

        cv2.rectangle(
            annotated_frame,
            (x1, y1 - th - 10),
            (x1 + tw, y1),
            color,
            -1
        )

        cv2.putText(
            annotated_frame,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    # ========================================================
    # PERFORMANCE OVERLAY
    # ========================================================

    cv2.putText(
        annotated_frame,
        f"Inference: {inference_ms:.1f} ms",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        YELLOW,
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps_current:.1f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        YELLOW,
        2
    )

    cv2.putText(
        annotated_frame,
        f"Avg FPS: {avg_fps:.1f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        YELLOW,
        2
    )

    # ========================================================
    # SAVE FRAME
    # ========================================================

    out.write(annotated_frame)

    # ========================================================
    # LIVE DISPLAY
    # ========================================================

    cv2.imshow(
        "YOLO PPE Detection",
        annotated_frame
    )

    # Press Q to quit
    key = cv2.waitKey(1)

    if key & 0xFF == ord('q'):
        print("\nStopping inference...")
        break

# ============================================================
# CLEANUP
# ============================================================

cap.release()
out.release()
cv2.destroyAllWindows()

# ============================================================
# SUMMARY
# ============================================================

average_inference_ms = (
    total_inference_time / frame_count
) * 1000

average_fps = (
    frame_count / total_inference_time
)

print("\n====================================")
print("INFERENCE SUMMARY")
print("====================================")

print(f"Frames Processed : {frame_count}")
print(f"Average FPS      : {average_fps:.2f}")
print(f"Average Latency  : {average_inference_ms:.2f} ms/frame")

print("\nOutput Video:")
print(output_video_path)

print("====================================")