import cv2
import os

# =========================
# CONFIG
# =========================

video_path = "/data/WORKSPACE_PIYUSH/manufacturing/video_dataset/DATASET/videoplayback-1.mp4"
output_folder = "videoplayback"

threshold = 30       # Higher = fewer similar frames
min_frame_gap = 15   # Minimum gap between saved frames
crop_bottom = 20    # Pixels to cut from bottom

# =========================
# CREATE OUTPUT FOLDER
# =========================

os.makedirs(output_folder, exist_ok=True)

# =========================
# OPEN VIDEO
# =========================

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()

prev_gray = None

frame_count = 0
saved_count = 0
last_saved_frame = -min_frame_gap

# =========================
# PROCESS VIDEO
# =========================

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Convert for comparison
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize for faster comparison
    gray = cv2.resize(gray, (320, 180))

    save_frame = False

    # First frame
    if prev_gray is None:
        save_frame = True

    else:
        # Calculate difference
        diff = cv2.absdiff(prev_gray, gray)

        # Average difference score
        score = diff.mean()

        # Save only if sufficiently different
        if score > threshold and (
            frame_count - last_saved_frame >= min_frame_gap
        ):
            save_frame = True

    # =========================
    # SAVE FRAME
    # =========================

    if save_frame:

        # Crop bottom pixels
        cropped_frame = frame[:-crop_bottom, :]

        filename = os.path.join(
            output_folder,
            f"frame_{saved_count:05d}.jpg"
        )

        cv2.imwrite(filename, cropped_frame)

        print(f"Saved: {filename}")

        saved_count += 1
        last_saved_frame = frame_count
        prev_gray = gray

    frame_count += 1

# =========================
# CLEANUP
# =========================

cap.release()

print("\nDone!")
print(f"Total frames processed: {frame_count}")
print(f"Useful frames saved: {saved_count}")