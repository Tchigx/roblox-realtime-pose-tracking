"""
Step 0 smoke test: confirm MediaPipe + webcam work.

Setup:
    pip install mediapipe opencv-python
    curl -O https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task

Run:
    python pose_smoke_test.py     (press q to quit)
"""

import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "pose_landmarker_lite.task"

# Pairs of landmark indices to connect when drawing. Torso + limbs only,
# skipping the face landmarks (0-10) since they just clutter the preview.
CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),          # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # arms
    (23, 25), (25, 27), (24, 26), (26, 28),          # legs
]

options = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)

cap = cv2.VideoCapture(0)
start = time.time()

with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            print("Empty camera frame, skipping.")
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break
            continue

        # Mirror the preview so it reads like a mirror. This flips the sign of
        # x in the world landmarks too -- pick one convention and stick to it.
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs a monotonically increasing timestamp in milliseconds.
        timestamp_ms = int((time.time() - start) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_landmarks:
            # Image-space landmarks: normalized 0-1, good for drawing.
            lms = result.pose_landmarks[0]
            h, w = frame.shape[:2]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]

            for a, b in CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
            for x, y in pts:
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            # World landmarks: metres, origin at the hip midpoint. THIS is what
            # you retarget from later. Walk toward and away from the camera and
            # watch how differently the two sets behave.
            world = result.pose_world_landmarks[0]
            rw = world[16]  # right wrist
            cv2.putText(
                frame,
                f"right wrist (m): {rw.x:+.2f} {rw.y:+.2f} {rw.z:+.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.imshow("Pose smoke test - press q to quit", frame)
        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()