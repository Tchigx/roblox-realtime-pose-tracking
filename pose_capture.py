"""
Pose capture -> relay, with One Euro filtering.

Runs MediaPipe on the webcam, smooths the landmarks, and POSTs them to the
relay server.

Setup:
    pip install mediapipe opencv-python requests numpy

Run:
    1. python relay.py          (in one window, NO --fake)
    2. python pose_capture.py   (in another)
    3. Press Run (F8) in Roblox Studio

Press q to quit. Press f to toggle filtering on and off so you can see what
it is doing.
"""

import math
from pathlib import Path
import queue
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = str(Path(__file__).resolve().parent / "pose_landmarker_full.task")
RELAY_URL = "http://localhost:8080/pose"

# --- Filter tuning -----------------------------------------------------------
# MIN_CUTOFF: lower = smoother when you hold still, but more lag. Start here.
# BETA:       higher = less smoothing during fast motion, so quick moves stay
#             responsive. Tune this second, and only after MIN_CUTOFF feels
#             right at rest.
MIN_CUTOFF = 0.6
BETA = 0.4

# MediaPipe's depth is inferred from a single camera and is far noisier than
# x and y. Scaling it down trades forward/back range for stability. 1.0 keeps
# it raw; try 0.6 if depth noise is still driving limbs around.
Z_SCALE = 1

CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


class OneEuroFilter:
    """Adaptive low-pass filter, vectorised over the whole landmark array.

    The cutoff frequency rises with the observed speed of a value: slow or
    still values get heavy smoothing (killing jitter), fast ones get light
    smoothing (avoiding lag). That trade-off is the entire point -- a fixed
    low-pass filter has to pick one or the other.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x

        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        self.t_prev = t

        # Filter the derivative first -- the raw derivative of a noisy signal
        # is even noisier, and it is what drives the adaptive cutoff.
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        # Faster movement -> higher cutoff -> less smoothing.
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)

        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


send_queue: queue.Queue = queue.Queue(maxsize=2)
stop_event = threading.Event()


def sender():
    session = requests.Session()
    while not stop_event.is_set():
        try:
            payload = send_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            session.post(RELAY_URL, json=payload, timeout=0.5)
        except requests.RequestException as exc:
            print(f"relay unreachable: {exc}")
            time.sleep(0.5)


options = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)

threading.Thread(target=sender, daemon=True).start()

pose_filter = OneEuroFilter(MIN_CUTOFF, BETA)
filtering = True

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    stop_event.set()
    raise RuntimeError("Could not open webcam (index 0). Close other apps using the camera and retry.")

start_mono = time.monotonic()
last_ts_ms = -1
sent = 0
dropped = 0

with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            if cv2.waitKey(5) & 0xFF == ord("q"):
                break
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now = time.time()
        # MediaPipe VIDEO mode requires strictly increasing integer ms timestamps;
        # monotonic clock + max() prevents duplicate-ms or clock-jump crashes.
        ts_ms = max(last_ts_ms + 1, int((time.monotonic() - start_mono) * 1000))
        last_ts_ms = ts_ms
        result = landmarker.detect_for_video(mp_image, ts_ms)

        if result.pose_landmarks:
            lms = result.pose_landmarks[0]
            h, w = frame.shape[:2]
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
            for a, b in CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
            for x, y in pts:
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

            world = result.pose_world_landmarks[0]
            arr = np.array([[lm.x, lm.y, lm.z] for lm in world], dtype=np.float64)
            arr[:, 2] *= Z_SCALE

            if filtering:
                arr = pose_filter(arr, now)

            vis = [lm.visibility for lm in world]
            payload = {
                "t": now,
                "landmarks": [
                    [round(float(arr[i, 0]), 4), round(float(arr[i, 1]), 4),
                     round(float(arr[i, 2]), 4), round(vis[i], 3)]
                    for i in range(len(world))
                ],
            }
            try:
                send_queue.put_nowait(payload)
                sent += 1
            except queue.Full:
                dropped += 1

        label = "filter ON" if filtering else "filter OFF"
        cv2.putText(frame, f"{label}   sent {sent}  dropped {dropped}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Pose capture - q quit, f toggle filter", frame)

        key = cv2.waitKey(5) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            filtering = not filtering

stop_event.set()
cap.release()
cv2.destroyAllWindows()