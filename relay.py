"""
Pose relay server.

Sits between the pose capture source and Roblox. Capture POSTs frames in,
Roblox polls them out. Keeps a short in-memory buffer; nothing is persisted.

Setup:
    pip install fastapi uvicorn

Run (real mode -- waits for a capture source to POST):
    python relay.py

Run (fake mode -- generates a synthetic waving skeleton, no camera needed):
    python relay.py --fake

Endpoints:
    POST /pose          body: {"t": <float secs>, "landmarks": [[x,y,z,vis], ...]}
    GET  /pose?since=T  returns every buffered frame with t > T
    GET  /health        quick check that the server is up
"""

import argparse
import math
import threading
import time
from collections import deque

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# How many frames to keep. At 30fps this is ~4 seconds of history, which is
# plenty -- Roblox polls far more often than that.
BUFFER_SIZE = 120

app = FastAPI()
frames = deque(maxlen=BUFFER_SIZE)
lock = threading.Lock()


class Frame(BaseModel):
    t: float
    landmarks: list[list[float]]


@app.get("/health")
def health():
    with lock:
        return {"ok": True, "buffered": len(frames), "now": time.time()}


@app.post("/pose")
def post_pose(frame: Frame):
    with lock:
        frames.append({"t": frame.t, "landmarks": frame.landmarks})
    return {"ok": True}


@app.get("/pose")
def get_pose(since: float = 0.0):
    """Return every frame newer than `since`, oldest first.

    Roblox passes back the timestamp of the last frame it saw, so each poll
    returns only what it has not already consumed. Batching this way is what
    lets ~8 polls/sec carry a 30fps stream.
    """
    with lock:
        out = [f for f in frames if f["t"] > since]
    return {"frames": out, "server_time": time.time()}


def fake_source():
    """Generate a synthetic skeleton so the Roblox side can be tested alone.

    Landmark 16 (right wrist) traces a circle; everything else sits still in a
    rough T-pose. If Roblox shows one point moving in a circle, the transport
    layer works and you never have to think about it again.
    """
    while True:
        now = time.time()
        # Unspecified landmarks default to visibility 0.0 so the solver's
        # visibility gate skips them instead of treating (0, 0, 0) as real.
        lm = [[0.0, 0.0, 0.0, 0.0] for _ in range(33)]

        # A standing pose in metres, hip-midpoint origin -- same convention as
        # pose_world_landmarks (+y is down).
        lm[11] = [-0.18, -0.55, 0.0, 1.0]   # left shoulder
        lm[12] = [0.18, -0.55, 0.0, 1.0]    # right shoulder
        lm[13] = [-0.22, -0.25, 0.0, 1.0]   # left elbow (hanging down)
        lm[15] = [-0.22, 0.05, 0.0, 1.0]    # left wrist
        lm[23] = [-0.12, 0.0, 0.0, 1.0]     # left hip
        lm[24] = [0.12, 0.0, 0.0, 1.0]      # right hip
        lm[25] = [-0.12, 0.42, 0.0, 1.0]    # left knee
        lm[27] = [-0.12, 0.84, 0.0, 1.0]    # left ankle
        lm[26] = [0.12, 0.42, 0.0, 1.0]     # right knee
        lm[28] = [0.12, 0.84, 0.0, 1.0]     # right ankle

        angle = now * 2.0
        lm[14] = [0.45, -0.40, 0.0, 1.0]                                  # right elbow
        lm[16] = [0.45 + 0.25 * math.cos(angle),                          # right wrist
                  -0.40 + 0.25 * math.sin(angle),
                  0.0, 1.0]

        with lock:
            frames.append({"t": now, "landmarks": lm})

        time.sleep(1 / 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true",
                        help="generate synthetic pose data instead of waiting for a capture source")
    args = parser.parse_args()

    if args.fake:
        threading.Thread(target=fake_source, daemon=True).start()
        print("Fake source running -- right wrist (landmark 16) traces a circle.")

    # host=0.0.0.0 so your phone can reach it later on the same wifi.
    uvicorn.run(app, host="0.0.0.0", port=8080)
