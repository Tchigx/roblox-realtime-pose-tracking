# Real-Time Body Tracking → Roblox

Real-time webcam pose tracking that drives an R15 character rig in Roblox Studio. Built as a systems-focused pipeline connecting **MediaPipe Tasks** (Python), a **FastAPI** batching relay, and a **Luau** two-bone retargeting solver.

https://github.com/user-attachments/assets/4cb2ab30-45eb-429c-9751-bd806c41d08c

---

## Architecture

```text
[Webcam] ──▶ pose_capture.py ──POST /pose──▶ relay.py (FastAPI :8080) ◀──GET /pose?since=T── PoseRetarget.server.lua
             MediaPipe Tasks +               in-memory ring buffer                           body-frame solve +
             One Euro filter                 (120 frames, ~4s)                               PreSimulation lerp
```

### Why this architecture?
Roblox's `HttpService` has **no WebSockets or raw TCP/UDP sockets**, only outbound server-side HTTP capped at **500 requests/min (~8.3 req/s)** per server. Sending 30 fps as one request per frame would immediately hit the rate limit.

- **Poll + batch:** `PoseRetarget.server.lua` polls `GET /pose?since=<last_timestamp>` every `0.12s` (~8 req/s) and receives every frame buffered since the previous poll.
- **Smooth playback:** A decoupled `RunService.PreSimulation` loop interpolates joint `Transform` CFrames toward the latest solved targets (`SMOOTHING = 0.35`), turning 8 Hz updates into smooth 60 Hz rig motion.
- **Swappable capture sources:** Because capture and Roblox only talk through the relay's JSON contract, any capture frontend (webcam, synthetic generator, or mobile browser) can drive the rig without touching Luau code.

---

## Data Contract

Every frame posted to `POST /pose` follows:

```json
{
  "t": 1756512000.123,
  "landmarks": [[x, y, z, visibility], "... 33 entries"]
}
```

- Coordinates come from MediaPipe **`pose_world_landmarks`**: metric 3D coordinates with origin at the **hip midpoint**, `+x` subject's right, `+y` **down**, `+z` away from the camera.
- Because the origin is hip-centered, walking toward or away from the camera is subtracted out by design (locomotion / root motion is intentionally out of scope).
- Luau arrays are 1-indexed, so MediaPipe landmark `N` is accessed at `lms[N + 1]`.

### Mirror Mode
`pose_capture.py` horizontally mirrors the webcam frame (`cv2.flip(frame, 1)`) before inference. MediaPipe labels left/right from the image it sees, so its `RIGHT_*` indices correspond to the user's **physical left** side. Mapping MediaPipe landmarks directly to same-named R15 joints produces natural dance-partner mirror behavior with **zero per-joint sign flips** (the only coordinate conversion is flipping `y` once in `toVec`).

---

## Retargeting Solver & Stability Engineering

Every R15 limb (left/right arm and left/right leg) is solved by the same table-driven two-bone pipeline in [roblox/PoseRetarget.server.lua](roblox/PoseRetarget.server.lua):

1. **Torso-local frame (`bodyFrame`)** — Builds an orthonormal torso basis from the shoulder and hip landmarks so limb directions are independent of how the user faces the camera.
2. **Positions → rotations (`rotationBetween`)** — Each bone hangs along `(0, -1, 0)` at rest. Minimal rotation to observed direction `b` is `axis = a × b`, `angle = acos(a · b)`, with explicit handling for parallel (`dot ≈ +1`), antiparallel (`dot ≈ -1`, overhead reach), and zero-length vectors.
3. **Plane-based roll resolution (`solveUpper`)** — A single direction vector leaves twist around the bone undefined, yet the elbow/knee hinge lives in the upper bone's frame. The three limb joints define a plane whose normal `upperDir × lowerDir` gives the hinge axis. Multiplying by `hinge` (`+1` for forward-bending elbows, `-1` for backward-bending knees) maps both onto the limb's forward-facing `+X` axis.
4. **Chaining** — The lower bone direction is transformed into the solved upper-bone frame before computing the elbow/knee bend.
5. **Joint-space `Transform`** — Writes to `joint.Transform` (compatible with both `AnimationConstraint` and `Motor6D`) inside `RunService.PreSimulation`, tracking smoothed CFrames locally so an `Animator` cannot reset interpolation between frames.

### Stability issues solved along the way
- **Straight-limb cross-product noise:** When a limb is nearly straight, `|upper × lower| = sin(θ) ≈ 0` and the normal direction is pure noise. Solved by smoothly blending roll correction between `BEND_LOW = 0.25` and `BEND_HIGH = 0.50`.
- **Overhead 180°/360° twists:** Storing a hinge axis in body space eventually aligns it with a rotating bone, collapsing the projection. Solved via **parallel transport**: carry the full previous upper-bone `CFrame` forward by the minimal rotation from the old bone direction to the new one, then apply bounded roll correction (`rollToward`).
- **Glitch recovery:** Pure frame memory preserves bad roll after a tracking glitch. Added `ROLL_DECAY = 0.08` (gradually bleeding roll back toward neutral when straight) plus resetting `lastFrame = REST_FRAME` whenever visibility drops below `MIN_VISIBILITY = 0.35`.
- **`NaN` limb vanishing & inverted leg yaw:** Guarded coincident landmarks (`Magnitude < 1e-4`) so `.Unit` can never inject `NaN` into `Lerp`, and aligned knee hinge normals via `raw.Unit * hinge` instead of flipping the leg rest frame backwards.

### Capture-Side Filtering (One Euro Filter)
[pose_capture.py](pose_capture.py) runs a vectorized NumPy **One Euro filter** over all 33 world landmarks. Its low-pass cutoff scales with landmark velocity — heavy smoothing when holding still (`MIN_CUTOFF = 0.6`), fast response during quick motion (`BETA = 0.4`). Press **`f`** in the preview window to toggle filtering live.

---

## Project Structure

| File | Purpose |
|---|---|
| [pose_capture.py](pose_capture.py) | Webcam capture → MediaPipe PoseLandmarker (Tasks API) → One Euro filter → async background POST queue (drops stale frames instead of buffering lag). |
| [relay.py](relay.py) | FastAPI relay (`POST /pose`, `GET /pose?since=T`, `GET /health`). Includes `--fake` synthetic pose mode for testing Roblox without a camera. |
| [roblox/PoseRetarget.server.lua](roblox/PoseRetarget.server.lua) | Table-driven Luau retargeting solver for all 4 R15 limb chains. |
| [pose_smoke_test.py](pose_smoke_test.py) | Minimal webcam + MediaPipe skeleton sanity check. |
| [requirements.txt](requirements.txt) | Python dependencies. |

---

## Quickstart (Windows / PowerShell + Roblox Studio)

### 1. Python setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

Download the MediaPipe Pose Landmarker model (`pose_landmarker_full.task`) into the project root:
```powershell
curl.exe -L -o pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
```

### 2. Roblox Studio setup
1. Create an R15 rig: **Avatar → Rig Builder → R15 → Block Rig** and name it **`Rig`** in `Workspace`.
2. Add a `Script` in `ServerScriptService` and paste in [roblox/PoseRetarget.server.lua](roblox/PoseRetarget.server.lua).
3. Enable HTTP requests: **Home → Game Settings → Security → Allow HTTP Requests = ON**.

### 3. Run the pipeline
**Terminal 1 — Relay server:**
```powershell
.\venv\Scripts\Activate.ps1
python relay.py
```

**Terminal 2 — Webcam capture:**
```powershell
.\venv\Scripts\Activate.ps1
python pose_capture.py
```
- Press **`f`** to toggle One Euro filtering on/off.
- Press **`q`** to quit.

**Roblox Studio:**
- Press **`F8` (Run)** — *not* `F5` (Play). `Transform` updates run on the server and are rendered directly in Run mode.

> **Testing without a webcam:** Run `python relay.py --fake` instead of Terminals 1 & 2, then press `F8` in Studio. The rig stands upright while its right wrist traces a circle. Check health anytime with `curl.exe http://localhost:8080/health`.

---

## Known Limitations & Future Work

- **Monocular depth:** Single-camera MediaPipe infers `z` rather than measuring it; pure camera-axis motion (e.g. straight-leg forward kicks) is attenuated. Positioning the camera 30–45° off-axis or using stereo/ARKit depth removes this limit.
- **No wrist/head roll:** Without a child bone to form a plane, terminal segment twist isn't observable from body-only landmarks.
- **Latency (~150–400 ms):** Driven by the 8 Hz HTTP poll interval plus One Euro and `PreSimulation` smoothing.
- **Server-only `Transform` (v1):** `Transform` does not replicate automatically from server to clients; extending this to live multiplayer would broadcast landmarks/targets over an `UnreliableRemoteEvent` and run `PreSimulation` on each client.
- **Next features:** Torso (`Waist`/`Root`) and `Neck` orientation, client replication, and a browser-based mobile capture page posting to the same `/pose` contract.
