# ADAPT Assistant — Workspace Rules

## Protected Assets (NEVER Modify or Delete)
- `.env`, `.venv/`, `data/craigslist_bargains_train.csv`, `train_rl.py`, `best_model.zip`, `phase2_brain.zip`.
- NEVER change the 24-dimensional observation vector structure expected by `phase2_brain.zip` (`RLNegotiationAgent._get_observation`).

## Architecture & Coding Standards
- Target Python environment: local `.venv` on Windows.
- Keep `app.py` thin (UI + Streamlit wiring only). Put business logic in `core/` and computer vision in `perception/`.
- Use `google-genai` (`from google import genai`) instead of the deprecated `google-generativeai` package.
- Always pass `PIL.Image` crops (never full uncropped NumPy frames) to `trpakov/vit-face-expression`.
- Use `mediapipe.tasks.vision.FaceLandmarker` (Tasks API), not deprecated `mp.solutions`.
- Never swallow exceptions silently with bare `except Exception: pass`; log errors cleanly.

## Execution Protocol
1. Always inspect existing files and present a concise implementation plan before editing code.
2. Make small, modular edits per stage.
3. End every stage by running an automated verification command in the terminal and reporting the exact output.

## Performance Notes
- **Decoupled Multi-Stage Vision Rates**: Keep the live video callback (`process_stream_frame_fast` + `queued_video_frames_callback`) minimal and non-blocking (`~1–3 ms`, `~24 FPS` display/capture), while MediaPipe `RunningMode.VIDEO` runs asynchronously in `ADAPT-MP-Worker` at `10–15 Hz` (`320px` LAB CLAHE), ViT facial expression inference runs in `ADAPT-ViT-Worker` at `~2.5 Hz` (`TemporalEmotionSmoother(window_seconds=5.0, alpha=0.35)`), Tab 2 `CoPilotCaptureRunner` paces at `10 FPS`, and Tab 1 telemetry refreshes at `1 Hz` (with Tab 2 fragment polling disabled when idle). Both worker queues must preserve `queue.Queue(maxsize=1)` drop-stale behavior.
- **`LITE_UI` (`0` default, `1` for integrated-GPU laptops)**: Setting `LITE_UI=1` in `.env` strips `backdrop-filter: blur(...)`, fixed fluted gradients, and CSS animations/transitions in `ui/theme.py`, rendering flat semi-opaque cards while keeping the Navy (`#14213D`), Cream (`#F4EDE0`), and Coral (`#FF6B5B`) palette intact.
- **`LOCAL_CAPTURE` (`0` default, `1` for same-machine direct OpenCV)**: Setting `LOCAL_CAPTURE=1` bypasses `streamlit-webrtc` / `aiortc` VP8 encode-decode and captures directly via `cv2.VideoCapture(0, cv2.CAP_DSHOW)` in `LocalCameraStreamRunner` with an `~8 Hz` downscaled fragment preview. Keep the `streamlit-webrtc` path working when `LOCAL_CAPTURE=0`.
- **Remote Colab GPU ViT Offload (`VIT_*` env vars)**: `VIT_ENDPOINT_URL`, `VIT_REQUEST_TIMEOUT` (`1.8s`), `VIT_MIN_INTERVAL_SEC` (`0.40s`), and `VIT_MAX_CONSECUTIVE_FAILURES` (`3`). When `VIT_ENDPOINT_URL` is set, skip local PyTorch ViT loading, reuse `requests.Session()`, send in-memory `224x224` JPEG crops, and clamp `VisionTelemetry.confidence = 0.0` whenever the remote endpoint is offline.
