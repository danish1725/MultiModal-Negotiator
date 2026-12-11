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