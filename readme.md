# ADAPT — Emotion-Aware Multimodal Negotiation Assistant

> **Read the room. Win the deal.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

ADAPT (formerly **MultiModal-Negotiator**) is a real-time negotiation assistant that fuses
**visual, textual, and temporal cues** from a counterparty to adapt its strategy turn-by-turn.
Instead of a fixed rules bot, it perceives *how the other person is reacting* — micro-expressions,
attention, frustration spikes — and responds with strategy-aware moves that respect a domain's
BATNA (walk-away) floor.

The same engine powers two complementary products:

| Mode | What it does | Who it's for |
|------|--------------|--------------|
| **🎯 Practice Simulator** | You negotiate against an AI counterparty driven by a trained RL policy + LLM. The AI reads *your* webcam feed and adjusts. | Sales reps, students, negotiation training |
| **📞 Live Call Co-Pilot** | ADAPT watches the **counterparty** on a Zoom / Meet / Teams call (via screen capture) and whispers real-time tactical nudges. | Anyone in a live negotiation |
| **📊 Post-Session Coaching** | Timeline of offers vs. emotional spikes with actionable takeaways. | Both modes |

---

## Why it's different

1. **Perception-first.** Non-verbal cues — face landmarks, head pose / gaze, 7-class facial affect,
   temporal smoothing — are treated as a first-class signal, not an afterthought.
2. **Strategy-aware.** Every move comes from a PPO policy bounded by a **domain profile**
   (target price, BATNA floor, concession step, tone policy) — the bot can *read* emotion but
   it can never breach the walk-away limit.
3. **Uncertainty-aware fusion.** When the camera is unreliable (dim light, look-away, Privacy
   Mode), fusion weight smoothly shifts to text instead of hallucinating emotion.
4. **Domain-agnostic core.** Swap a JSON profile to move from *Sales Training* → *Marketplace
   Bargaining* → *B2B Procurement* without touching the pipeline.

---

## Architecture

```mermaid
flowchart LR
    A[Webcam / Screen Capture] --> B[CLAHE + Face Crop]
    B --> C[MediaPipe FaceLandmarker<br/>478 landmarks · head pose · 52 blendshapes]
    B --> D[ViT Face-Expression<br/>7-class affect]
    C --> E[Temporal Smoothing +<br/>Visual Confidence]
    D --> E
    T[Chat / Speech Text] --> G[Text Sentiment + Intent]
    G --> F[Uncertainty-Aware Fusion]
    E --> F
    F --> H[Event-Aligned Affect Delta<br/>pre/post-offer shift]
    H --> I[RL Strategy + Domain Profile<br/>BATNA guardrails]
    I --> J[LLM Response /<br/>Co-Pilot Nudge]
    J --> K[Streamlit UI<br/>+ Post-Session Timeline]
```

**Pipeline stages**

1. **Algorithmic CV** — OpenCV CLAHE lighting normalization, face bounding-box crop with padding,
   3D head-pose estimation (yaw/pitch/roll), Laplacian + luminance quality scoring.
2. **Deep-learning CV** — MediaPipe Tasks `FaceLandmarker` (landmarks, blendshapes, transformation
   matrix) + a pretrained ViT facial-expression classifier running on the **cropped** face only.
3. **Temporal layer** — sliding-window / EMA smoothing to remove single-frame jitter; a rolling
   `confidence` score combining face detection, lighting quality, and attention.
4. **Fusion** — `w_vis = 0.65 · clamp(confidence)`; falls to text-only at `confidence < 0.25` or
   when Privacy Mode is on. Returns `active_modality` so the UI can show *why*.
5. **Event alignment** — compares affect *before vs. after* the assistant's last offer; flags
   `frustration_spike` on firm moves, feeding empathy / soft-concession hints (within BATNA).
6. **Strategy** — 24-dimensional PPO observation → action (0–6) → LLM phrasing bounded by the
   active domain profile. Every move carries a plain-English `decision_rationale`.

---

## Tech stack

| Layer | Tools |
|-------|-------|
| Vision | OpenCV, MediaPipe Tasks, `trpakov/vit-face-expression` (ViT), PyTorch |
| Language | `google-genai` (configurable via `GEMINI_MODEL`, default `gemini-3.5-flash-lite`), rule-based fallback when offline |
| Strategy | PPO policy (`phase2_brain.zip`) on a 24-dim observation vector |
| UI | Streamlit, `streamlit-webrtc`, Plotly |
| Capture | Webcam (WebRTC) or `mss` screen-region capture |
| Testing | `pytest` |

---

## Project structure

```
MultiModal-Negotiator/
├── app.py                     # Streamlit entry point (thin UI)
├── AGENTS.md                  # Antigravity IDE workspace rules
├── requirements.txt
├── phase2_brain.zip           # Trained PPO policy (do not modify)
├── best_model.zip             # Earlier policy checkpoint
├── data/
│   └── craigslist_bargains_train.csv
├── models/
│   └── face_landmarker.task   # Auto-downloaded on first run
├── perception/
│   ├── preprocess.py          # CLAHE, face crop, quality metrics, smoothing
│   ├── vision_pipeline.py     # MediaPipe + ViT + HUD overlay + FPS
│   ├── screen_capture.py      # Live-call screen region capture (mss)
│   └── test_cam.py            # Standalone webcam / --headless check
├── core/
│   ├── constants.py
│   ├── profiles.json          # Pluggable domain profiles
│   ├── nlg.py                 # Intent, price parsing, LLM phrasing
│   ├── scraper.py
│   ├── strategy.py            # RLNegotiationAgent + rationale
│   ├── fusion.py              # Uncertainty-aware fusion + event delta
│   └── copilot.py             # MeetingCoPilot nudge engine
├── benchmarks/
│   └── run_eval.py            # FPS, lighting, ablation study
└── tests/
    ├── test_core_strategy.py
    ├── test_perception.py
    ├── test_fusion.py
    └── test_copilot.py
```

---

## Getting started

### Prerequisites
- Python **3.10+**
- A webcam (for Practice mode) or any video call app (for Co-Pilot mode)
- *(Optional)* a Gemini API key — the app degrades gracefully to a rule-based NLG fallback without one

### Install

```bash
# clone
git clone https://github.com/danish1725/MultiModal-Negotiator.git
cd MultiModal-Negotiator

# create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

> First run will auto-download `models/face_landmarker.task` from Google MediaPipe storage.

### Environment variables

Create a `.env` file in the repo root:

```env
GEMINI_API_KEY=your_key_here            # optional; enables richer LLM phrasing
GEMINI_MODEL=gemini-3.5-flash-lite      # optional; override Gemini model without editing code
```

### Run

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

---

## Using ADAPT

### Tab 1 — 🎯 Practice Simulator
1. Pick a **Domain Profile** in the sidebar (or set a manual target price / listing URL).
2. Click **Start Session** to open the webcam feed.
3. Negotiate in the chat. The AI counterparty reads your face + text and adapts.
4. Each assistant turn shows a **"Why this move?"** badge — active modality, chosen action,
   and an event note if a frustration spike was detected.

### Tab 2 — 📞 Live Call Co-Pilot *(Stage 4.5)*
1. Choose a **source**: *Screen Region* (Zoom / Meet / Teams) or *Live Webcam (self-test)*.
2. Select a preset region (left/right half) and click **Start Capture**.
3. As the call progresses, press the **1-click meeting moment** buttons
   (`💰 Pitched Price`, `📋 Explained Terms`, `🚧 Objection Raised`, `🤝 Asking to Close`)
   to anchor affect changes to specific topics.
4. Read the **Tactical Nudge Cards** — prioritized, rate-limited advice such as
   *"Tension rising — soften price push"* or *"Positive buy-signal — move to close."*
5. Tap **💬 Suggest What to Say Next** for an on-demand LLM coaching line.

### Tab 3 — 📊 Post-Session Coaching
- Dual-axis Plotly timeline: **offer trajectory vs. affect** across turns
- Annotated markers on `frustration_spike` / `bluff` turns
- Session scorecard: deal status, final price vs. target/BATNA, total concessions,
  average visual confidence, and a **Generate AI Coaching Recap** button

### 🔒 Privacy Mode
A single toggle disables vision processing entirely (`w_vis = 0.0`) and switches to a
text-only strategy. The UI shows a clear **Privacy Mode (Text-Only)** badge so the user
always knows whether the camera is being used.

---

## Domain profiles

Defined in `core/profiles.json`:

| Profile | Percep. focus | Objective | Human role |
|---------|---------------|-----------|------------|
| `sales_training` | Vision + audio | Maximize training feedback & rep confidence | Learner |
| `ecommerce_marketplace` | Text + item visuals | Maximize transaction speed & margin | Automated |
| `b2b_procurement` | Multimodal | Optimize multi-issue trade-offs | Human-in-the-loop |

Each profile specifies: role framing, default listing / target price, **BATNA floor ratio**,
concession scale, tone policy, and coaching hints. The core pipeline is unchanged — only the
utility function and constraints move.

---

## Testing

```bash
pytest tests/
```

Test suites cover:
- **`test_core_strategy.py`** — policy loads, actions are valid (0–6), offers never breach BATNA, clean deal close
- **`test_perception.py`** — CLAHE, PIL cropping, head-pose parsing, temporal smoothing, zero-face fallback
- **`test_fusion.py`** — privacy mode zeroes vision weight, confidence scaling, frustration-spike detection
- **`test_copilot.py`** — all 4 nudge triggers, low-confidence suppression, topic-marker logging

Standalone webcam sanity check:

```bash
python perception/test_cam.py            # live webcam
python perception/test_cam.py --headless # CI / no camera
```

---

## Evaluation

`benchmarks/run_eval.py` produces the viva-ready evidence for the CV rubric:

- **Throughput** — rolling FPS and per-frame latency (ms)
- **Robustness** — detection stability under normal vs. dim lighting
- **Ablation** — *Text-Only baseline* vs. *Vision-Fused ADAPT* across ~20–30 simulated turns
  (deal closure rate, average utility, walk-away rate)

---

## Privacy & ethics

ADAPT is built around the assumption that facial data is **sensitive by default**:

- **Zero video retention** — frames are processed in-memory and never written to disk
- **On-device perception** — MediaPipe and the ViT classifier run locally
- **Explicit opt-in** — the camera is off until the user clicks *Start*
- **One-click Privacy Mode** — instant fallback to text-only strategy
- **No emotion labels stored** — only aggregated affect vectors in a session that the user can clear

The project is intended for **training and co-piloting**, not covert surveillance.

---

## Roadmap

- [x] **Stage 1** — Modular `core/`, domain profiles, `google-genai` migration, bug fixes
- [x] **Stage 2** — `perception/` pipeline: CLAHE, MediaPipe FaceLandmarker, ViT affect, temporal smoothing, HUD
- [x] **Stage 3** — `core/fusion.py`: uncertainty-aware fusion, event-aligned affect delta, incongruence score
- [x] **Stage 4** — Streamlit UI: two-tab workspace, live telemetry, post-session coaching timeline
- [ ] **Stage 4.5** — 📞 Live Call Co-Pilot (screen capture via `mss`, `MeetingCoPilot`, nudge cards)
- [ ] **Stage 5** — `benchmarks/run_eval.py` — FPS, lighting robustness, ablation table

> Update the checkboxes as stages are merged to `main`.

---

## Team

| Member | Role | Ownership |
|--------|------|-----------|
| **Muhammad Danish** | Computer Vision Lead | `perception/` — capture, MediaPipe, affect, HUD |
| **Mahnoor Ashraf** | AI Strategy & Logic Lead | `core/` — state tracking, RL policy, fusion, NLG |
| **Ayesha Abdullah** | Frontend & Integration | `app.py` — UI, WebRTC, dashboards, packaging |

---

## Acknowledgements

- [MediaPipe](https://developers.google.com/mediapipe) — Face Landmarker
- [trpakov/vit-face-expression](https://huggingface.co/trpakov/vit-face-expression) — facial expression ViT
- [Google Gemini](https://ai.google.dev/) — LLM phrasing via `google-genai`
- CraigslistBargains dataset — negotiation dialogue pretraining
- Streamlit, PyTorch, OpenCV communities

---

## License

Released under the **MIT License**. Add a `LICENSE` file at the repo root if one is not present.
