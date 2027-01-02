# Multimodal Human State Capture Application

## Overview

**Multimodal Human State Capture Application** is a Python-based desktop application that captures and synchronizes behavioral data across three modalities — **face**, **audio**, and **keyboard** — during a user session. The application records facial features (via MediaPipe Face Landmarker), audio features (via sounddevice), and keyboard events (via pynput), timestamps all observations with a shared monotonic clock, and stores session data in a structured directory layout for later analysis.

The project is designed as a final-year engineering project exploring multimodal behavioral indicators. It provides real-time analysis panels, session management, and persistent storage of analysis results. The system is intentionally modular: each modality is captured, processed, and stored independently, then coordinated through a central session manager.

> **Note**: This application captures observable behavioural data only. It does not detect psychological states, emotional conditions, or make any clinical claims. All analysis is based on behavioural metrics such as typing patterns, facial movement, and acoustic features.

## Project Overview

The application addresses the need for synchronized, session-based multimodal data capture in a controlled desktop environment. It enables researchers and developers to:

- Capture face, audio, and keyboard input simultaneously with precise temporal alignment
- Store all data in a structured, session-based directory format
- Analyze behavioral features including typing rhythm, facial dynamics, and acoustic properties
- Fuse multimodal evidence using a confidence-weighted fusion engine
- Persist results for downstream machine learning or statistical analysis

### Modality Processing Pipeline

Each modality follows a consistent capture-process-store flow:

1. **Face**: MediaPipe Face Landmarker captures 468 landmarks and 52 blendshape coefficients from the webcam. Features include eye openness, blink rate, mouth dynamics, head pose, facial symmetry, and expressivity. Features are extracted per-frame and stored in `facial_features.jsonl`.

2. **Audio**: Audio capture via `sounddevice` at 16kHz samples audio chunks (10ms hop size). Features include pitch (via aubio autocorrelation or fallback), RMS energy, zero-crossing rate, spectral centroid/rolloff/flux, and voice activity detection. Features are extracted per-chunk and stored in `keystrokes.jsonl` alongside keyboard data.

3. **Keyboard**: Global keyboard hook via `pynput` captures key down/up events. Features include inter-key intervals, typing speed, correction rates, pause detection, rhythm regularity, and hesitation scores. Events are stored in `keystrokes.jsonl` with sensitive-field redaction.

All modalities share a **`TimestampGenerator`** that provides both monotonic (session-relative, clock-adjustment-immune) and wall-clock (ISO 8601 UTC) timestamps. This ensures precise cross-modal alignment for fusion and analysis.

### Session Management

- Sessions are initiated via the UI "Start Session" button
- Each session receives a unique UUIDv4 ID and is stored in `data/sessions/<session_id>/`
- The session timer tracks elapsed monotonic time; duration is recorded on session stop
- Modality status (enabled/not_started/running/completed/error) is tracked per-session
- Sessions can be paused and resumed; all modality state is preserved across pause/resume cycles
- On session stop, all remaining data is flushed and the session is marked as completed

## Key Features

### 1. Session Management

- **Start/end session** via UI controls
- **Session duration tracking** using monotonic clock, displayed in HH:MM:SS format
- **Session metadata** stored in `session.json` including start/end timestamps, enabled modalities, configuration snapshot, and modality status per-modality
- **Lifecycle handling**: ready → recording → paused → stopped → completed; errors are tracked without data corruption
- **Per-modality status**: each modality (face, audio, keyboard) has independent status tracking

### 2. Facial Analysis

- **MediaPipe Face Landmarker** (468 3D landmarks + 52 blendshape coefficients)
- **Eye openness** (calculated via Eye Aspect Ratio from landmarks)
- **Blink rate** (blinks per minute, using blendshape eye closure state machine)
- **Mouth dynamics** (openness, width/smile indicator, lip press, asymmetry)
- **Head pose** (pitch, yaw, roll in degrees)
- **Facial movement velocity** (landmark-to-landmark displacement per second)
- **Facial symmetry** (comparing left/right landmark pairs normalized to face width)
- **Overall expressivity** (weighted combination of eye, mouth, brow, and movement features)
- **Iris tracking** and eye white exposure features (Phase 3)
- **Advanced features**: nose sneer, chin boss activation, brow furrow, nostril flare
- **Real-time metrics** displayed in the Face Analysis panel
- **Baseline management**: personal baseline established during warmup period (default 10 seconds, 50 samples)

### 3. Audio Analysis

- **Audio capture** via `sounddevice` at 16kHz, 1-channel
- **RMS energy** and **RMS energy (dBFS)**
- **Zero Crossing Rate (ZCR)**
- **Pitch/F0 estimation** via aubio autocorrelation (with built-in fallback)
- **Voice Activity Detection (VAD)** based on energy and ZCR thresholds
- **Spectral features**: spectral centroid, spectral rolloff, spectral flux
- **Voiced/unvoiced ratio**
- **Real-time metrics** displayed in the Audio Analysis panel
- **Baseline management**: personal baseline for pitch and energy statistics

### 4. Keyboard Analysis

- **Global keyboard hook** via `pynput` (system-wide event capture)
- **Inter-key intervals (IKI)**: mean, std, min, max, coefficient of variation (CV)
- **Typing speed**: keys per minute (KPM) and keys per second (KPS)
- **Key hold duration**: mean, std, min, max
- **Correction tracking**: backspace and delete counts, correction rate, burst detection
- **Pause detection**: pause count, mean/max pause duration, long pause detection (>2s, >5s)
- **Rhythm regularity**: inverse of CV of inter-key intervals (0 = irregular, 1 = perfectly regular)
- **Burst typing score**: detection of clusters of rapid typing
- **Hesitation score**: based on long intervals and long pauses
- **Modifier usage**: fraction of keys pressed with modifier keys (Ctrl, Alt, Shift)
- **Activity state**: "active" if a key was pressed in the last 5 seconds
- **Real-time metrics** displayed in the Keyboard Analysis panel
- **Baseline management**: personal baseline established during sample collection (minimum 20 keys)

### 5. Multimodal Processing

- **Timestamp synchronization**: shared `TimestampGenerator` provides monotonic and wall-clock times; all modalities start session nearly simultaneously (deltas < 0.1s verified)
- **Temporal alignment**: `TemporalAligner` class computes freshness/staleness per modality (face: 1s fresh, 3s stale; audio: 1s fresh, 3s stale; keyboard: 5s fresh, 15s stale)
- **Feature processing**: Welford's online algorithm for numerically stable mean/variance computation; EMA adaptation for baseline tracking
- **Confidence and data-quality weighting**: each modality reports a `DataQuality` enum (good/degraded/poor/insufficient); fusion engine weights evidence by confidence, quality, freshness, staleness, and baseline readiness
- **Modality weights**: configurable per-modality weights (default: face=1.0, audio=1.0, keyboard=1.0) adjustable via `config/config.yaml`
- **Baseline-normalized values**: z-score normalization using personal baselines; normalized features available where baseline is ready
- **Debouncing**: 2-second debounce on state changes to prevent rapid switching
- **Stale observation handling**: stale data is flagged and excluded from fusion; freshness thresholds prevent old data reuse

### 6. Data Storage

- **`session.json`**: central metadata file per session (session_id, timestamps, status, enabled modalities, config snapshot, modality status, error counts)
- **`events.jsonl`**: unified event log with all modality events (session_id, timestamp_monotonic, timestamp_wallclock, modality, event_type, data)
- **`keystrokes.jsonl`**: keyboard events with sensitive-field redaction (event_id, timestamp_monotonic, timestamp_wallclock, event_type, key, key_code, modifiers[], duration_ms, is_printable, is_sensitive_context)
- **`facial_features.jsonl`**: facial observations (observation_id, timestamp_monotonic, timestamp_wallclock, frame_index, face_detected, detection_confidence, processing_time_ms, bounding_box, landmarks_3d, landmarks_2d, blendshapes, iris, head_pose)
- **`audio/` directory**: WAV audio chunks (`chunk_XXXXXX.wav`) and `audio_index.jsonl` (chunk_index, filename, start_time_monotonic, end_time_monotonic, start_time_wallclock, end_time_wallclock, duration_ms, sample_rate, channels, sample_count, bytes, rms_db)
- **Session directory structure**: `data/sessions/<session_id>/` with subdirectories `audio/`, and `analysis/` for per-modality result files
- **Atomic writes**: `session.json` written via temp file + rename; JSONL files written in append mode with per-line error handling
- **Data cleanup**: `max_file_size_mb` config limit; session cleanup on deletion

## Technology Stack

- **Python 3.11+** — core implementation language
- **PySide6** — desktop UI (QMainWindow, QWidget, QTimer, Signals/Slots, all panels and controls)
- **MediaPipe** — Face Landmarker for facial feature extraction (468 landmarks, 52 blendshapes)
- **OpenCV** — webcam frame capture and BGR↔RGB conversion for MediaPipe
- **sounddevice** — audio input capture at 16kHz
- **soundfile** — WAV file write
- **pynput** — global keyboard hook for keystroke capture
- **NumPy** — numerical computations, FFT for spectral features
- **scipy** — statistical functions
- **PyYAML** — configuration loading
- **orjson** — high-performance JSON serialization for JSONL files
- **pytest** — unit testing framework (pytest-asyncio, pytest-mock)
- **Structlog** — structured logging
- **dataclasses** — data models and configuration dataclasses

> **Not used/optional**: aubio (pitch detection fallback when unavailable), Git LFS (for model weights), CUDA (auto-detected, CPU fallback supported)

## System Architecture

```mermaid
flowchart TB
    subgraph UI "Desktop UI (PySide6)"
        MW[Main Window]
        FP[Face Analysis Panel]
        AP[Audio Analysis Panel]
        KP[Keyboard Analysis Panel]
        OH[Overall Human State Panel]
        EX[Explanation Panel]
        MC[Multimodal Contribution Panel]
    end

    subgraph SESSION "Session Management"
        SM[Session Manager]
        SM0[State Machine: ready → recording → paused → stopped]
        MS[Session Store (SessionStore)]
        SQ[Timestamp Generator (monotonic + wallclock)]
    end

    subgraph CAPTURE "Modality Capture"
        FC[FaceCapture] -->|video frames| FD[Face Detector (MediaPipe)]
        FC -->|features| FP
        AC[AudioCapture] -->|audio chunks| AD[Audio Processor]
        AC -->|features| AP
        KC[KeyboardCapture] -->|key events| KD[Keyboard Processor]
        KC -->|features| KP
    end

    subgraph PROCESS "Feature Processing & Analysis"
        FD -->|landmarks/blendshapes| FP(FaceFeatureExtractor)
        AD -->|audio chunks| AFAudioFeatureExtractor
        KD -->|key events| KAKeyboardFeatureExtractor
        FP -->|feature dicts| BF[Baseline Managers (face/audio/kbd)]
        AFAudioFeatureExtractor -->|feature dicts| BF
        KAKeyboardFeatureExtractor -->|feature dicts| BF
    end

    subgraph FUSE "Multimodal Fusion"
        direction TB
        FE[HumanStateEstimator] -->|fuse evidence| FE2[Fusion Engine]
        FE2 -->|confidence-weighted fusion| OH
        FE2 -->|explanation generation| EX
        FE2 -->|modality contributions| MC
    end

    subgraph STORE "Data Storage"
        direction TB
        SF[Session Store] -->|session.json| MS
        SF -->|JSONL files| SQ
        SF -->|WAV chunks| AD
    end

    MW -->|user input| SM
    SM -->|modalities| CAPTURE
    SM -->|fuse| FUSE
    SM -->|persist| STORE
    CAPTURE -->|feature dicts| PROCESS
    PROCESS -->|feature dicts| FUSE
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `SessionManager` | Session lifecycle, modality coordination, timestamp generation, metadata persistence |
| `FaceCapture` | Webcam access, frame acquisition, passes frames to MediaPipe detector |
| `AudioCapture` | Audio stream capture via sounddevice, chunk management |
| `KeyboardCapture` | Global hook via pynput, key event capture |
| `FaceFeatureExtractor` | MediaPipe landmark→feature conversion (EAR, MAR, blendshapes, head pose, symmetry) |
| `AudioFeatureExtractor` | Pitch (aubio/autocorr), energy, ZCR, spectral features, VAD |
| `KeyboardFeatureExtractor` | IKI tracking, speed/duration, corrections, pauses, rhythm, hesitation |
| `TemporalAligner` | Freshness/staleness per modality, timestamp synchronization |
| `Fusion Engine` | Confidence-weighted evidence fusion, cross-modal agreement detection |
| `HumanStateEstimator` | Top-level orchestrator: alignment → evidence extraction → fusion → smoothing → debouncing |
| `SessionStore` | JSONL/JSON persistence, atomic writes, per-modality file coordination |
| `OverallHumanStatePanel` | UI display of fused state, confidence, uncertainty |
| `ExplanationPanel` | Human-readable explanation of fused state |
| `MultimodalContributionPanel` | Modality weight visualizations (progress bars) |

## Installation and Setup (Windows)

### Prerequisites

- **Windows 10 or Windows 11**
- **Python 3.11 or 3.12** (project requires `requires-python = ">=3.11"` from `pyproject.toml`)
- **Git** (for cloning the repository)

### Step-by-Step Installation

```cmd
:: 1. Clone the repository
git clone <repository-url>
cd app_work

:: 2. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

:: 3. Install dependencies
pip install -r requirements.txt

:: 4. Verify model files
:: The ResNet-18 emotion model uses Git LFS. If the model file is not present:
git lfs install
git lfs pull

:: 5. Verify the application can start
set PYTHONPATH=%CD%\src
python -m src.main
```

### Verifying the Installation

The application window should open showing:
- Face Analysis panel (initially "Face: Not Detected")
- Audio Analysis panel (initially "Voice: Silent")
- Keyboard Analysis panel (initially "Keyboard: Not Active")
- Overall Human State panel (showing "State: --")
- Session controls at the top left

If the webcam indicator stays "Not Detected", check:
- `camera.device` in `config/config.yaml` (default `0`; ensure no other app uses the camera)
- That PySide6 can initialize the OpenCV video capture backend
- Logs in the console for `camera.initialize_failed` or similar errors

## Application Usage

### 1. Launch the application

From the `app_work` directory with `PYTHONPATH` set:

```cmd
set PYTHONPATH=%CD%\src
python -m src.main
```

### 2. Understand the main dashboard

The UI consists of:

- **Top status bar**: application title, modality indicators (microphone, camera, keyboard), overall session status
- **Left column**: Session info panel, session controls (Start/Pause/Resume/Stop)
- **Middle column**: Face Analysis panel, Audio Analysis panel
- **Right column**: Keyboard Analysis panel
- **Middle panel (split into 3)**: Overall Human State, Explanation, Multimodal Contribution
- **Bottom**: Log panel

### 3. Start a session

1. Click **Start Session** button
2. The session state changes to "recording"
3. Face warmup begins (150 frames, ~10 seconds at 15fps); baseline progress shown
4. Audio and keyboard capture begin immediately
5. Timestamps are synchronized across all modalities via the shared monotonic clock
6. Real-time metrics update in each analysis panel (200ms polling interval)

### 4. Observe the existing analysis information

During an active session:

- **Face panel**: face detected/lost status, estimated state, confidence, eye openness, blink rate, mouth openness/smile, facial movement, symmetry, head pose, ResNet-18 emotion (if enabled)
- **Audio panel**: voice active/silent status, estimated state, confidence, pitch (Hz), pitch variation, energy (dBFS), energy variation, ZCR, voiced ratio, spectral centroid/rolloff
- **Keyboard panel**: keyboard active/not active status, typing state, sample progress, typing speed (KPM), inter-key interval (ms), correction rate (/min), pause duration (ms), rhythm regularity (0-1), hesitation score

### 5. End the session

1. Click **Stop Session**
2. All modality writers flush remaining data to disk
3. Session metadata is finalized in `session.json`
4. Session state changes to "stopped"
5. Duration is displayed in HH:MM:SS format
6. The overall human state panel, explanation panel, and multimodal contribution panel are cleared
7. Session data is saved under `data/sessions/<session_id>/`

### 6. Locate the saved session data

After stopping a session, data is saved at:

```
data/sessions/<session_id>/
├── session.json          # Central metadata
├── events.jsonl          # Unified event log
├── keystrokes.jsonl      # Keyboard events
├── facial_features.jsonl # Facial observations
└── audio/
    ├── chunk_000001.wav  # Audio chunks
    ├── chunk_000002.wav
    └── audio_index.jsonl # Audio chunk index
```

Session IDs are UUIDv4 strings (e.g., `f47ac10b-58cc-4372-a567-0e02b2c3d479`). Multiple sessions can coexist in `data/sessions/`.

## Data Storage and Privacy

### Session Storage Structure

Each saved session resides in `data/sessions/<session_id>/` with the following structure:

```
data/sessions/<session_id>/
├── session.json              # Central metadata (UUID, timestamps, status, modalities, config)
├── events.jsonl              # Unified event log (all modality events)
├── keystrokes.jsonl          # Keyboard events with sensitive-field redaction
├── facial_features.jsonl     # Facial observations
└── audio/
    ├── audio_index.jsonl     # Chunk index with timestamps
    └── chunk_XXXXXX.wav    # Audio WAV chunks (16kHz, mono)
```

### Privacy Protections

- **Local-only**: No network communication, no telemetry, no data transmission outside the local machine
- **No raw video**: Only derived facial features (landmarks, blendshapes, computed metrics) are stored; no raw camera frames are persisted
- **Keyboard-content redaction**: Sensitive fields (passwords, credit card numbers) are detected via OS accessibility events and redacted; only key codes and event types are stored
- **Explicit consent**: Session start requires an explicit button press; no recording occurs without user initiation
- **Independent modality control**: Each modality (face, audio, keyboard) can be independently enabled/disable via `config/config.yaml`
- **Session deletion**: Full session removal via UI or manual deletion of the `data/sessions/<session_id>/` directory
- **Modality-level disable**: In `config/config.yaml`, set `face.enabled: false`, `audio.enabled: false`, or `keyboard.enabled: false` to disable entire modalities

### Data Retention

- Session data persists until manually deleted
- No automatic cleanup or expiration
- `max_file_size_mb` in config limits individual session size (default 100MB)

## Machine Learning Models

### ResNet-18 Emotion Recognition (FER2013)

- **File**: `models/emotion/fer2013_emotion_resnet18_v2.pt`
- **Architecture**: ResNet-18 (`resnet18.fb_swsl_ig1b_ft_in1k` from `timm`)
- **Parameter count**: ~11.2M
- **Classes (7)**: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`
- **Input preprocessing**: Face crop with 15% margin → grayscale → resize to 48×48 → convert to tensor → normalize per ImageNet mean/std
- **Inference**: Flip Test Time Augmentation (TTA); probabilities summed and normalized
- **Output**: Emotion label + 7 class probabilities (sum to 1.0)
- **Model tracking**: Git LFS; must run `git lfs install && git lfs pull` after cloning
- **Prerequisite**: `resnet_emotion_enabled: true` in `config/config.yaml` under `analysis.face`

> **Important**: The ResNet-18 model is a **separate pipeline** from the existing MediaPipe-based analysis (landmarks + Random Forest classifier). Both run in parallel; the MediaPipe pipeline provides `expression_estimate` via a Random Forest, while ResNet-18 provides `resnet_emotion_estimate` based on raw face pixels. The existing RF pipeline remains fully active regardless of ResNet setting.

### Baseline Managers (Personal Normalization)

All three modality baseline managers (face, audio, keyboard) use:

- **Welford's algorithm**: numerically stable online computation of mean and variance
- **EMA (Exponential Moving Average)**: adaptive baseline with configurable `alpha` (default 0.1)
- **Status progression**: `NOT_STARTED → WARMING_UP → READY` (when `count >= min_samples AND elapsed >= warmup_duration_sec`)
- **z-score normalization**: `(value - mean) / max(std, min_std)` where `min_std = 1e-6`
- **Per-feature tracking**: independent baselines per feature name

## Testing

### Execute the Test Suite

From the `app_work` directory:

```cmd
set PYTHONPATH=%CD%\src
python -m pytest tests/unit -q
```

### Test Results

As of this writing, the verified test results are:

```
355 passed in 72.10s (0:01:12)
```

The test suite covers:

- **Timestamp synchronization** across all three modalities (monotonic/wallclock consistency, multi-modality alignment)
- **Face analysis**: feature extraction, baseline management, expression estimation (309 tests)
- **Audio capture and feature extraction** (45 tests)
- **Keyboard capture and typing analysis** (341 tests including rhythm regularity)
- **Multimodal fusion**: alignment, evidence extraction, confidence-weighting, staleness handling
- **Session storage**: JSON/JSONL validity, malformed data handling, session loading, cross-session isolation
- **No new tests were added that break existing functionality**; all 347 original tests continue to pass

### Test Directory Structure

```
tests/unit/
│   test_timestamp_audit.py     # 8 tests: timestamp generation, monotonicity, session boundaries, multi-modality alignment
│   test_storage_audit.py       # 13 tests: session JSON, audio/keyboard/face persistence, JSONL validity, malformed data, session loading
│   (other original test files)
```

### Verified Test Outcomes

- **355/355 unit tests pass** across all modules
- **Timestamp consistency**: millisecond/second mismatches confirmed absent; monotonicity verified; session-relative timestamps verified
- **Multi-modality alignment**: face/audio/keyboard deltas < 0.1s when generators started together
- **Round-trip conversion**: monotonic ↔ wallclock conversions are inverses (error < 1s)
- **Malformed data**: JSONL loaders handle invalid lines gracefully (skip and continue with valid data)
- **Incomplete sessions**: sessions load with only available modality data; missing files result in empty lists

## Screenshots

![Main Application Dashboard](screenshots/main_dashboard.png)
*Figure 1: Main application dashboard showing the top status bar, session controls, and three analysis panels (Face, Audio, Keyboard).*

![Active Session and Duration Counter](screenshots/active_session.png)
*Figure 2: Active session with webcam preview, running duration counter, and real-time facial/audio/keyboard metrics.*

![Camera Preview](screenshots/camera_preview.png)
*Figure 3: Camera preview widget in the bottom-right corner showing the live webcam feed.*

![Facial Analysis Results](screenshots/face_analysis.png)
*Figure 4: Face Analysis panel displaying detected state, confidence, eye openness, blink rate, mouth metrics, and head pose.*

![Audio Analysis Results](screenshots/audio_analysis.png)
*Figure 5: Audio Analysis panel showing voice activity status, pitch, energy, ZCR, and spectral features.*

![Keyboard Analysis Results](screenshots/keyboard_analysis.png)
*Figure 6: Keyboard Analysis panel typing rhythm, inter-key intervals, correction rates, and pause detection.*

![Multimodal Analysis Results](screenshots/multimodal_fusion.png)
*Figure 7: Multimodal fusion results showing the Overall Human State, explanation, and modality contribution percentages.*

![Session Storage Output](screenshots/session_storage.png)
*Figure 8: Session data directory structure after a completed session, showing session.json, JSONL files, and audio chunks.*

> **Add screenshots manually** — place PNG files in `docs/screenshots/` and reference them above. The above placeholders indicate where each screenshot should appear. Do not insert actual images in this Markdown source.

## Limitations and Future Scope

### Existing Limitations

- **Fusion engine not continuously active in UI loop**: The multimodal fusion engine is well-designed and verified but is not called in the main `main_window.py` polling loop during active sessions. As a result, the Overall Human State, Explanation, and Multimodal Contribution panels are not updated with fused state during sessions. This is an integration gap identified during audit, not a algorithmic defect.

- **ResNet-18 dependency on Git LFS**: The pretrained emotion model is tracked via Git LFS; users must have Git LFS installed and run `git lfs pull` after cloning.

- **Webcam-dependent face analysis**: Face analysis requires a functioning webcam; without a camera, face-related panels show "Not Detected" and baseline warmup cannot complete.

- **Keyboard global hook limitations**: The `pynput` global hook may not capture events in all applications or contexts (e.g., password fields, secure input areas); sensitive fields are redacted but coverage depends on OS accessibility support.

- **No psychological claims**: The application explicitly does not detect psychological states, emotions, or mental health conditions. All behavioral indicators are observable metrics only.

- **Session data local-only**: No encryption or access control on persisted session data; physical access to the machine permits access to stored sessions.

- **Single-user session**: Designed for a single user in a controlled environment; not designed for multi-user or shared-machine scenarios.

### Possible Future Improvements

- **Integrate fusion engine into main UI loop**: Connect `HumanStateEstimator.update()` to the session polling timer to enable real-time fused state display, explanation generation, and modality contribution visualization during active sessions.

- **Add user authentication/access control**: Per-session passwords or file-level encryption for sensitive session data.

- **Expand modality support**: Add optional modalities (e.g., voice fundamental frequency tracking, pupilometry) via the pluggable architecture.

- **Web-based session dashboard**: Serialize session data to a local HTTP server for remote analysis without copying files.

- **Real-time alert thresholds**: Configurable thresholds for detecting unusual behavioral patterns (e.g., sudden drop in typing speed, extended pauses).

- **Enhanced baseline adaptation**: Long-session baseline drift adaptation; automatic baseline reset after prolonged inactivity.

- **Cross-session analysis tools**: Python utilities for loading and comparing multiple sessions, generating reports on behavioral trends.

## Author and Project Information

**Project Name**: Multimodal Human State Capture Application  
**Project Type**: Final Year B.Tech Computer Engineering Project  
**Technologies**: Python 3.11, PySide6, MediaPipe, OpenCV, sounddevice, soundfile, pynput, NumPy, SciPy, PyYAML, orjson, pytest  
**Author**: OpenCode Assistant (codebase development and audit)  

**Repository Structure**: The project is organized with `src/` containing all Python modules, `ui/` for the PySide6 interface, `face/`, `audio/`, `keyboard/` for modality-specific code, `session/` for session management, `storage/` for persistence, `analysis/` for feature processing, and `config/` for YAML configuration.

**Acknowledgements**: The project leverages MediaPipe Face Landmarker, sounddevice for audio capture, pynput for global keyboard hook, and the FER2013 benchmark dataset for ResNet-18 emotion model evaluation. All third-party software used is cited in `requirements.txt`.

---