"""Speech Emotion Recognition Worker.

Runs inside .venv-ser (Python 3.11).
Loads the pretrained Wav2Vec2 + LoRA SER model once at startup.
Accepts JSON requests via stdin and emits JSON responses via stdout.
Diagnostic logs go to stderr.

Protocol:
  Request (stdin):  {"type": "inference", "request_id": "unique-123", "audio_path": "path/to/file.wav"}
  Request (stdin):  {"type": "shutdown", "request_id": "unique-456"}
  Response (stdout): {"status": "success", "request_id": "unique-123", "emotion": "angry",
                       "confidence": 0.9987, "probabilities": {"angry": 0.9987, ...},
                       "model": "wav2vec2_ser"}
  Response (stdout): {"status": "error", "request_id": "unique-123", "message": "description of error"}
  Response (stdout): {"status": "shutdown", "request_id": "unique-456", "message": "Worker shutting down..."}
"""

import sys
import json
import os
import traceback
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import librosa

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model configuration (matching the shimis11/Speech-Emotion-Recognition repo)
# ---------------------------------------------------------------------------

MODEL_DIR = Path(__file__).parent.parent.parent / "third_party" / "Speech-Emotion-Recognition" / "model"

ID2LABEL = {
    0: "angry",
    1: "disgust",
    2: "fearful",
    3: "happy",
    4: "neutral",
    5: "sad",
}

# Default audio validation parameters (matching SER repo expectations)
TARGET_SR = 16000


# ---------------------------------------------------------------------------
# Worker state (loaded once, persists for lifetime of process)
# ---------------------------------------------------------------------------

_feature_extractor: Optional[AutoFeatureExtractor] = None
_model: Optional[AutoModelForAudioClassification] = None


def _load_model() -> None:
    """Load the SER model and feature extractor. Call once at startup."""
    global _feature_extractor, _model

    if _feature_extractor is not None or _model is not None:
        return  # Already loaded

    if not MODEL_DIR.is_dir():
        raise RuntimeError(f"Model directory not found: {MODEL_DIR}")

    try:
        _feature_extractor = AutoFeatureExtractor.from_pretrained(str(MODEL_DIR))
        _model = AutoModelForAudioClassification.from_pretrained(str(MODEL_DIR))
        _model.eval()  # inference mode
    except Exception as e:
        raise RuntimeError(f"Failed to load SER model: {e}")


def _ensure_model_loaded() -> None:
    """Lazy-load model if not already loaded."""
    global _feature_extractor, _model
    if _feature_extractor is None or _model is None:
        _load_model()


# ---------------------------------------------------------------------------
# Simple logging to stderr (avoids structlog import issues)
# ---------------------------------------------------------------------------

def log_info(msg: str) -> None:
    """Write an info message to stderr."""
    sys.stderr.write("INFO " + msg + "\n")
    sys.stderr.flush()


def log_error(msg: str) -> None:
    """Write an error message to stderr."""
    sys.stderr.write("ERROR " + msg + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# Audio validation and feature extraction
# ---------------------------------------------------------------------------

def _validate_and_extract_audio(audio_path: str) -> Optional[Dict[str, Any]]:
    """Load and validate an audio file for SER inference.

    Returns dict with 'audio' (numpy float32 array) and 'sample_rate' if valid,
    or None if the file is invalid/missing.
    """
    # Check file existence
    if not audio_path or not os.path.isfile(audio_path):
        return None

    try:
        # Load audio: mono, 16 kHz (matching SER repo expectations)
        audio, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)

        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        return {"audio": audio, "sample_rate": sr}

    except Exception:
        return None


def _extract_emotion(audio_data: np.ndarray, sample_rate: int) -> Optional[Dict[str, Any]]:
    """Run SER inference on preloaded audio data.

    Returns dict with 'emotion', 'confidence', 'probabilities', or None on failure.
    """
    _ensure_model_loaded()
    if _feature_extractor is None or _model is None:
        return None

    try:
        # Feature extraction (matches SER repo inference)
        inputs = _feature_extractor(
            audio_data,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )

        # Inference
        with torch.no_grad():
            outputs = _model(**inputs)

        logits = outputs.logits  # shape: [1, num_classes] = [1, 6]

        # Probabilities via softmax
        probs = torch.softmax(logits, dim=-1).squeeze()  # shape: [6]
        probs_arr = probs.tolist()  # list of 6 floats

        # Predicted class
        predicted_id = int(torch.argmax(probs, dim=-1).item())
        emotion = ID2LABEL.get(predicted_id, "unknown")
        confidence = float(probs[predicted_id].item())

        return {
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": {
                ID2LABEL[i]: probs_arr[i] for i in range(len(ID2LABEL))
            },
        }

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Worker main loop: read JSON from stdin, emit JSON to stdout
# ---------------------------------------------------------------------------

def _json_loads_strict(line: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON line; return None on failure (skip blank lines)."""
    try:
        return json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return None


def worker_main() -> None:
    """Main worker loop.

    Reads JSON lines from stdin, processes requests, writes JSON responses to stdout.
    Runs until a "shutdown" request is received or stdin closes.
    """
    # Load model once at startup
    _load_model()
    log_info("SER worker started")

    # Flush stdout so the parent process can read responses immediately
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        request = _json_loads_strict(line)
        if request is None:
            # Skip malformed JSON lines
            continue

        rtype = request.get("type")

        try:
            if rtype == "shutdown" or rtype == "exit":
                log_info("SER worker shutdown requested")
                sys.stdout.write(json.dumps({
                    "status": "shutdown",
                    "request_id": request.get("request_id", ""),
                    "message": "Worker shutting down..."
                }) + "\n")
                sys.stdout.flush()
                break

            elif rtype == "inference":
                audio_path = request.get("audio_path", "")
                request_id = request.get("request_id", "")

                log_info("inference_request: " + audio_path + " id=" + request_id)

                # Validate and load audio
                audio_info = _validate_and_extract_audio(audio_path)
                if audio_info is None:
                    response = {
                        "status": "error",
                        "request_id": request_id,
                        "message": "Invalid or missing audio file: " + audio_path,
                    }
                    sys.stdout.write(json.dumps(response) + "\n")
                    sys.stdout.flush()
                    continue

                # Run emotion inference
                result = _extract_emotion(audio_info["audio"], audio_info["sample_rate"])
                if result is None:
                    response = {"status": "error", "request_id": request_id, "message": "Failed to perform emotion inference"}
                else:
                    response = {
                        "status": "success",
                        "request_id": request_id,
                        "emotion": result["emotion"],
                        "confidence": result["confidence"],
                        "probabilities": result["probabilities"],
                        "model": "wav2vec2_ser",
                    }

                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()

            else:
                # Unknown request type
                log.warning("unknown_request_type", type=rtype)
                sys.stdout.write(json.dumps({
                    "status": "error",
                    "request_id": request.get("request_id", ""),
                    "message": "Unknown request type: " + str(rtype),
                }) + "\n")
                sys.stdout.flush()

        except Exception as e:
            log_error("request_processing_error: " + str(e) + " " + traceback.format_exc()[:200])
            try:
                req_id = request.get("request_id", "") if isinstance(request, dict) else ""
                sys.stdout.write(json.dumps({
                    "status": "error",
                    "request_id": req_id,
                    "message": "Internal: " + str(e),
                }) + "\n")
                sys.stdout.flush()
            except Exception:
                break

if __name__ == "__main__":
    worker_main()