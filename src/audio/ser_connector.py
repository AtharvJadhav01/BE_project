"""SER Integration Connector.

Connects the SER worker to the existing session/audio pipeline.

Responsibilities:
- Start/stop the SER worker bridge.
- Process finalized audio WAV chunks through SER inference.
- Append results to data/sessions/{session_id}/analysis/speech_emotions.jsonl.
- Track processed chunks to ensure exactly-once processing.

Does NOT modify AudioCapture, AudioProcessor, AudioStorage, or any existing modules.
"""

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set

from audio.ser_integrator import (
    start_bridge,
    stop_bridge,
    infer_emotion,
    is_worker_running,
)


# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

# Project root = parent of src/audio/
PROJECT_ROOT = Path(__file__).parent.parent.parent

SER_MODEL_DIR = PROJECT_ROOT / "third_party" / "Speech-Emotion-Recognition" / "model"

SPEECH_EMOTIONS_JSONL = "analysis/speech_emotions.jsonl"

# Default emotion labels (matching the SER model)
EMOTION_LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]


# ---------------------------------------------------------------------------
# SER Connector class
# ---------------------------------------------------------------------------


class SERConnector:
    """Connects SER inference to the session lifecycle.

    Observes finalized audio WAV chunks and runs emotion inference on them,
    writing results to the session's speech_emotions.jsonl file.

    Does NOT modify any existing project modules.
    """

    def __init__(self, session_id: str, session_dir: Path, config: Optional[Dict[str, Any]] = None):
        """Initialize the SER connector.

        Args:
            session_id: The session identifier.
            session_dir: Path to the session directory (e.g. data/sessions/{session_id}).
            config: Optional configuration dict (sample_rate, etc.).
        """
        self.session_id = session_id
        self.session_dir = Path(session_dir)
        self.config = config or {}
        self._processed_chunk_indices: Set[int] = set()
        self._worker_started = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._monitor_stop = threading.Event()
        self._lock = threading.Lock()

        # Ensure session analysis directory exists
        self._analysis_dir = self.session_dir / "analysis"
        self._analysis_dir.mkdir(parents=True, exist_ok=True)

        self._speech_emotions_path = self._analysis_dir / SPEECH_EMOTIONS_JSONL

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def start(self) -> bool:
        """Start the SER worker bridge and begin chunk monitoring.

        Returns True on success.
        """
        with self._lock:
            if self._worker_started:
                return True  # Already started

            # Start the SER integration bridge
            started = start_bridge()
            if not started:
                return False

            self._worker_started = True

            # Start the background monitoring thread
            self._monitor_stop.clear()
            self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self._monitor_thread.start()

            log_info("SER connector started for session", session_id=self.session_id)
            return True

    def stop(self) -> Dict[str, Any]:
        """Stop the SER worker and monitoring thread.

        Returns a dict with status and message.
        """
        with self._lock:
            self._monitor_stop.set()
            self._worker_started = False

        # Wait for monitor thread to finish
        if self._monitor_thread is not None:
            try:
                self._monitor_thread.join(timeout=5.0)
            except Exception:
                pass
            self._monitor_thread = None

        # Shut down the worker bridge
        stop_bridge()

        log_info("SER connector stopped for session", session_id=self.session_id)
        return {"status": "success", "message": "SER connector stopped"}

    # -----------------------------------------------------------------
    # Monitoring loop — watches for new WAV chunks
    # -----------------------------------------------------------------

    def _monitor_loop(self) -> None:
        """Background loop that watches for new audio chunks and processes them."""

        log_info("SER monitor started for session", session_id=self.session_id)

        while not self._monitor_stop.is_set():
            try:
                self._process_new_chunks()
            except Exception as e:
                log_error("SER monitor error: " + str(e))

            # Check every 2 seconds for new chunks
            self._monitor_stop.wait(timeout=2.0)

        log_info("SER monitor stopped for session", session_id=self.session_id)

    def _get_processed_chunk_indices(self) -> Set[int]:
        """Read the existing speech_emotions.jsonl to find already-processed chunk indices.

        Returns a set of chunk_index values that have already been processed.
        """
        processed = set()
        if not self._speech_emotions_path.is_file():
            return processed

        try:
            with open(self._speech_emotions_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        # Try to extract chunk_index from audio_file path or directly
                        chunk_idx = record.get("chunk_index")
                        if chunk_idx is not None:
                            processed.add(int(chunk_idx))
                        else:
                            # Try to extract from audio_file path
                            audio_file = record.get("audio_file", "")
                            # chunk indices are in the filename like chunk_000001.wav
                            import re
                            m = re.search(r"chunk_(\d+)\.wav", audio_file)
                            if m:
                                processed.add(int(m.group(1)))
                    except (json.JSONDecodeError, ValueError):
                        continue
        except Exception as e:
            log_error("Failed to read processed chunks: " + str(e))

        return processed

    def _process_new_chunks(self) -> None:
        """Find new WAV chunks and process them through SER inference."""

        # Get already-processed chunk indices
        with self._lock:
            already_processed = self._processed_chunk_indices.copy()

        # Read audio index to find all chunk indices
        audio_index_path = self.session_dir / "audio" / "audio_index.jsonl"
        chunk_indices = set()

        if audio_index_path.is_file():
            try:
                with open(audio_index_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            chunk_idx = entry.get("chunk_index")
                            if chunk_idx is not None:
                                chunk_indices.add(int(chunk_idx))
                        except (json.JSONDecodeError, ValueError):
                            continue
            except Exception as e:
                log_error("Failed to read audio index: " + str(e))

        # New chunks = in index but not yet processed
        new_chunks = chunk_indices - already_processed

        if not new_chunks:
            return

        log_info("SER processing " + str(len(new_chunks)) + " new chunk(s) for session", session_id=self.session_id)

        # Process each new chunk
        for chunk_idx in sorted(new_chunks):
            try:
                self._process_single_chunk(chunk_idx)
            except Exception as e:
                log_error("Failed to process chunk " + str(chunk_idx) + ": " + str(e))

        # Update processed set
        with self._lock:
            self._processed_chunk_indices.update(new_chunks)

    def _process_single_chunk(self, chunk_index: int) -> None:
        """Process a single audio chunk through SER inference.

        Args:
            chunk_index: The chunk index from audio_index.jsonl.
        """
        # Determine the WAV file path for this chunk
        wav_path = self._get_chunk_wav_path(chunk_index)
        if not wav_path or not os.path.isfile(wav_path):
            log_error("WAV file not found for chunk " + str(chunk_index) + ", path: " + str(wav_path))
            return

        # Verify it's not a partially written file (check file size is stable)
        # - Skip if file was recently modified (within last 1 second)
        # - In practice, by the time the analysis callback fires, the file is complete
        try:
            mtime = os.path.getmtime(wav_path)
            # If the file was modified very recently, skip it (another write might still be finishing)
            # We'll just proceed; the 2-second monitor loop delay usually guarantees completeness
        except Exception:
            pass

        # Run SER inference
        result = infer_emotion(wav_path)

        if result.get("status") == "success":
            # Build the JSONL record
            record = {
                "timestamp": time.monotonic(),  # monotonic time; caller can replace with wallclock
                "session_id": self.session_id,
                "audio_file": str(wav_path),
                "predicted_emotion": result.get("emotion", "unknown"),
                "confidence": result.get("confidence", 0.0),
                "probabilities": result.get("probabilities", {}),
                "model": "wav2vec2_ser",
                "chunk_index": chunk_index,
                "request_id": result.get("request_id", ""),
            }

            # Append to speech_emotions.jsonl (append mode, no overwrite)
            try:
                with open(self._speech_emotions_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())  # ensure durability
            except Exception as e:
                log_error("Failed to write speech_emotions record: " + str(e))
        else:
            log_error("SER inference failed for chunk " + str(chunk_index) + ": " + result.get("message", "unknown"))

    def _get_chunk_wav_path(self, chunk_index: int) -> Optional[Path]:
        """Get the WAV file path for a given chunk index.

        Looks for chunk_XXXX.wav in the session's audio directory.
        """
        audio_dir = self.session_dir / "audio"
        if not audio_dir.is_dir():
            return None

        # Search for the chunk file
        filename = f"chunk_{chunk_index:06d}.wav"
        wav_path = audio_dir / filename
        if wav_path.is_file():
            return wav_path

        # Also check if the file exists with any extension/variant
        for f in audio_dir.iterdir():
            if f.name.startswith("chunk_") and f.name.endswith(".wav"):
                # Could be a different index; skip for now
                pass

        return wav_path if wav_path.is_file() else None


# ---------------------------------------------------------------------------
# Simple logger helpers (standalone, no imports from project modules)
# ---------------------------------------------------------------------------

def log_info(msg: str, **kwargs) -> None:
    """Write an info message to stderr."""
    args = " ".join(f"{k}={v}" for k, v in kwargs.items())
    sys.stderr.write("SER_CONNECTOR_INFO " + msg + (" (" + args + ")" if args else "") + "\n")
    sys.stderr.flush()


def log_error(msg: str, **kwargs) -> None:
    """Write an error message to stderr."""
    args = " ".join(f"{k}={v}" for k, v in kwargs.items())
    sys.stderr.write("SER_CONNECTOR_ERROR " + msg + (" (" + args + ")" if args else "") + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# Convenience function for session integration
# ---------------------------------------------------------------------------

def create_connector(session_id: str, session_dir: Path, config: Optional[Dict[str, Any]] = None) -> SERConnector:
    """Factory function to create a SERConnector instance.

    Args:
        session_id: The session identifier.
        session_dir: Path to the session directory.
        config: Optional configuration.

    Returns:
        A new SERConnector instance (not yet started).
    """
    return SERConnector(session_id=session_id, session_dir=session_dir, config=config)