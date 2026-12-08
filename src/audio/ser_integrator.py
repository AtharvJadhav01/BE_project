"""Speech Emotion Recognition Integration Bridge.

Connects the main application (Python 3.13.1, existing .venv) to the SER worker
(Python 3.11, .venv-ser) via JSON over stdin/stdout.

KEEPING EXISTING MODULES UNCHANGED:
- Does NOT modify AudioCapture, AudioProcessor, AudioStorage, or any existing src/ modules
- Does NOT modify requirements.txt or pyproject.toml
- Does NOT install packages in the main environment
- Does NOT connect to the GUI thread directly
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

# Project-relative paths (never modify main .venv or config)
# __file__ is .../src/audio/ser_integrator.py, so parent.parent.parent = project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
SER_WORKER_EXE = PROJECT_ROOT / ".venv-ser" / "Scripts" / "python.exe"
WORKER_SCRIPT = PROJECT_ROOT / "src" / "audio" / "ser_worker.py"

# ---------------------------------------------------------------------------
# Bridge state
# ---------------------------------------------------------------------------

_worker_process: Optional[subprocess.Popen] = None
_worker_lock = threading.Lock()
_shutdown_event = threading.Event()
_response_queue: "asyncio.Queue[Tuple[Dict[str, Any], Optional[str]]]" = asyncio.Queue()

# Track pending requests by request_id for proper matching
_pending_requests: Dict[str, asyncio.Future] = {}
_pending_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Low-level worker management
# ---------------------------------------------------------------------------

def _ensure_ser_env() -> bool:
    """Verify the SER worker executable exists."""
    return SER_WORKER_EXE.is_file()


def _start_worker() -> bool:
    """Start the SER worker process. Returns True on success."""
    global _worker_process

    with _worker_lock:
        if _worker_process is not None and _worker_process.poll() is None:
            # Worker already running
            return True

        if not _ensure_ser_env():
            logger_error("SER worker executable not found", path=str(SER_WORKER_EXE))
            return False

        try:
            _worker_process = subprocess.Popen(
                [str(SER_WORKER_EXE), str(WORKER_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=0,  # unbuffered pipes for reliable JSON Lines communication
            )
            # Give the worker a moment to start up and load the model
            threading.Event().wait(2.0)
            return _worker_process.poll is None
        except Exception as e:
            logger_error("SER worker start failed", error=str(e))
            _worker_process = None
            return False


def _stop_worker(timeout: float = 5.0) -> None:
    """Request worker shutdown and wait for it to exit."""
    global _worker_process

    with _worker_lock:
        if _worker_process is None or _worker_process.poll() is not None:
            _worker_process = None
            return

        try:
            _worker_process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
            _worker_process.stdin.flush()
        except Exception:
            pass

        try:
            _worker_process.wait(timeout=timeout)
        except Exception:
            _worker_process.kill()
            _worker_process.wait()

        _worker_process = None


# -------- logging (convention: stderr for diagnostics) --------

import logging

logger = logging.getLogger(__name__)
_handler = logging.StreamHandler(sys.stderr)
_handler.setLevel(logging.DEBUG)
logger.addHandler(_handler)
logger.setLevel(logging.DEBUG)


def logger_error(msg: str, **kwargs) -> None:
    args = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    sys.stderr.write("SER_BRIDGE_ERROR " + msg + (" (" + args + ")" if args else "") + "\n")
    sys.stderr.flush()


# -------- JSON communication helpers --------

def _send_request(req: Dict[str, Any]) -> Optional[asyncio.Future]:
    """Send a single JSON request to the worker and return a Future for the response.

    The caller must await the future to get the response. The future is resolved
    when the matching response arrives from the worker.
    """
    global _worker_process

    with _pending_lock:
        # If the request has a request_id and we already have a pending future for it,
        # resolve the old future with an error (duplicate request)
        rid = req.get("request_id")
        if rid:
            future = asyncio.get_event_loop().create_future()
            future.set_exception(RuntimeError(f"Duplicate request_id: {rid}"))
            _pending_requests[rid] = future

        future = asyncio.get_event_loop().create_future()
        with _pending_lock:
            _pending_requests[rid] = future

    try:
        with _worker_lock:
            if _worker_process is None or _worker_process.poll() is not None:
                future.set_result({"status": "error", "message": "SER worker not running"})
                return future

            _worker_process.stdin.write(json.dumps(req) + "\n")
            _worker_process.stdin.flush()
    except Exception as e:
        future.set_exception(RuntimeError(f"Failed to write to worker stdin: {e}"))
        return future

    # Schedule cleanup of the future after it's resolved
    asyncio.get_event_loop().call_soon(lambda: None)  # placeholder

    return future


async def _wait_and_dispatch_response() -> None:
    """Background coroutine that reads worker stdout and dispatches responses.

    Matches responses to pending requests using request_id.
    """
    global _worker_process

    if _worker_process is None or _worker_process.stdout is None:
        return

    loop = asyncio.get_event_loop()
    buffer = ""

    while not _shutdown_event.is_set():
        try:
            chunk = _worker_process.stdout.read(4096)
            if not chunk:
                # EOF — worker terminated
                break
            buffer += chunk
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    request_id = msg.get("request_id", "")
                    # Match response to pending request
                    with _pending_lock:
                        future = _pending_requests.pop(request_id, None)
                    if future is not None and not future.done():
                        future.set_result(msg)
                    else:
                        # No pending request for this id; log or discard
                        logger_error("unexpected_response", request_id=request_id, msg=msg)
                except json.JSONDecodeError:
                    logger_error("malformed_worker_response", line=line[:100])
        except Exception as e:
            logger_error("worker_message_reader_error", error=str(e))
            break

    # Drain any remaining responses and resolve with error
    async with _pending_lock:
        while not _response_queue.empty():
            try:
                await asyncio.wait_for(_response_queue.get(), timeout=0.5)
            except (asyncio.TimeoutError, InterruptedError):
                break


def _async_worker_entry() -> None:
    """Run the async event loop in a thread to read worker messages."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(_wait_and_dispatch_response())


# -------- public API --------


def infer_emotion(audio_path: str) -> Dict[str, Any]:
    """Run SER inference on a WAV audio file.

    Args:
        audio_path: Path to a WAV file (mono, 16 kHz recommended).

    Returns:
        Dict with keys: status, emotion (if success), confidence, probabilities,
        model, message (if error).
    """
    if not os.path.isfile(audio_path):
        return {"status": "error", "message": "Audio file not found: " + audio_path}

    # Validate: quick check that the file can be loaded as 16kHz mono
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
    except Exception as e:
        return {"status": "error", "message": f"Audio validation failed: {e}"}

    req_id = os.urandom(8).hex()  # unique request ID
    req = {"type": "inference", "request_id": req_id, "audio_path": audio_path}

    future = _send_request(req)

    # Wait for response with timeout
    loop = asyncio.get_event_loop()
    try:
        result = loop.run_until_complete(asyncio.wait_for(future, timeout=10.0))
        return result
    except asyncio.TimeoutError:
        return {"status": "error", "message": "Timeout waiting for SER worker response"}
    except Exception as e:
        return {"status": "error", "message": f"Inference error: {e}"}


def shutdown_worker() -> Dict[str, Any]:
    """Gracefully shut down the SER worker process."""
    with _worker_lock:
        if _worker_process is None or _worker_process.poll() is not None:
            return {"status": "error", "message": "SER worker not running"}

        try:
            _worker_process.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
            _worker_process.stdin.flush()
        except Exception as e:
            return {"status": "error", "message": "Failed to send shutdown: " + str(e)}

        # Wait for shutdown response
        loop = asyncio.get_event_loop()
        start = loop.time()
        while loop.time() - start < 5.0:
            try:
                resp = loop.run_until_complete(asyncio.wait_for(
                    _response_queue.get(), timeout=0.1))
                if resp.get("status") == "shutdown":
                    _worker_process = None
                    return {"status": "success", "message": "Worker shut down"}
            except (asyncio.TimeoutError, InterruptedError):
                continue

        # Force kill if timeout
        _worker_process.kill()
        _worker_process = None
        return {"status": "success", "message": "Worker force-killed"}


def start_bridge() -> bool:
    """Start the SER worker and the async message reader.

    Must be called before any inference requests. Idempotent — safe to call
    multiple times; subsequent calls are no-ops if the worker is already running.
    """
    global _worker_process

    with _worker_lock:
        if _worker_process is not None and _worker_process.poll() is None:
            return True  # Already running

        # Start the worker process
        if not _start_worker():
            return False

        # Start the async message reader thread
        _shutdown_event.clear()
        _thread = threading.Thread(target=_async_worker_entry, daemon=True)
        _thread.start()
        return True


def stop_bridge() -> None:
    """Gracefully stop the SER worker and cleanup."""
    global _worker_process

    with _worker_lock:
        _shutdown_event.set()
        _stop_worker()
        # Clear pending requests
        with _pending_lock:
            _pending_requests.clear()
        _worker_process = None


def is_worker_running() -> bool:
    """Check if the SER worker process is currently running."""
    with _worker_lock:
        return _worker_process is not None and _worker_process.poll() is None


def blocking_infer(audio_path: str, timeout: float = 10.0) -> Dict[str, Any]:
    """Blocking SER inference — run the worker request synchronously."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(infer_emotion(audio_path))
    finally:
        loop.close()