"""NumPy-aware JSON serialization utilities.

Provides safe conversion of NumPy scalar and array types to Python native
types compatible with orjson and the standard json module.  Handles the
following types:

- numpy.floating  --> Python float (NaN/Inf become None)
- numpy.integer   --> Python int
- numpy.bool_     --> Python bool
- numpy.ndarray   --> Python list (recursive conversion)
- Nested dictionaries and lists are handled recursively.
"""

from __future__ import annotations

import math
import orjson
from typing import Any


def _convert_scalar(obj: Any) -> Any:
    """Convert a single NumPy scalar to a Python native type.

    Returns the object unchanged if it is not a NumPy scalar.
    """
    import numpy as np

    if isinstance(obj, np.ndarray):
        # Handled at the container level via tolist()
        return obj.tolist()

    if isinstance(obj, np.floating):
        # Convert to Python float; NaN/Inf -> None
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    # Return unchanged for known Python types
    return obj


def _convert_container(obj: Any) -> Any:
    """Recursively convert NumPy types in a container.

    Handles dict, list, tuple.  Other objects are passed through
    _convert_scalar.
    """
    if isinstance(obj, dict):
        return {_convert_scalar(k): _convert_container(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_container(item) for item in obj]
    else:
        return _convert_scalar(obj)


def convert_for_orjson(obj: Any) -> Any:
    """Convert obj for safe orjson serialization.

    Recursively walks the data structure and replaces NumPy scalars/arrays
    with Python native equivalents.  NaN and Infinity become None so that
    orjson can produce valid JSON.

    This is the function to pass as ``orjson.default`` or to call prior to
    ``orjson.dumps`` when the data may contain NumPy types.
    """
    return _convert_container(obj)


def safe_orjson_dumps(obj: Any, **kwargs: Any) -> bytes:
    """Orjson-dump obj after converting NumPy types.

    This is a drop-in replacement for ``orjson.dumps`` when the object may
    contain NumPy scalars or arrays that orjson does not accept by default.

    Parameters
    ----------
    obj : Any
        The object to serialize.  Will be recursively converted before
        dumping.
    **kwargs : Any
        Additional arguments forwarded to ``orjson.dumps``.

    Returns
    -------
    bytes
        The JSON-encoded byte string.
    """
    converted = convert_for_orjson(obj)
    return orjson.dumps(converted, **kwargs)