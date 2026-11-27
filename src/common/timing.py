"""Wall-clock timing helpers: a ``Timer`` context manager and a JSON writer."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional


class Timer:
    """``with Timer() as t: ...`` then ``t.seconds``. Also usable with ``start()`` / ``stop()``."""

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self._stop: Optional[float] = None

    def start(self) -> "Timer":
        self._start = time.perf_counter()
        self._stop = None
        return self

    def stop(self) -> float:
        if self._start is None:
            raise RuntimeError("Timer.stop() called before start()")
        self._stop = time.perf_counter()
        return self.seconds

    @property
    def seconds(self) -> float:
        if self._start is None:
            return 0.0
        end = self._stop if self._stop is not None else time.perf_counter()
        return end - self._start

    def __enter__(self) -> "Timer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def write_json(path, payload: Dict[str, object]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return out
