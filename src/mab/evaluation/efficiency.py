"""CPU cost measurement for E6.

A monitoring system that cannot run on ordinary hardware will not be used, so
the cost of each stage is reported as a first-class result: milliseconds per
clip, the real-time factor, and peak memory, with the CPU model recorded.
"""

from __future__ import annotations

import platform
import time
import tracemalloc
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Timing:
    """Cost of one pipeline stage over one clip."""

    stage: str
    wall_ms: float
    cpu_ms: float
    peak_memory_mb: float
    clip_seconds: float | None = None

    @property
    def real_time_factor(self) -> float | None:
        """Processing time divided by clip duration; below 1.0 is faster than real time."""
        if not self.clip_seconds:
            return None
        return self.wall_ms / 1000.0 / self.clip_seconds

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"real_time_factor": self.real_time_factor}


def measure(
    stage: str, fn: Callable[[], Any], *, clip_seconds: float | None = None
) -> tuple[Any, Timing]:
    """Run ``fn`` once and return its result with the measured cost."""
    tracemalloc.start()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        result = fn()
    finally:
        wall = (time.perf_counter() - wall_start) * 1000.0
        cpu = (time.process_time() - cpu_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return result, Timing(stage, wall, cpu, peak / 1024**2, clip_seconds)


@contextmanager
def timed(stage: str, sink: list[Timing], *, clip_seconds: float | None = None):  # noqa: ANN201
    """Context manager form of :func:`measure`, appending the timing to ``sink``."""
    tracemalloc.start()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        wall = (time.perf_counter() - wall_start) * 1000.0
        cpu = (time.process_time() - cpu_start) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sink.append(Timing(stage, wall, cpu, peak / 1024**2, clip_seconds))


def machine_description() -> dict[str, str]:
    """Record the machine, so timings can be read in context."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }
    try:
        import psutil

        info["physical_cores"] = str(psutil.cpu_count(logical=False))
        info["logical_cores"] = str(psutil.cpu_count(logical=True))
    except ImportError:  # pragma: no cover - psutil is a hard dependency
        pass
    return info
