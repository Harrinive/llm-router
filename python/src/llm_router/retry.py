from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def retry_with_backoff(
    func: Callable[[], T],
    retries: int = 3,
    base_delay_s: float = 1.0,
    max_delay_s: float = 10.0,
) -> T:
    """Retry transient failures with exponential backoff and jitter."""
    attempt = 0
    while True:
        try:
            return func()
        except Exception:
            if attempt >= retries:
                raise
            delay = min(max_delay_s, base_delay_s * (2**attempt))
            delay = delay + random.uniform(0.0, delay * 0.2)
            time.sleep(delay)
            attempt += 1
