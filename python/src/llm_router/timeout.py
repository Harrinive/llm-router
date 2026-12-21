from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import TypeVar

T = TypeVar("T")


def call_with_timeout(
    fn: Callable[[], T],
    *,
    default_timeout_s: float,
    provider: str,
) -> T:
    raw = os.environ.get("LLM_CALL_TIMEOUT_S", "").strip()
    timeout_s = float(raw) if raw else default_timeout_s
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
        try:
            return future.result(timeout=timeout_s)
        except TimeoutError as exc:
            raise RuntimeError(
                f"{provider} LLM call timed out after {timeout_s:.0f}s "
                f"(set LLM_CALL_TIMEOUT_S to adjust)."
            ) from exc
