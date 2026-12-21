from __future__ import annotations

import pytest

from llm_router.retry import retry_with_backoff


def test_retry_succeeds_after_transient_failure() -> None:
    calls = {"count": 0}

    def flaky() -> str:
        calls["count"] += 1
        if calls["count"] < 2:
            raise RuntimeError("transient")
        return "ok"

    assert retry_with_backoff(flaky, retries=3, base_delay_s=0.0, max_delay_s=0.0) == "ok"
    assert calls["count"] == 2


def test_retry_raises_after_max_retries() -> None:
    def always_fail() -> str:
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="nope"):
        retry_with_backoff(always_fail, retries=2, base_delay_s=0.0, max_delay_s=0.0)
