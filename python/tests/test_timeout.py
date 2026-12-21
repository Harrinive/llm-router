from __future__ import annotations

import time

import pytest

from llm_router.timeout import call_with_timeout


def test_call_with_timeout_raises() -> None:
    def slow() -> str:
        time.sleep(0.2)
        return "late"

    with pytest.raises(RuntimeError, match="timed out"):
        call_with_timeout(slow, default_timeout_s=0.05, provider="Test")
