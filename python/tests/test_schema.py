from __future__ import annotations

from llm_router.schema import validate_items_output


def test_validate_items_output_valid() -> None:
    obj = {
        "items": [
            {"id": "a", "score": 1, "label": "one"},
            {"id": "b", "score": 2.5, "label": "two"},
        ]
    }
    assert validate_items_output(obj) == []


def test_validate_items_output_invalid() -> None:
    assert validate_items_output({}) == ["Missing or invalid 'items' list"]
    errors = validate_items_output({"items": [{"id": 1, "score": "x", "label": 3}]})
    assert any("id must be string" in e for e in errors)
    assert any("score must be number" in e for e in errors)
    assert any("label must be string" in e for e in errors)
