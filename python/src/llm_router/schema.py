from __future__ import annotations


def validate_items_output(obj: dict) -> list[str]:
    errors: list[str] = []
    items = obj.get("items")
    if not isinstance(items, list):
        return ["Missing or invalid 'items' list"]

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"items[{i}] is not an object")
            continue
        if not isinstance(item.get("id"), str):
            errors.append(f"items[{i}].id must be string")
        if not isinstance(item.get("score"), (int, float)):
            errors.append(f"items[{i}].score must be number")
        if not isinstance(item.get("label"), str):
            errors.append(f"items[{i}].label must be string")
    return errors
