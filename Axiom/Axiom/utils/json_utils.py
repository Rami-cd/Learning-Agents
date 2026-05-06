from __future__ import annotations
import json
import re
from llm.base import JSONParseError

def extract_json_block(text: str) -> str:
    cleaned = text.strip()
    fenced_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    return cleaned


def safe_parse(text: str) -> dict:
    cleaned = extract_json_block(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JSONParseError(f"Failed to parse JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise JSONParseError("Parsed JSON must be an object.")

    return data


def validate_against_schema(data: dict, schema: dict) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "Data must be a JSON object."

    if not isinstance(schema, dict):
        return False, "Schema must be a dictionary."

    properties = schema.get("properties", {})
    required_fields = schema.get("required", [])

    for key in required_fields:
        if key not in data:
            return False, f"Missing required key: {key}"

    type_map = {
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
        "array": list,
        "object": dict,
    }

    for key, expected in properties.items():
        if key not in data:
            continue

        expected_type = expected.get("type")
        if expected_type not in type_map:
            continue

        value = data[key]
        python_type = type_map[expected_type]

        if expected_type == "integer":
            is_valid = isinstance(value, int) and not isinstance(value, bool)
        elif expected_type == "number":
            is_valid = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            is_valid = isinstance(value, python_type)

        if not is_valid:
            return (
                False,
                f"Key '{key}' expected type '{expected_type}' but received '{type(value).__name__}'",
            )

    return True, ""