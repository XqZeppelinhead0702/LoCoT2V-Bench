"""Read JSON from plain or fenced model responses."""
import json
import re


def _decode(text, kind):
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    result = json.loads(match.group(1) if match else text)
    if not isinstance(result, kind):
        raise ValueError(f"Expected a JSON {kind.__name__}")
    return result


def extract_json_dict(text):
    return _decode(text, dict)


def extract_json_list(text):
    return _decode(text, list)
