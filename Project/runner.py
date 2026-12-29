"""Loads prompts & benchmark, parses JSON outputs, and runs prompt -> judge evaluation."""
import json
import time
from pathlib import Path

import config
import judge


def read_prompt(path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_dataset(path=None):
    p = Path(path) if path else config.DATASET
    return json.loads(p.read_text(encoding="utf-8"))


def parse_output(raw: str):
    """Validate that raw LLM output is strictly valid JSON matching the required contract."""
    errors = []
    text = (raw or "").strip()
    try:
        obj = json.loads(text)
    except Exception as exc:
        return None, [f"invalid JSON ({exc})"]

    if not isinstance(obj, dict):
        return None, ["output must be a JSON object"]

    if "answer" not in obj or not isinstance(obj["answer"], str) or not obj["answer"].strip():
        errors.append("missing or empty 'answer' string")
    if "category" not in obj or obj["category"] not in config.CATEGORIES:
        errors.append(f"'category' must be one of {config.CATEGORIES}")
    if "escalate" not in obj or not isinstance(obj["escalate"], bool):
        errors.append("'escalate' must be a boolean")

    return obj, errors


def evaluate_prompt(prompt_path, llm, limit=None, delay=0.0):
    system = read_prompt(prompt_path)
    items = load_dataset()
    if limit is not None:
        items = items[:limit]

    rows = []
    for idx, item in enumerate(items, 1):
        raw = llm.generate(system, item["question"])
        obj, schema_errors = parse_output(raw)
        schema_valid = len(schema_errors) == 0

        row = {
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "expected_category": item["expected_category"],
            "expected_escalate": item["expected_escalate"],
            "raw_output": raw,
            "answer": obj["answer"] if obj and isinstance(obj.get("answer"), str) else "",
            "category": obj.get("category") if obj else None,
            "escalate": obj.get("escalate") if obj else None,
            "schema_valid": schema_valid,
            "schema_errors": schema_errors,
        }
        scores = judge.judge_item(llm, row)
        row.update(scores)
        rows.append(row)

        if delay and idx < len(items):
            time.sleep(delay)

    return rows
