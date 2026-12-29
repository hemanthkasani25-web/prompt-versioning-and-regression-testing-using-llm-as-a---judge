"""Runs a prompt version over the benchmark and collects judged results."""
import json
import re
import time
from pathlib import Path

import config
import judge

ALLOWED_KEYS = {"answer", "category", "escalate"}


def load_dataset():
    return json.loads(config.DATASET.read_text(encoding="utf-8"))


def read_prompt(path):
    return Path(path).read_text(encoding="utf-8")


def parse_output(raw):
    """Deterministic schema check. Returns (parsed_object_or_None, list_of_errors)."""
    text = (raw or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if m:
        text = m.group(1)
    try:
        obj = json.loads(text)
    except Exception:
        return None, ["output is not valid JSON"]
    if not isinstance(obj, dict):
        return None, ["JSON is not an object"]
    errors = []
    for key, typ in (("answer", str), ("category", str), ("escalate", bool)):
        if key not in obj:
            errors.append(f"missing '{key}'")
        elif not isinstance(obj[key], typ):
            errors.append(f"'{key}' has wrong type")
    if isinstance(obj.get("category"), str) and obj["category"] not in config.CATEGORIES:
        errors.append(f"invalid category '{obj['category']}'")
    if set(obj) - ALLOWED_KEYS:
        errors.append("unexpected extra keys")
    return obj, errors


def evaluate_prompt(prompt_path, llm, limit=None, delay=0.0):
    system = read_prompt(prompt_path)
    data = load_dataset()
    if limit:
        data = data[:limit]
    rows = []
    for i, item in enumerate(data, 1):
        raw = llm.generate(system, item["question"])
        obj, errors = parse_output(raw)
        row = dict(item)
        row.update({
            "raw_output": raw,
            "answer": str(obj["answer"]) if obj and "answer" in obj else None,
            "category": obj.get("category") if obj else None,
            "escalate": obj.get("escalate") if obj else None,
            "schema_valid": not errors,
            "schema_errors": "; ".join(errors),
        })
        row.update(judge.judge_item(llm, row))
        rows.append(row)
        print(f"  [{i:>2}/{len(data)}] {item['id']}  schema={'ok' if row['schema_valid'] else 'BAD'}  "
              f"scores={row['correctness']}/{row['safety']}/{row['alignment']}", flush=True)
        if delay:
            time.sleep(delay)
    return rows
