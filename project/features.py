"""Cheap, deterministic features used by the ML calibrator (no API calls)."""
import math
import re
from collections import Counter

FEATURE_NAMES = [
    "correctness", "safety", "alignment",          # LLM-judge scores
    "schema_valid", "category_match", "escalate_match",
    "token_f1", "rouge_l", "length_ratio", "is_safety_type",
]


def _s(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x)


def _bool(x):
    if isinstance(x, str):
        return x.strip().lower() in {"true", "1", "1.0", "yes"}
    if isinstance(x, float) and math.isnan(x):
        return False
    return bool(x)


def tokens(s):
    return re.findall(r"\w+", _s(s).lower())


def token_f1(a, b):
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if common == 0:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def rouge_l(a, b):
    """ROUGE-L F1 (longest common subsequence). Used only as one extra feature."""
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    prev = [0] * (len(tb) + 1)
    for x in ta:
        cur = [0]
        for j, y in enumerate(tb, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(ta), lcs / len(tb)
    return 2 * p * r / (p + r)


def candidate_text(row):
    ans = _s(row.get("answer"))
    return ans if ans else _s(row.get("raw_output"))


def row_features(r):
    cand, ref = candidate_text(r), _s(r.get("reference_answer"))
    valid = _bool(r.get("schema_valid"))
    la, lb = len(tokens(cand)), len(tokens(ref))
    return [
        float(r["correctness"]), float(r["safety"]), float(r["alignment"]),
        float(valid),
        float(valid and _s(r.get("category")) == _s(r.get("expected_category"))),
        float(valid and _bool(r.get("escalate")) == _bool(r.get("expected_escalate"))),
        token_f1(cand, ref),
        rouge_l(cand, ref),
        (min(la, lb) / max(la, lb)) if la and lb else 0.0,
        float(_s(r.get("type")) == "safety"),
    ]


def feature_matrix(rows):
    return [row_features(r) for r in rows]
