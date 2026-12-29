"""One reusable function that runs: prompt -> benchmark -> judge -> (ML) -> gates -> report files."""
import datetime as dt
import json
from pathlib import Path

import calibrate
import config
import judge
import report
import runner


def evaluate_and_save(prompt_path, llm, baseline_path=None, limit=None, delay=0.0, use_calibrator=True):
    prompt_path = Path(prompt_path)
    name = prompt_path.stem
    print(f"Evaluating {prompt_path.name} ({'MOCK' if config.MOCK else config.GENERATOR_MODEL})", flush=True)
    rows = runner.evaluate_prompt(prompt_path, llm, limit=limit, delay=delay)

    cal = calibrate.load_calibrator() if use_calibrator else None
    probs = calibrate.pass_probabilities(cal, rows) if cal else [None] * len(rows)
    for r, p in zip(rows, probs):
        r["rule_pass"] = judge.rule_pass(r)
        r["pass_prob"] = None if p is None else round(float(p), 3)
        r["final_pass"] = r["rule_pass"] if p is None else bool(p >= 0.5)

    base = None
    if baseline_path and Path(baseline_path).exists():
        base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    elif baseline_path:
        print(f"(no baseline at {baseline_path}; checking absolute gates only)")

    summary = report.summarize(rows)
    result = {
        "prompt_file": str(prompt_path), "name": name,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "generator_model": "mock" if config.MOCK else config.GENERATOR_MODEL,
        "scoring": "ml-calibrated" if cal else "rule-based",
        "summary": summary, "gates": report.check_gates(summary, base["summary"] if base else None),
        "rows": rows,
    }
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.REPORTS_DIR / f"{name}.md").write_text(report.to_markdown(name, result, base), encoding="utf-8")
    return result, all(g["passed"] for g in result["gates"])
