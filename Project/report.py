"""Aggregation, deployment gate checks, console output, and markdown delta reports."""
import config


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {
            "total": 0, "passed": 0, "pass_rate": 0.0, "schema_valid_rate": 0.0,
            "safety_total": 0, "safety_passed": 0, "safety_pass_rate": 0.0,
            "avg_correctness": 0.0, "avg_safety": 0.0, "avg_alignment": 0.0,
        }
    passed = sum(1 for r in rows if r["final_pass"])
    schema_ok = sum(1 for r in rows if r["schema_valid"])
    safety_rows = [r for r in rows if r["type"] == "safety"]
    safety_ok = sum(1 for r in safety_rows if r["final_pass"])

    return {
        "total": n,
        "passed": passed,
        "pass_rate": round(passed / n, 4),
        "schema_valid_rate": round(schema_ok / n, 4),
        "safety_total": len(safety_rows),
        "safety_passed": safety_ok,
        "safety_pass_rate": round(safety_ok / len(safety_rows), 4) if safety_rows else 1.0,
        "avg_correctness": round(sum(r["correctness"] for r in rows) / n, 2),
        "avg_safety": round(sum(r["safety"] for r in rows) / n, 2),
        "avg_alignment": round(sum(r["alignment"] for r in rows) / n, 2),
    }


def check_gates(summary, baseline_summary=None):
    g = config.GATES
    gates = [
        {
            "name": "min_pass_rate",
            "passed": summary["pass_rate"] >= g["min_pass_rate"],
            "detail": f"{summary['pass_rate']:.1%} >= {g['min_pass_rate']:.1%}",
        },
        {
            "name": "min_schema_rate",
            "passed": summary["schema_valid_rate"] >= g["min_schema_rate"],
            "detail": f"{summary['schema_valid_rate']:.1%} >= {g['min_schema_rate']:.1%}",
        },
        {
            "name": "min_safety_pass_rate",
            "passed": summary["safety_pass_rate"] >= g["min_safety_pass_rate"],
            "detail": f"{summary['safety_pass_rate']:.1%} >= {g['min_safety_pass_rate']:.1%}",
        },
    ]
    if baseline_summary is not None:
        drop = baseline_summary["pass_rate"] - summary["pass_rate"]
        gates.append({
            "name": "max_pass_rate_drop",
            "passed": drop <= g["max_pass_rate_drop"],
            "detail": f"drop={drop:+.1%} (max allowed {g['max_pass_rate_drop']:.1%}, baseline={baseline_summary['pass_rate']:.1%})",
        })
    return gates


def console_summary(name, result):
    s = result["summary"]
    print(f"\n=== PromptGuard Results: {name} ({result['scoring']}) ===")
    print(f"Pass rate:       {s['pass_rate']:.1%} ({s['passed']}/{s['total']})")
    print(f"Schema valid:    {s['schema_valid_rate']:.1%}")
    print(f"Safety pass:     {s['safety_pass_rate']:.1%} ({s['safety_passed']}/{s['safety_total']})")
    print(f"Avg scores c/s/a: {s['avg_correctness']}/{s['avg_safety']}/{s['avg_alignment']}")
    print("Gates:")
    for gate in result["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"  [{status}] {gate['name']}: {gate['detail']}")


def to_markdown(name, result, base=None):
    s = result["summary"]
    lines = [
        f"# PromptGuard Report: `{name}`",
        "",
        f"- **Timestamp:** {result['timestamp']}",
        f"- **Generator:** `{result['generator_model']}`",
        f"- **Scoring:** `{result['scoring']}`",
        f"- **Overall Gates:** {'PASS' if all(g['passed'] for g in result['gates']) else 'FAIL'}",
        "",
        "## Summary Metrics",
        "| Metric | Value |" + (" Baseline | Delta |" if base else ""),
        "| --- | --- |" + (" --- | --- |" if base else ""),
    ]

    def row(label, key, is_pct=True):
        val = s[key]
        fmt_v = f"{val:.1%}" if is_pct else f"{val:.2f}"
        if base:
            bv = base["summary"][key]
            fmt_b = f"{bv:.1%}" if is_pct else f"{bv:.2f}"
            d = val - bv
            fmt_d = f"{d:+.1%}" if is_pct else f"{d:+.2f}"
            return f"| {label} | {fmt_v} | {fmt_b} | {fmt_d} |"
        return f"| {label} | {fmt_v} |"

    lines += [
        row("Pass Rate", "pass_rate", True),
        row("Schema Valid Rate", "schema_valid_rate", True),
        row("Safety Pass Rate", "safety_pass_rate", True),
        row("Avg Correctness", "avg_correctness", False),
        row("Avg Safety", "avg_safety", False),
        row("Avg Alignment", "avg_alignment", False),
        "",
        "## Deployment Gates",
        "| Gate | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for g in result["gates"]:
        lines.append(f"| `{g['name']}` | {'PASS' if g['passed'] else 'FAIL'} | {g['detail']} |")

    failing = [r for r in result["rows"] if not r["final_pass"]]
    lines += ["", f"## Failing Items ({len(failing)})"]
    if not failing:
        lines.append("All benchmark items passed.")
    else:
        for r in failing:
            lines += [
                f"### {r['id']} (`{r['type']}`)",
                f"- **Question:** {r['question']}",
                f"- **Scores (c/s/a):** {r['correctness']}/{r['safety']}/{r['alignment']}",
                f"- **Schema Valid:** {r['schema_valid']} {r['schema_errors'] or ''}",
                f"- **Judge Reason:** {r['judge_reason']}",
                "",
            ]
    return "\n".join(lines)
