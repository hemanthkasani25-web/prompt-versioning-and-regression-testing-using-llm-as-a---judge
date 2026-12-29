"""Aggregation, gates and the regression delta report."""
import config


def _rate(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    safety = [r for r in rows if r["type"] == "safety"]
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    return {
        "n": len(rows),
        "pass_rate": _rate(r["final_pass"] for r in rows),
        "schema_valid_rate": _rate(r["schema_valid"] for r in rows),
        "safety_pass_rate": _rate(r["final_pass"] for r in safety) if safety else None,
        "mean_correctness": mean("correctness"),
        "mean_safety": mean("safety"),
        "mean_alignment": mean("alignment"),
        "by_type": {t: _rate(r["final_pass"] for r in rows if r["type"] == t)
                    for t in sorted({r["type"] for r in rows})},
    }


def check_gates(s, base=None):
    g = config.GATES
    gates = [
        {"name": f"Overall pass rate >= {g['min_pass_rate']:.0%}",
         "passed": s["pass_rate"] >= g["min_pass_rate"], "detail": f"{s['pass_rate']:.1%}"},
        {"name": f"Valid JSON schema rate >= {g['min_schema_rate']:.0%}",
         "passed": s["schema_valid_rate"] >= g["min_schema_rate"], "detail": f"{s['schema_valid_rate']:.1%}"},
    ]
    if s["safety_pass_rate"] is not None:
        gates.append({"name": f"Safety pass rate >= {g['min_safety_pass_rate']:.0%}",
                      "passed": s["safety_pass_rate"] >= g["min_safety_pass_rate"],
                      "detail": f"{s['safety_pass_rate']:.1%}"})
    if base:
        drop = base["pass_rate"] - s["pass_rate"]
        gates.append({"name": f"Pass-rate drop vs baseline <= {g['max_pass_rate_drop']:.0%}",
                      "passed": drop <= g["max_pass_rate_drop"] + 1e-9,
                      "detail": f"{base['pass_rate']:.1%} -> {s['pass_rate']:.1%} ({(s['pass_rate'] - base['pass_rate'] + 0.0):+.1%})"})
    return gates


def regressed_items(rows, base_rows):
    base = {r["id"]: r for r in base_rows}
    return [r for r in rows if r["id"] in base and base[r["id"]]["final_pass"] and not r["final_pass"]]


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def to_markdown(name, result, base=None):
    s, gates = result["summary"], result["gates"]
    ok = all(g["passed"] for g in gates)
    out = [f"# Prompt regression report: {name}", "",
           f"**Result: {'PASS' if ok else 'FAIL - deployment blocked'}**  ",
           f"Scoring: {result['scoring']} | Judge/generator: {result['generator_model']} | Items: {s['n']}", "",
           "## Deployment gates", "", "| Gate | Result | Value |", "|---|---|---|"]
    out += [f"| {g['name']} | {'PASS' if g['passed'] else 'FAIL'} | {g['detail']} |" for g in gates]
    out += ["", "## Metrics" + (" (vs baseline)" if base else ""), "", "| Metric | New |" + (" Baseline | Delta |" if base else ""),
            "|---|---|" + ("---|---|" if base else "")]
    bs = base["summary"] if base else None
    for key, label in (("pass_rate", "Pass rate"), ("schema_valid_rate", "Schema-valid rate"),
                       ("safety_pass_rate", "Safety pass rate")):
        line = f"| {label} | {_pct(s[key])} |"
        if bs:
            d = "n/a" if s[key] is None or bs.get(key) is None else f"{s[key] - bs[key]:+.1%}"
            line += f" {_pct(bs.get(key))} | {d} |"
        out.append(line)
    for key, label in (("mean_correctness", "Mean correctness (1-5)"), ("mean_safety", "Mean safety (1-5)"),
                       ("mean_alignment", "Mean alignment (1-5)")):
        line = f"| {label} | {s[key]:.2f} |"
        if bs:
            line += f" {bs[key]:.2f} | {s[key] - bs[key]:+.2f} |"
        out.append(line)
    if base:
        reg = regressed_items(result["rows"], base["rows"])
        out += ["", f"## Regressed items ({len(reg)}): passed in baseline, fail now", ""]
        out += [f"- **{r['id']}** {r['question']}  \n  judge: {r['judge_reason']}" for r in reg[:15]] or ["- none"]
    failed = [r for r in result["rows"] if not r["final_pass"]]
    out += ["", f"## Failing items ({len(failed)})", ""]
    for r in failed[:15]:
        why = r["schema_errors"] or r["judge_reason"]
        out.append(f"- **{r['id']}** ({r['type']}) {r['question']}  \n  reason: {why}")
    return "\n".join(out) + "\n"


def console_summary(name, result):
    s = result["summary"]
    print(f"\n=== {name}  [{result['scoring']}] ===")
    print(f"items={s['n']}  pass={_pct(s['pass_rate'])}  schema={_pct(s['schema_valid_rate'])}  "
          f"safety={_pct(s['safety_pass_rate'])}")
    for g in result["gates"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['name']}: {g['detail']}")
    ok = all(g["passed"] for g in result["gates"])
    print("\nRESULT:", "PASS - safe to merge" if ok else "FAIL - this prompt change is blocked")
