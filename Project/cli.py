"""PromptGuard command line (Ollama Edition + GitOps Prompt Versioning).

  python cli.py list
  python cli.py diff --from support_v1.0.0 --to support_v1.1.0
  python cli.py rollback --to support_v1.0.0
  python cli.py evaluate --prompt prompts/support_v1.0.0.txt [--baseline baseline/baseline.json]
  python cli.py set-baseline --results results/support_v1.0.0.json
  python cli.py analyst
  python cli.py ask-judge --run support_v1.2.0 --id q07 ["why did it fail?"]
  python cli.py improve --prompt prompts/support_v1.2.0.txt --rounds 2 --baseline baseline/baseline.json
  python cli.py export-labels | train-calibrator
  python cli.py chat --prompt prompts/support_v1.0.0.txt
"""
import argparse
import difflib
import json
import shutil
import sys
from pathlib import Path

import config

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _repl(fn, banner):
    print(banner + " Type 'quit' to exit.\n")
    hist = []
    while True:
        try:
            q = input("You: ").strip()
        except EOFError:
            return 0
        if q.lower() in {"quit", "exit", ""}:
            return 0
        ans = fn(q, hist)
        print(f"\n{ans}\n")
        hist += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]


def cmd_list(a):
    reg = json.loads(config.REGISTRY_PATH.read_text(encoding="utf-8"))
    active = reg["active_production_version"]
    print(f"Active production version: {active}\n")
    for ver, meta in sorted(reg["versions"].items()):
        mark = " (ACTIVE)" if ver == active else ""
        print(f"  {ver:<16}{mark:<10} [{meta['status']}] {meta['description']}")
    return 0


def cmd_diff(a):
    reg = json.loads(config.REGISTRY_PATH.read_text(encoding="utf-8"))
    p_old = config.ROOT / reg["versions"][a.v_from]["file"]
    p_new = config.ROOT / reg["versions"][a.v_to]["file"]
    old_lines = p_old.read_text(encoding="utf-8").splitlines()
    new_lines = p_new.read_text(encoding="utf-8").splitlines()
    diff = "\n".join(difflib.unified_diff(old_lines, new_lines, fromfile=a.v_from, tofile=a.v_to, lineterm=""))
    print(diff or "(no differences)")
    return 0


def cmd_rollback(a):
    reg = json.loads(config.REGISTRY_PATH.read_text(encoding="utf-8"))
    if a.to not in reg["versions"]:
        raise SystemExit(f"Version '{a.to}' not found in prompts/registry.json")
    old = reg["active_production_version"]
    if old in reg["versions"] and reg["versions"][old]["status"] == "production":
        reg["versions"][old]["status"] = "archived"
    reg["active_production_version"] = a.to
    reg["versions"][a.to]["status"] = "production"
    config.REGISTRY_PATH.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print(f"Rolled back production version: {old} -> {a.to}")
    return 0


def cmd_evaluate(a):
    import pipeline, report
    from llm import get_llm

    result, ok = pipeline.evaluate_and_save(a.prompt, get_llm(), baseline_path=a.baseline, limit=a.limit,
                                            delay=a.delay, use_calibrator=not a.no_calibrator)
    report.console_summary(result["name"], result)
    print(f"Report: {config.REPORTS_DIR / (result['name'] + '.md')}")
    return 0 if ok else 1


def cmd_set_baseline(a):
    shutil.copyfile(a.results, config.BASELINE_PATH)
    print(f"Baseline set from {a.results} -> {config.BASELINE_PATH}")
    return 0


def cmd_chat(a):
    import runner
    from llm import get_llm

    llm, system = get_llm(), runner.read_prompt(a.prompt)
    print(f"Chatting with {Path(a.prompt).stem}. Type 'quit' to exit.\n")
    while True:
        try:
            msg = input("You: ").strip()
        except EOFError:
            return 0
        if msg.lower() in {"quit", "exit", ""}:
            return 0
        raw = llm.generate(system, msg)
        obj, errors = runner.parse_output(raw)
        if obj and not errors:
            print(f"Bot: {obj['answer']}\n     [category={obj['category']}, escalate={obj['escalate']}]\n")
        else:
            print(f"Bot (SCHEMA INVALID: {'; '.join(errors)}): {raw}\n")


def cmd_analyst(a):
    import assistant
    from llm import get_llm

    llm = get_llm()
    return _repl(lambda q, h: assistant.analyst_answer(llm, q, h),
                 "PromptGuard analyst: ask about results, failures, gates, prompt diffs or the benchmark.")


def cmd_ask_judge(a):
    import assistant
    from llm import get_llm

    llm = get_llm()
    try:
        assistant.validate_case(a.run, a.id)
        if a.question:
            print(assistant.ask_judge(llm, a.run, a.id, a.question))
            return 0
    except ValueError as e:
        raise SystemExit(str(e))
    return _repl(lambda q, h: assistant.ask_judge(llm, a.run, a.id, q, h),
                 f"Asking the judge about {a.run} / {a.id}.")


def cmd_improve(a):
    import assistant
    from llm import get_llm

    history, final = assistant.improve(get_llm(), a.prompt, rounds=a.rounds, baseline_path=a.baseline, delay=a.delay)
    print("\nImprovement history:")
    for h in history:
        print(f"  round {h['round']}: {h['from']} -> {h['to']}  passed={h['passed']}  pass_rate={h['pass_rate']}  ({h['note']})")
    if Path(final).stem != Path(a.prompt).stem:
        print(f"\nNew prompt: {final}\nReview it (git diff / open a PR). The baseline was NOT changed.")
    return 1 if history and not history[-1]["passed"] else 0


def main():
    p = argparse.ArgumentParser(prog="promptguard")
    p.add_argument("--mock", action="store_true", help="use the offline mock LLM (no Ollama server needed)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list all prompt versions in registry.json").set_defaults(fn=cmd_list)

    d = sub.add_parser("diff", help="show diff between two prompt versions")
    d.add_argument("--from", dest="v_from", required=True)
    d.add_argument("--to", dest="v_to", required=True)
    d.set_defaults(fn=cmd_diff)

    r = sub.add_parser("rollback", help="rollback active production version")
    r.add_argument("--to", required=True)
    r.set_defaults(fn=cmd_rollback)

    e = sub.add_parser("evaluate", help="run a prompt version through benchmark + judge + gates")
    e.add_argument("--prompt", required=True)
    e.add_argument("--baseline", default=None)
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--delay", type=float, default=0.0, help="seconds between items")
    e.add_argument("--no-calibrator", action="store_true")
    e.set_defaults(fn=cmd_evaluate)

    b = sub.add_parser("set-baseline", help="mark a results file as the approved baseline")
    b.add_argument("--results", required=True)
    b.set_defaults(fn=cmd_set_baseline)

    c = sub.add_parser("chat", help="terminal chatbot using a prompt version")
    c.add_argument("--prompt", required=True)
    c.set_defaults(fn=cmd_chat)

    sub.add_parser("analyst", help="chat about test results, failures and the benchmark").set_defaults(fn=cmd_analyst)

    j = sub.add_parser("ask-judge", help="ask the judge to explain/defend its scores for one test item")
    j.add_argument("--run", required=True, help="run name, e.g. support_v1.2.0")
    j.add_argument("--id", required=True, help="benchmark item id, e.g. q07")
    j.add_argument("question", nargs="?", default=None, help="omit to start an interactive chat")
    j.set_defaults(fn=cmd_ask_judge)

    i = sub.add_parser("improve", help="propose a better prompt version and test it through the gates")
    i.add_argument("--prompt", required=True)
    i.add_argument("--rounds", type=int, default=2)
    i.add_argument("--baseline", default=None)
    i.add_argument("--delay", type=float, default=0.0)
    i.set_defaults(fn=cmd_improve)

    sub.add_parser("export-labels", help="create the CSV you label by hand").set_defaults(
        fn=lambda a: __import__("calibrate").export_labels() or 0)
    sub.add_parser("train-calibrator", help="train the ML calibrator from human labels").set_defaults(
        fn=lambda a: __import__("calibrate").train() or 0)

    a = p.parse_args()
    if a.mock:
        config.MOCK = True
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()