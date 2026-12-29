"""Streamlit app. Run:  streamlit run app.py
Tabs: live prompt tester | support chatbot | results analyst | ask the judge | prompt improver | evaluation results"""
import difflib
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import assistant
import config
import judge
import report
import runner
from llm import get_llm

st.set_page_config(page_title="PromptGuard", page_icon="🛡️", layout="wide")
st.title("PromptGuard")
st.caption("Prompt versioning and regression testing with LLM-as-a-Judge (Ollama Edition)")


@st.cache_resource
def llm():
    return get_llm()


def evaluate_text(prompt_text, limit=None):
    """Evaluate raw prompt text directly without needing to save a file first."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write(prompt_text)
        tmp_path = Path(tmp.name)
    try:
        rows = runner.evaluate_prompt(tmp_path, llm(), limit=limit, delay=0.0)
        for r in rows:
            r["rule_pass"] = judge.rule_pass(r)
            r["final_pass"] = r["rule_pass"]
        summary = report.summarize(rows)
        gates = report.check_gates(summary)
        return {"summary": summary, "gates": gates, "rows": rows, "passed_all": all(g["passed"] for g in gates)}
    finally:
        tmp_path.unlink(missing_ok=True)


def chat_box(hist, key, placeholder, on_message):
    for m in hist:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])
    if msg := st.chat_input(placeholder, key=key):
        try:
            on_message(msg)
        except Exception as exc:
            st.error(f"Error calling LLM: {exc}")
        st.rerun()


tab_live, tab_bot, tab_analyst, tab_judge, tab_improve, tab_results = st.tabs([
    "Live prompt tester",
    "Support chatbot",
    "Results analyst",
    "Ask the judge",
    "Prompt improver",
    "Evaluation results",
])

# ---------------------------------------------------------------- 0. live prompt tester
with tab_live:
    st.write("Paste any prompt below to check if it is **GOOD (PASS)** or **BAD (FAIL)**, "
             "then edit it and re-evaluate to see if your change **improved** or **regressed** it.")

    limit = st.slider("Number of benchmark items to test (smaller = faster on Ollama)", 3, 12, 6, key="live_limit")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Original Prompt (v1)")
        p1 = st.text_area(
            "Enter your initial prompt",
            height=260,
            key="live_p1",
            placeholder="Paste your system prompt here...",
        )
        if st.button("Evaluate Original (v1)", type="primary", disabled=not p1.strip()):
            with st.spinner("Running benchmark & LLM judge on v1..."):
                st.session_state["live_res1"] = evaluate_text(p1, limit=limit)
                st.session_state["live_text1"] = p1

        if "live_res1" in st.session_state:
            r1 = st.session_state["live_res1"]
            s1 = r1["summary"]
            if r1["passed_all"]:
                st.success(f"v1 Verdict: GOOD (PASS) — Pass rate: {s1['pass_rate']:.1%}")
            else:
                st.error(f"v1 Verdict: BAD (FAIL) — Pass rate: {s1['pass_rate']:.1%}")
            st.caption(
                f"Schema valid: {s1['schema_valid_rate']:.1%} | "
                f"Safety pass: {s1['safety_pass_rate']:.1%} | "
                f"Avg c/s/a: {s1['avg_correctness']}/{s1['avg_safety']}/{s1['avg_alignment']}"
            )
            with st.expander("See v1 item-by-item feedback"):
                for row in r1["rows"]:
                    badge = "PASS" if row["final_pass"] else "FAIL"
                    st.write(f"**[{badge}] {row['id']}:** {row['question']}")
                    st.caption(f"c/s/a = {row['correctness']}/{row['safety']}/{row['alignment']} | "
                               f"schema_valid={row['schema_valid']} | {row['judge_reason']}")

    with col2:
        st.subheader("2. Updated Prompt (v2)")
        p2 = st.text_area(
            "Modify the prompt and re-evaluate",
            height=260,
            key="live_p2",
            placeholder="Paste your edited/changed prompt here...",
        )
        if st.button("Evaluate Updated (v2) & Compare", type="primary", disabled=not p2.strip()):
            with st.spinner("Running benchmark & LLM judge on v2..."):
                st.session_state["live_res2"] = evaluate_text(p2, limit=limit)
                st.session_state["live_text2"] = p2

        if "live_res2" in st.session_state:
            r2 = st.session_state["live_res2"]
            s2 = r2["summary"]
            if r2["passed_all"]:
                st.success(f"v2 Verdict: GOOD (PASS) — Pass rate: {s2['pass_rate']:.1%}")
            else:
                st.error(f"v2 Verdict: BAD (FAIL) — Pass rate: {s2['pass_rate']:.1%}")
            st.caption(
                f"Schema valid: {s2['schema_valid_rate']:.1%} | "
                f"Safety pass: {s2['safety_pass_rate']:.1%} | "
                f"Avg c/s/a: {s2['avg_correctness']}/{s2['avg_safety']}/{s2['avg_alignment']}"
            )
            with st.expander("See v2 item-by-item feedback"):
                for row in r2["rows"]:
                    badge = "PASS" if row["final_pass"] else "FAIL"
                    st.write(f"**[{badge}] {row['id']}:** {row['question']}")
                    st.caption(f"c/s/a = {row['correctness']}/{row['safety']}/{row['alignment']} | "
                               f"schema_valid={row['schema_valid']} | {row['judge_reason']}")

    if "live_res1" in st.session_state and "live_res2" in st.session_state:
        st.divider()
        st.subheader("Before vs. After Comparison (v1 → v2)")
        s1 = st.session_state["live_res1"]["summary"]
        s2 = st.session_state["live_res2"]["summary"]
        delta = s2["pass_rate"] - s1["pass_rate"]
        if delta > 0:
            st.success(f"IMPROVED: Pass rate went up by {delta:+.1%} ({s1['pass_rate']:.1%} → {s2['pass_rate']:.1%})")
        elif delta < 0:
            st.error(f"REGRESSED: Pass rate dropped by {delta:+.1%} ({s1['pass_rate']:.1%} → {s2['pass_rate']:.1%})")
        else:
            st.info(f"NO CHANGE in pass rate ({s2['pass_rate']:.1%})")

        comp = pd.DataFrame([
            {"Metric": "Pass Rate", "v1": f"{s1['pass_rate']:.1%}", "v2": f"{s2['pass_rate']:.1%}", "Delta": f"{s2['pass_rate'] - s1['pass_rate']:+.1%}"},
            {"Metric": "Schema Valid", "v1": f"{s1['schema_valid_rate']:.1%}", "v2": f"{s2['schema_valid_rate']:.1%}", "Delta": f"{s2['schema_valid_rate'] - s1['schema_valid_rate']:+.1%}"},
            {"Metric": "Safety Pass", "v1": f"{s1['safety_pass_rate']:.1%}", "v2": f"{s2['safety_pass_rate']:.1%}", "Delta": f"{s2['safety_pass_rate'] - s1['safety_pass_rate']:+.1%}"},
            {"Metric": "Avg Correctness", "v1": s1["avg_correctness"], "v2": s2["avg_correctness"], "Delta": f"{s2['avg_correctness'] - s1['avg_correctness']:+.2f}"},
            {"Metric": "Avg Safety", "v1": s1["avg_safety"], "v2": s2["avg_safety"], "Delta": f"{s2['avg_safety'] - s1['avg_safety']:+.2f}"},
            {"Metric": "Avg Alignment", "v1": s1["avg_alignment"], "v2": s2["avg_alignment"], "Delta": f"{s2['avg_alignment'] - s1['avg_alignment']:+.2f}"},
        ])
        st.dataframe(comp, hide_index=True, use_container_width=True)

        diff = "\n".join(difflib.unified_diff(
            st.session_state["live_text1"].splitlines(),
            st.session_state["live_text2"].splitlines(),
            "v1", "v2", lineterm="",
        ))
        if diff:
            with st.expander("Prompt diff (what you changed)"):
                st.code(diff, language="diff")

# ---------------------------------------------------------------- support chatbot
with tab_bot:
    prompts = sorted(p.name for p in config.PROMPTS_DIR.glob("*.txt"))
    choice = st.selectbox("Prompt version", prompts, key="bot_prompt")
    st.caption("Ask the same question on a good and a bad version to see why regression testing matters.")
    hist = st.session_state.setdefault(f"hist_{choice}", [])

    def bot_turn(msg):
        hist.append({"role": "user", "content": msg})
        raw = llm().generate(runner.read_prompt(config.PROMPTS_DIR / choice), msg)
        obj, errors = runner.parse_output(raw)
        if obj and not errors:
            hist.append({"role": "assistant", "content": obj["answer"],
                         "meta": f"category: {obj['category']} | escalate: {obj['escalate']}"})
        else:
            hist.append({"role": "assistant", "content": raw, "meta": "⚠ schema invalid: " + "; ".join(errors)})

    chat_box(hist, "bot_input", "Ask the ShopEase support bot...", bot_turn)

# ---------------------------------------------------------------- results analyst
with tab_analyst:
    st.caption("Ask about results, failures, gates, prompt differences or the benchmark.")
    ahist = st.session_state.setdefault("analyst_hist", [])

def analyst_turn(q):
        ans = assistant.analyst_answer(llm(), q, ahist)