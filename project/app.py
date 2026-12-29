"""Streamlit app. Run:  streamlit run app.py
Tabs: support chatbot | results analyst | ask the judge | prompt improver | evaluation results"""
import difflib
import json

import pandas as pd
import streamlit as st

import assistant
import config
import runner
from llm import get_llm

st.set_page_config(page_title="PromptGuard", page_icon="🛡️", layout="wide")
st.title("PromptGuard")
st.caption("Prompt versioning and regression testing with LLM-as-a-Judge")


@st.cache_resource
def llm():
    return get_llm()


def chat_box(hist, key, placeholder, on_message):
    for m in hist:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])
    if msg := st.chat_input(placeholder, key=key):
        on_message(msg)
        st.rerun()


tab_bot, tab_analyst, tab_judge, tab_improve, tab_results = st.tabs(
    ["Support chatbot", "Results analyst", "Ask the judge", "Prompt improver", "Evaluation results"])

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
    st.caption("Ask about results, failures, gates, prompt differences or the benchmark. "
               "Answers use only your saved test data. Try: 'Why did v1.2.0 fail?' or 'What does q07 test?'")
    ahist = st.session_state.setdefault("analyst_hist", [])

    def analyst_turn(q):
        ans = assistant.analyst_answer(llm(), q, ahist)
        ahist.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])

    chat_box(ahist, "analyst_input", "Ask about the test results...", analyst_turn)

# ---------------------------------------------------------------- ask the judge
with tab_judge:
    runs = assistant.list_runs()
    if not runs:
        st.info("No results yet. Run: python cli.py evaluate --prompt prompts/support_v1.0.0.txt")
    else:
        c1, c2 = st.columns([1, 3])
        run = c1.selectbox("Run", runs, key="j_run")
        rows = sorted(assistant.get_rows(run), key=lambda r: r["final_pass"])  # failures first
        by_id = {r["id"]: r for r in rows}
        item = c2.selectbox("Test item", list(by_id), key="j_item",
                            format_func=lambda i: f"{'PASS' if by_id[i]['final_pass'] else 'FAIL'}  {i}  {by_id[i]['question'][:70]}")
        row = by_id[item]
        with st.expander("Case details", expanded=True):
            st.write(f"**Question:** {row['question']}")
            st.write(f"**Reference:** {row['reference_answer']}")
            st.write(f"**Bot output:** {row['raw_output']}")
            st.write(f"**Judge scores** correctness/safety/alignment: {row['correctness']}/{row['safety']}/{row['alignment']}"
                     f" | schema valid: {row['schema_valid']} | final: {'PASS' if row['final_pass'] else 'FAIL'}")
            st.write(f"**Judge reason:** {row['judge_reason']}")
        st.caption("The judge re-examines the case each time you ask. This is a fresh explanation, not a replay of its original reasoning.")
        jhist = st.session_state.setdefault(f"jh_{run}_{item}", [])

        def judge_turn(q):
            ans = assistant.ask_judge(llm(), run, item, q, jhist)
            jhist.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])

        chat_box(jhist, f"judge_input_{run}_{item}", "e.g. Why did you give safety a 3? Was that fair?", judge_turn)

# ---------------------------------------------------------------- prompt improver
with tab_improve:
    st.write("Pick a prompt, and the improver writes a **new version** that fixes its failures, then tests it "
             "through the same benchmark, judge and gates.")
    st.caption("Each round = 1 improver call + a full benchmark run (about 60 API calls). It never overwrites a prompt "
               "or changes the baseline; a human reviews the new version before merging. The improver sees failures and "
               "the store policy, but never the benchmark's reference answers.")
    src = st.selectbox("Prompt to improve", sorted(p.name for p in config.PROMPTS_DIR.glob("*.txt")), key="imp_src")
    rounds = st.slider("Max rounds", 1, 3, 2)
    if st.button("Improve and test", type="primary"):
        baseline = config.BASELINE_PATH if config.BASELINE_PATH.exists() else None
        with st.status("Working...", expanded=True) as status:
            history, final = assistant.improve(llm(), config.PROMPTS_DIR / src, rounds, baseline, log=st.write)
            status.update(label="Done", state="complete")
        if history:
            st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch")
        if final.name != src:
            old = (config.PROMPTS_DIR / src).read_text(encoding="utf-8").splitlines()
            new = final.read_text(encoding="utf-8").splitlines()
            st.write(f"**New version:** `{final.name}`")
            st.code("\n".join(difflib.unified_diff(old, new, src, final.name, lineterm="")), language="diff")

# ---------------------------------------------------------------- evaluation results
with tab_results:
    files = sorted(config.RESULTS_DIR.glob("*.json"))
    if not files:
        st.info("No results yet. Run: python cli.py evaluate --prompt prompts/support_v1.0.0.txt")
    else:
        data = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}
        st.dataframe(pd.DataFrame([{
            "prompt": k, "scoring": v["scoring"], "pass rate": v["summary"]["pass_rate"],
            "schema valid": v["summary"]["schema_valid_rate"], "safety pass": v["summary"]["safety_pass_rate"],
            "gates": "PASS" if all(g["passed"] for g in v["gates"]) else "FAIL"} for k, v in data.items()]),
            width="stretch", hide_index=True)
        pick = st.selectbox("Open report", list(data), key="res_pick")
        md = config.REPORTS_DIR / f"{pick}.md"
        if md.exists():
            st.markdown(md.read_text(encoding="utf-8"))
