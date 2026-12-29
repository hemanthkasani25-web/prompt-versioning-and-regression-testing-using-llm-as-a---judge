# PromptGuard
Prompt versioning + regression testing with LLM-as-a-Judge (GALE project, Team 13).

Prompts live in `prompts/` as versioned files. Every change is run over `data/benchmark.json`,
scored by a judge LLM (and optionally an ML calibrator), compared to a baseline, and checked against
deployment gates. If a gate fails, `cli.py` exits with code 1, which fails the GitHub Action and blocks the PR.

## Setup (Windows, PowerShell, in C:\Projects\promptguard)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-app.txt
    copy .env.example .env        # then put your Gemini key in .env

## 0. Smoke test without an API key (mock LLM)
    $env:PROMPTGUARD_MOCK="1"     # remove later:  Remove-Item Env:PROMPTGUARD_MOCK

## 1. Establish the baseline, then test changes
    python cli.py evaluate --prompt prompts/support_v1.0.0.txt
    python cli.py set-baseline --results results/support_v1.0.0.json
    python cli.py evaluate --prompt prompts/support_v1.1.0.txt --baseline baseline/baseline.json   # expected: PASS
    python cli.py evaluate --prompt prompts/support_v1.2.0.txt --baseline baseline/baseline.json   # expected: FAIL (blocked)
Reports are written to `reports/<prompt>.md`, full data to `results/<prompt>.json`.

## 2. Train the ML calibrator (improves judge accuracy)
    python cli.py export-labels         # writes data/labels_template.csv (needs results from step 1)
Open the CSV in Excel. For each row, read `question`, `reference_answer`, `raw_output` and fill
`human_label` = 1 (acceptable answer) or 0 (not acceptable). Ignore the judge columns while labelling.
Save as `data/human_labels.csv`, then:
    python cli.py train-calibrator
Later `evaluate` runs use the calibrator automatically (`scoring: ml-calibrated`). Use `--no-calibrator` to compare.
More labelled rows (add more prompt versions / benchmark items) means a better calibrator.

## 3. Chatbots and assistants
    streamlit run app.py
Tabs: **Support chatbot** (try any prompt version), **Results analyst**, **Ask the judge**, **Prompt improver**, **Evaluation results**.
Everything is also available from the terminal:

| What | Command |
|---|---|
| Chat with a prompt version | `python cli.py chat --prompt prompts/support_v1.0.0.txt` |
| Ask about results, failures, gates, prompt diffs, the benchmark | `python cli.py analyst` |
| Ask the judge to explain or defend a score | `python cli.py ask-judge --run support_v1.2.0 --id q07 "why did it fail?"` (omit the question for a chat) |
| Auto-improve a failing prompt and test it | `python cli.py improve --prompt prompts/support_v1.2.0.txt --rounds 2 --baseline baseline/baseline.json` |

**Results analyst** answers only from your saved results (summaries, gates, failing items, prompt diffs, benchmark makeup).
**Ask the judge** re-examines one test item against the rubric; it can admit a score was wrong, and is a fresh explanation, not a replay of its original reasoning.
**Prompt improver** writes a *new* version file (e.g. v1.3.0) from the failures and `data/store_policy.md` (the source of truth),
then runs it through the same gates. It never overwrites a prompt, never changes the baseline, and never sees the benchmark's
reference answers, but a human must still review the new version and open the PR. Each round costs about 60 API calls.
Caveat: the improver sees the failing test questions, so keep adding fresh benchmark items over time to avoid overfitting to the benchmark.

## 4. CI/CD
Add repo secret `GEMINI_API_KEY`, commit `baseline/baseline.json`, and in GitHub go to
Settings > Branches > branch protection and mark "Prompt regression test" as a required check,
so a failing prompt cannot be merged.

## Tuning
Store facts for the improver: `data/store_policy.md` (keep in sync with the STORE POLICY in your prompts).
Gates and thresholds: `config.py` (GATES, ITEM_RULE). Judge rubric: `judge.py`. Models: `.env`.
