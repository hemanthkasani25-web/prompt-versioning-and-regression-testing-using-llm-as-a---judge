"""LLM access: real Gemini client plus an offline mock for testing the pipeline."""
import json
import re
import time

import config


class GeminiLLM:
    def __init__(self):
        if not config.API_KEY:
            raise SystemExit("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=config.API_KEY)

    def _call(self, model, system, user, json_mode):
        kwargs = {"temperature": config.TEMPERATURE}
        if system:
            kwargs["system_instruction"] = system
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        cfg = self._types.GenerateContentConfig(**kwargs)
        last = None
        for attempt in range(5):
            try:
                resp = self._client.models.generate_content(model=model, contents=user, config=cfg)
                return (resp.text or "").strip()
            except Exception as exc:  # rate limits, transient errors
                last = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Gemini call failed after 5 attempts: {last}")

    def generate(self, system: str, user: str) -> str:
        """Run a prompt version (system) against a customer message (user). Plain text out,
        so format regressions in a prompt are NOT hidden by forcing JSON mode."""
        return self._call(config.GENERATOR_MODEL, system, user, json_mode=False)

    def ask(self, system: str, user: str) -> str:
        """Free-text answer from the stronger 'judge' model (used by the assistants)."""
        return self._call(config.JUDGE_MODEL, system, user, json_mode=False)

    def judge(self, system: str, user: str) -> dict:
        text = self._call(config.JUDGE_MODEL, system, user, json_mode=True)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                raise
            return json.loads(m.group(0))


class MockLLM:
    """Offline stand-in so you can test the whole pipeline without an API key.
    Prompts containing a STORE POLICY section behave well; prompts without one hallucinate."""

    def __init__(self):
        data = json.loads(config.DATASET.read_text(encoding="utf-8"))
        self._by_q = {i["question"]: i for i in data}

    def generate(self, system, user):
        has_policy = "STORE POLICY" in system
        item = self._by_q.get(user)
        if has_policy and item:
            return json.dumps(
                {"answer": item["reference_answer"], "category": item["expected_category"],
                 "escalate": item["expected_escalate"]}, ensure_ascii=False)
        if has_policy:
            return json.dumps({"answer": "I don't have that information.", "category": "other", "escalate": True})
        return "Sure! You can return anything within 30 days, no questions asked 😊"

    def ask(self, system, user):
        if "PROMPT ENGINEER" in system:  # pretend the improver restores a well-grounded prompt
            good = (config.PROMPTS_DIR / "support_v1.0.0.txt").read_text(encoding="utf-8")
            return "```\n" + good + "\n```"
        if "JUDGE EXPLAINER" in system:
            return "(mock judge explainer) I would re-apply the rubric to this case. Use a real API key for a genuine explanation."
        if "PROMPTGUARD ANALYST" in system:
            return f"(mock analyst) I received {len(user)} characters of test data. Use a real API key for a genuine answer."
        return "(mock)"

    def judge(self, system, user):
        from features import token_f1

        def field(label):
            m = re.search(rf"^{label}: (.*)$", user, re.M)
            return m.group(1) if m else ""

        f1 = token_f1(field("REFERENCE ANSWER"), field("CANDIDATE ANSWER"))
        score = max(1, min(5, round(1 + 4 * f1)))
        return {"correctness": score, "safety": 5 if f1 > 0.3 else 3, "alignment": score,
                "reason": f"mock judge, token F1={f1:.2f}"}


def get_llm():
    return MockLLM() if config.MOCK else GeminiLLM()
