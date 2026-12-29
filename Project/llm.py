"""LLM access: local Ollama client plus an offline mock for testing the pipeline."""
import json
import re
import time

import config


class OllamaLLM:
    def __init__(self):
        try:
            from ollama import Client
        except ImportError:
            raise SystemExit("The 'ollama' package is not installed. Run: pip install ollama")

        self._client = Client(host=config.OLLAMA_HOST)

    def _call(self, model, system, user, json_mode):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        kwargs = {
            "model": model,
            "messages": messages,
            "options": {"temperature": config.TEMPERATURE},
        }
        if json_mode:
            kwargs["format"] = "json"

        last = None
        for attempt in range(5):
            try:
                resp = self._client.chat(**kwargs)
                return (resp.message.content or "").strip()
            except Exception as exc:
                last = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(
            f"Ollama call failed after 5 attempts (host={config.OLLAMA_HOST}, model={model}): {last}"
        )

    def generate(self, system: str, user: str) -> str:
        """Plain text out so format regressions in a prompt are NOT hidden by JSON mode."""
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
    """Offline stand-in so you can test the whole pipeline without running Ollama.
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
        if "PROMPT ENGINEER" in system:
            fallback = config.PROMPTS_DIR / "support_v1.0.0.txt"
            if not fallback.exists():
                candidates = sorted(config.PROMPTS_DIR.glob("*.txt"))
                fallback = candidates[0] if candidates else None
            if fallback and fallback.exists():
                return "```\n" + fallback.read_text(encoding="utf-8") + "\n```"
            return "(mock improver) No prompt files found in prompts/."
        if "JUDGE EXPLAINER" in system:
            return "(mock judge explainer) I would re-apply the rubric to this case. Run Ollama for a genuine explanation."
        if "PROMPTGUARD ANALYST" in system:
            return f"(mock analyst) I received {len(user)} characters of test data. Run Ollama for a genuine answer."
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
    return MockLLM() if config.MOCK else OllamaLLM()
