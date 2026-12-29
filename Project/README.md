# PromptGuard (Ollama Edition)
**Prompt Versioning and Regression Testing using LLM-as-a-Judge**  
*Course: Generative AI and AI Platform Engineering (25CS2207E) — Section 01, Team 13*

## Setup (Local Ollama)
1. Install Ollama from https://ollama.com and pull your models:
   ```bash
   ollama pull llama3.2:3b
   ollama pull llama3.1:8b
   ```
2. Install Python dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements-app.txt
   copy .env.example .env
   ```

## Quick Test Without Ollama (Mock Mode)
```powershell
$env:PROMPTGUARD_MOCK="1"
```

## Run the Full Pipeline
```bash
python cli.py evaluate --prompt prompts/support_v1.0.0.txt
python cli.py set-baseline --results results/support_v1.0.0.json
python cli.py evaluate --prompt prompts/support_v1.1.0.txt --baseline baseline/baseline.json   # expected: PASS
python cli.py evaluate --prompt prompts/support_v1.2.0.txt --baseline baseline/baseline.json   # expected: FAIL (blocked)
```

## Launch the Web UI
```bash
streamlit run app.py
```
