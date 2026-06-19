# Running the Lab on Windows

Run all commands from the repository root.

## 1. Create the environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Python 3.11 or newer is required. If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Configure the model

Create your local configuration from the committed template:

```powershell
Copy-Item .env.example .env
```

For a custom OpenAI-compatible endpoint, edit `.env` and define:

```dotenv
LLM_PROVIDER=custom
LLM_MODEL=your-model-name
CUSTOM_BASE_URL=https://your-endpoint/v1
CUSTOM_API_KEY=your-api-key
```

Do not commit `.env`; it is already listed in `.gitignore`.

## 3. Run tests

```powershell
python -m pytest -q
```

Expected result: all 11 tests pass.

## 4. Run the deterministic benchmark

```powershell
python src\benchmark.py --offline
```

This mode does not spend API quota. It is the recommended command for checking
memory behavior and reproducing the report in `RESULTS.md`.

## 5. Run with the real model

First verify the API with one request:

```powershell
python src\benchmark.py --smoke
```

Then, only if you need live benchmark numbers, run:

```powershell
python src\benchmark.py --online
```

The full run sends approximately 266 sequential API requests. Depending on the
provider, it can take tens of minutes and consume significant quota. Progress
is printed for every request. Use `Ctrl+C` to cancel cleanly.

Timeout and retry behavior can be configured in `.env`:

```dotenv
LLM_REQUEST_TIMEOUT_SECONDS=45
LLM_MAX_RETRIES=1
```

Generated benchmark profiles are isolated under `state/benchmark/`. Normal
profiles use `state/profiles/`. The entire `state/` directory is ignored by Git.

## Optional provider configuration

Set `LLM_PROVIDER` and the matching key:

| Provider | Required setting |
|---|---|
| `openai` | `OPENAI_API_KEY` |
| `custom` | `CUSTOM_API_KEY`, `CUSTOM_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `ollama` | `OLLAMA_BASE_URL` |

Memory guardrails can also be tuned in `.env`:

```dotenv
MEMORY_CONFIDENCE_THRESHOLD=0.75
MEMORY_DECAY_DAYS=90
```

Facts below the confidence threshold are not persisted. Facts older than the
decay window remain auditable on disk but are excluded from prompts and recall.
