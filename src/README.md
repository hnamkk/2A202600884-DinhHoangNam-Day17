# Completed Lab

This folder contains the completed implementation of the memory-system lab.

- `BaselineAgent` keeps full history only inside one thread.
- `AdvancedAgent` combines short-term context, persistent profiles, and compact memory.
- The benchmark includes standard and long-context stress suites.
- The runtime supports `openai`, `custom`, `gemini`, `anthropic`, `ollama`, and `openrouter`.

Main entry points:

- Run tests: `python -m pytest -q`
- Offline benchmark: `python src/benchmark.py --offline`
- Live benchmark: `python src/benchmark.py --online`
- Setup details: see `RUNNING.md` at the repository root.
