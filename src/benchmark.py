import argparse
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from model_provider import build_chat_model


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""
    if not expected:
        return 1.0
    match_count = sum(1 for exp in expected if exp.lower() in answer.lower())
    ratio = match_count / len(expected)
    if ratio >= 0.99:
        return 1.0
    elif ratio >= 0.49:
        return 0.5
    else:
        return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Add a lightweight quality score for offline mode."""
    if not answer:
        return 0.0
    score = 0.0

    # 1. Length/Conciseness check
    word_count = len(answer.split())
    if 5 <= word_count <= 80:
        score += 0.3
    elif word_count <= 150:
        score += 0.2

    # 2. Structure check (bullets/newlines/style formatting)
    if "-" in answer or "*" in answer or "\n" in answer or "bullet" in answer:
        score += 0.3

    # 3. Content check (example or trade-off words)
    content_keywords = [
        "ví dụ",
        "ví dụ thực tế",
        "trade-off",
        "đánh đổi",
        "chẳng hạn",
        "như",
    ]
    if any(kw in answer.lower() for kw in content_keywords):
        score += 0.4
    else:
        score += 0.2

    return min(1.0, score)


def run_agent_benchmark(
    agent_name: str,
    agent,
    conversations: list[dict[str, Any]],
    config,
    show_progress: bool = False,
) -> BenchmarkRow:
    """Evaluate one agent over many conversations."""
    total_agent_tokens = 0
    total_prompt_tokens = 0
    total_recall_score = 0.0
    total_quality_score = 0.0
    total_compactions = 0
    recall_questions_count = 0
    user_ids = set()
    request_number = 0
    request_count = sum(
        len(conv["turns"]) + len(conv["recall_questions"]) for conv in conversations
    )

    def report(label: str) -> None:
        nonlocal request_number
        request_number += 1
        if show_progress:
            print(
                f"[{agent_name}] request {request_number}/{request_count}: {label}",
                flush=True,
            )

    for conv in conversations:
        conv_id = conv["id"]
        user_id = conv["user_id"]
        user_ids.add(user_id)
        turns = conv["turns"]
        recall_questions = conv["recall_questions"]

        # Feed all turns to the agent
        for turn_index, turn in enumerate(turns, start=1):
            report(f"{conv_id} turn {turn_index}/{len(turns)}")
            agent.reply(user_id=user_id, thread_id=conv_id, message=turn)

        total_agent_tokens += agent.token_usage(conv_id)
        total_prompt_tokens += agent.prompt_token_usage(conv_id)
        total_compactions += agent.compaction_count(conv_id)

        # Ask recall questions in fresh threads
        for idx, rq in enumerate(recall_questions):
            report(f"{conv_id} recall {idx + 1}/{len(recall_questions)}")
            recall_thread_id = f"{conv_id}-recall-{idx}"
            question = rq["question"]
            expected = rq["expected_contains"]

            reply_dict = agent.reply(
                user_id=user_id, thread_id=recall_thread_id, message=question
            )
            answer = reply_dict["content"]

            total_agent_tokens += reply_dict.get("tokens", 0)
            total_prompt_tokens += reply_dict.get("prompt_tokens", 0)

            score = recall_points(answer, expected)
            quality = heuristic_quality(answer, expected)

            total_recall_score += score
            total_quality_score += quality
            recall_questions_count += 1

    avg_recall = (
        total_recall_score / recall_questions_count
        if recall_questions_count > 0
        else 1.0
    )
    avg_quality = (
        total_quality_score / recall_questions_count
        if recall_questions_count > 0
        else 1.0
    )

    memory_growth = 0
    for uid in user_ids:
        if hasattr(agent, "memory_file_size"):
            memory_growth += agent.memory_file_size(uid)

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Print a markdown table or tabulated output."""
    from tabulate import tabulate

    table_data = []
    for r in rows:
        table_data.append(
            [
                r.agent_name,
                r.agent_tokens_only,
                r.prompt_tokens_processed,
                f"{r.recall_score * 100:.1f}%",
                f"{r.response_quality * 100:.1f}%",
                f"{r.memory_growth_bytes} bytes",
                r.compactions,
            ]
        )
    headers = [
        "Agent Name",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark both memory agents.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline",
        action="store_true",
        help="Use deterministic local responses even when an API key is set.",
    )
    mode.add_argument(
        "--online",
        action="store_true",
        help="Require the configured API key and call the live model.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Send one small request to verify the configured API, then exit.",
    )
    return parser.parse_args()


def request_count(conversations: list[dict[str, Any]]) -> int:
    return sum(
        len(conv["turns"]) + len(conv["recall_questions"]) for conv in conversations
    )


def run_smoke_test(config) -> None:
    if not config.model.api_key:
        raise SystemExit("Smoke test requires an API key for the selected provider.")
    print(
        f"Testing {config.model.provider} ({config.model.model_name}) "
        f"with a {config.model.timeout_seconds:g}s timeout...",
        flush=True,
    )
    response = build_chat_model(config.model).invoke("Reply with exactly: API_OK")
    print(f"API smoke test passed. Response: {response.content}")


def main() -> None:
    """Run both benchmark suites."""
    args = parse_args()
    base_config = load_config(Path(__file__).resolve().parent.parent)
    if args.smoke:
        run_smoke_test(base_config)
        return
    benchmark_state = base_config.state_dir / "benchmark"
    if benchmark_state.exists():
        shutil.rmtree(benchmark_state)
    benchmark_state.mkdir(parents=True, exist_ok=True)
    config = replace(base_config, state_dir=benchmark_state)

    # Load both datasets from root/data
    standard_convs = load_conversations(config.data_dir / "conversations.json")
    stress_convs = load_conversations(config.data_dir / "advanced_long_context.json")

    # ------------------ ONLINE/OFFLINE DETECT ------------------
    if args.online and not config.model.api_key:
        raise SystemExit("Online mode requires an API key for the selected provider.")
    force_offline = args.offline or not bool(config.model.api_key)
    if args.offline:
        print(
            "Offline mode selected. Running deterministic rule-based benchmark "
            "without API calls.\n"
        )
    elif force_offline:
        print(
            "No API key detected. Running benchmark in OFFLINE mode using "
            "rule-based heuristics.\n"
        )
    else:
        total_requests = 2 * (
            request_count(standard_convs) + request_count(stress_convs)
        )
        print(
            f"API key detected. Running benchmark in ONLINE mode using provider: {config.model.provider} ({config.model.model_name}).\n"
        )
        print(
            f"Full online benchmark will send approximately {total_requests} "
            "sequential API requests. Use --smoke for a one-request check.\n",
            flush=True,
        )

    # ------------------ STANDARD BENCHMARK ------------------
    print("=== Running Standard Benchmark ===")

    # Run Baseline Agent (Standard)
    profiles_dir = benchmark_state / "profiles"
    if profiles_dir.exists():
        shutil.rmtree(profiles_dir)

    baseline_agent = BaselineAgent(config, force_offline=force_offline)
    baseline_row_std = run_agent_benchmark(
        "Baseline Agent",
        baseline_agent,
        standard_convs,
        config,
        show_progress=not force_offline,
    )

    # Run Advanced Agent (Standard)
    if profiles_dir.exists():
        shutil.rmtree(profiles_dir)

    advanced_agent = AdvancedAgent(config, force_offline=force_offline)
    advanced_row_std = run_agent_benchmark(
        "Advanced Agent",
        advanced_agent,
        standard_convs,
        config,
        show_progress=not force_offline,
    )

    print("\nStandard Benchmark Results:")
    print(format_rows([baseline_row_std, advanced_row_std]))
    print()

    # ------------------ STRESS BENCHMARK ------------------
    print("=== Running Long-Context Stress Benchmark ===")

    # Run Baseline Agent (Stress)
    if profiles_dir.exists():
        shutil.rmtree(profiles_dir)

    baseline_agent_stress = BaselineAgent(config, force_offline=force_offline)
    baseline_row_stress = run_agent_benchmark(
        "Baseline Agent",
        baseline_agent_stress,
        stress_convs,
        config,
        show_progress=not force_offline,
    )

    # Run Advanced Agent (Stress)
    if profiles_dir.exists():
        shutil.rmtree(profiles_dir)

    advanced_agent_stress = AdvancedAgent(config, force_offline=force_offline)
    advanced_row_stress = run_agent_benchmark(
        "Advanced Agent",
        advanced_agent_stress,
        stress_convs,
        config,
        show_progress=not force_offline,
    )

    print("\nLong-Context Stress Benchmark Results:")
    print(format_rows([baseline_row_stress, advanced_row_stress]))
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(
            "\nBenchmark cancelled by user. Partial results were not reported. "
            "Run with --smoke to verify the API or --offline for fast results."
        )
