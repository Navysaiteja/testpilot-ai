"""Repeatable Agent & Harness Evaluation runner saving actual metrics to JSON.

Usage:
    python scripts/run_evaluation.py --mode offline --trials 3
    python scripts/run_evaluation.py --mode live --trials 3
"""

import argparse
import asyncio
from pathlib import Path

from testpilot.config import get_settings
from testpilot.evaluation import run_evaluation_suite


async def main_async(mode: str, trials: int, output_path: Path) -> None:
    settings = get_settings()
    if mode == "live":
        try:
            settings.require_gemini_api_key()
        except ValueError as exc:
            print(f"[LIVE MODE UNAVAILABLE] {exc}")
            print("Running offline benchmark (mode=offline_simulated) instead.\n")

    result = await run_evaluation_suite(
        settings=settings,
        mode=mode,
        num_trials=trials,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    print(f"Evaluation Mode: {result.mode} | Model: {result.model}")
    print(f"Saved JSON results to: {output_path}\n")

    print("=== Agent Evaluation (NovaShop Ground Truth: 4 Bugs) ===")
    for summary in result.agent_evaluation:
        print(
            f"- {summary.variant}: "
            f"Precision={summary.avg_precision:.2f}, "
            f"Recall={summary.avg_recall:.2f}, "
            f"F1={summary.avg_f1_score:.2f}, "
            f"FalsePositives={summary.total_false_positives}, "
            f"Coverage={summary.avg_coverage_rate:.2f}, "
            f"Completion={summary.task_completion_rate:.2f}, "
            f"AvgTokens={summary.avg_tokens}, "
            f"AvgDuration={summary.avg_duration_ms:.1f}ms"
        )

    h = result.harness_evaluation
    print(
        f"\n=== Harness Evaluation ({h.passed_checks}/{h.total_checks} passed, "
        f"rate={h.pass_rate:.2f}, {h.total_duration_ms:.1f}ms) ==="
    )
    for chk in h.checks:
        tag = "PASS" if chk.passed else "FAIL"
        print(f"  [{tag}] {chk.check_name} ({chk.category}, {chk.duration_ms:.1f}ms): {chk.detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TestPilot AI Evaluation Suite")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/evaluation_results.json"),
    )
    args = parser.parse_args()
    asyncio.run(main_async(args.mode, args.trials, args.output))


if __name__ == "__main__":
    main()
