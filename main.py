"""CLI entry point for Step 1 of the multi-agent research platform."""

from __future__ import annotations

import argparse
from pathlib import Path

from graph import run_research_pipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the multi-agent research pipeline on a CSV dataset."
    )
    parser.add_argument(
        "--question",
        required=True,
        help="Research question to investigate.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the input CSV file.",
    )
    parser.add_argument(
        "--output",
        default="report.md",
        help="Output Markdown report path (default: report.md).",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        help="LLM provider name: auto (groq if GROQ_API_KEY is set, else mock), groq, or mock.",
    )
    parser.add_argument(
        "--topic",
        default=None,
        help="Optional literature search topic (overrides --question for arXiv query).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Input CSV file not found: {args.data}")

    final_state = run_research_pipeline(
        question=args.question,
        data_path=args.data,
        output_path=args.output,
        provider_name=args.provider,
        literature_topic=args.topic,
    )
    print(f"Report written to {args.output}")
    print(f"Execution trace: {' -> '.join(final_state.get('execution_log', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
