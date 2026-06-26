from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DataConfig, ExperimentConfig, RuntimeConfig, TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mashi-English neural machine translation pipeline.")
    parser.add_argument("--train-path", required=True, type=Path)
    parser.add_argument("--validation-path", type=Path)
    parser.add_argument("--test-path", type=Path)
    parser.add_argument("--source-column", default="mashi")
    parser.add_argument("--target-column", default="english")
    parser.add_argument("--output-dir", default=Path("outputs"), type=Path)
    parser.add_argument("--checkpoint-dir", default=Path("checkpoints"), type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument("--learning-rate", default=1e-4, type=float)
    parser.add_argument("--max-length", default=128, type=int)
    parser.add_argument("--num-beams", default=4, type=int)
    parser.add_argument("--use-wandb", action="store_true")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("profile")

    zero_shot = subparsers.add_parser("zero-shot")
    zero_shot.add_argument("--models", nargs="+", default=None)

    fine_tune = subparsers.add_parser("fine-tune")
    fine_tune.add_argument("--model", choices=["nllb-full", "nllb-lora"], required=True)

    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--results-path", required=True, type=Path)
    analyze.add_argument("--direction", default="mashi_to_english")
    analyze.add_argument("--top-n", default=10, type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        data=DataConfig(
            train_path=args.train_path,
            validation_path=args.validation_path,
            test_path=args.test_path,
            source_column=args.source_column,
            target_column=args.target_column,
        ),
        runtime=RuntimeConfig(
            device=args.device,
            output_dir=args.output_dir,
            checkpoint_dir=args.checkpoint_dir,
            use_wandb=args.use_wandb,
        ),
        training=TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_length=args.max_length,
            num_beams=args.num_beams,
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "profile":
        from .experiments import ExperimentRunner

        runner = ExperimentRunner(config)
        _write_json(args.output_dir / "corpus_profile.json", runner.profile())
        return 0

    if args.command == "zero-shot":
        from .experiments import ExperimentRunner

        runner = ExperimentRunner(config)
        _write_json(args.output_dir / "zero_shot_results.json", runner.zero_shot(args.models))
        return 0

    if args.command == "fine-tune":
        from .experiments import ExperimentRunner

        runner = ExperimentRunner(config)
        _write_json(args.output_dir / f"{args.model}_results.json", runner.fine_tune(args.model))
        return 0

    if args.command == "analyze":
        from .analysis import ErrorAnalyzer

        results = json.loads(args.results_path.read_text(encoding="utf-8"))
        frame = ErrorAnalyzer().best_and_worst(results, direction=args.direction, n=args.top_n)
        frame.to_csv(args.output_dir / f"{args.direction}_examples.csv", index=False)
        return 0

    return 1


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
