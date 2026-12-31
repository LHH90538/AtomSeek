"""Command line interface for dataset preparation, training and recognition."""

import argparse
import contextlib
import json
from pathlib import Path
import sys

from . import __version__


def parser():
    root = argparse.ArgumentParser(
        prog="atomseek", description="Optical chemical structure recognition with AtomSeek."
    )
    root.add_argument("--version", action="version", version=f"AtomSeek {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Validate manifests and build indexed training data"
    )
    prepare.add_argument("--train", required=True, type=Path)
    prepare.add_argument("--valid", type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument(
        "--vocabulary", type=Path, help="Reuse a checkpoint vocabulary when fine-tuning"
    )
    train = commands.add_parser("train", help="Train or resume using an explicit configuration")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--resume", type=Path, help="Latest full checkpoint directory")
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and dataset without starting training",
    )
    predict = commands.add_parser("predict", help="Recognize one molecule crop")
    predict.add_argument("image", type=Path)
    predict.add_argument("--output", type=Path)
    evaluation = commands.add_parser("evaluate", help="Evaluate a prepared validation split")
    evaluation.add_argument("--data", required=True, type=Path)
    evaluation.add_argument("--split", choices=["valid", "test"], default="valid")
    evaluation.add_argument("--output", type=Path)
    for command in [predict, evaluation]:
        command.add_argument(
            "--weights", required=True, type=Path, help="Authorized model or EMA safetensors"
        )
        command.add_argument(
            "--config",
            type=Path,
            help="Inference configuration; defaults to release model and vocabulary",
        )
        command.add_argument(
            "--device", default=None, help="cpu or cuda:N; defaults to CUDA when available"
        )
        command.add_argument("--batch-size", type=int, default=8)
    return root


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from .datasets import prepare_dataset

            result = prepare_dataset(args.train, args.output, args.valid, args.vocabulary)
        elif args.command == "train":
            from .training import launch

            result = launch(args.config, args.resume, args.dry_run)
            if not args.dry_run:
                result = dict(run=result["run"], status="finished")
        else:
            from .inference import Predictor

            with contextlib.redirect_stdout(sys.stderr):
                predictor = Predictor(
                    args.config,
                    weights=args.weights,
                    device=args.device,
                    batch_size=args.batch_size,
                )
            if args.command == "predict":
                from PIL import Image

                with Image.open(args.image) as image:
                    result = predictor.predict(image.convert("RGB"))
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
            else:
                from .evaluation import evaluate

                result = evaluate(predictor, args.data, args.split, args.output)
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(json.dumps(result, ensure_ascii=encoding.lower() not in {"utf-8", "utf8"}, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        command_parser.exit(1, f"atomseek: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
