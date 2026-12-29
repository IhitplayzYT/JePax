"""Command-line entry point for the LeJEPA pipeline."""

from __future__ import annotations

import argparse

from lejepa import LeJEPA, LeJEPAConfig, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LeJEPA or extract image embeddings")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="self-supervised pretrain on an image directory")
    train.add_argument("--data", required=True, help="directory containing unlabeled images")
    train.add_argument("--checkpoint", default="checkpoints/lejepa.pt")

    infer = commands.add_parser("infer", help="extract embeddings from an image or directory")
    infer.add_argument("--input", required=True, help="image file or directory of images")
    infer.add_argument("--checkpoint", default="checkpoints/lejepa.pt")
    infer.add_argument("--output", default="embeddings.json")

    for command in (train, infer):
        command.add_argument("--config", help="optional TOML config path (defaults to lejepa.toml)")
        command.add_argument("--device", help="auto, cpu, cuda, or a torch device string")
    train.add_argument("--epochs", type=int)
    train.add_argument("--batch-size", type=int)
    train.add_argument("--learning-rate", type=float)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = args.config
    if config_path:
        from pathlib import Path
        import tomllib

        with Path(config_path).open("rb") as handle: values = tomllib.load(handle).get("lejepa", {})
        for key in ("device", "epochs", "batch_size", "learning_rate"):
            value = getattr(args, key, None)
            if value is not None: values[key] = value
        config = LeJEPAConfig(**values)
    else: config = load_config({"device": args.device,"epochs": getattr(args, "epochs", None),"batch_size": getattr(args, "batch_size", None),"learning_rate": getattr(args, "learning_rate", None)})
    lejepa = LeJEPA(config)
    if args.command == "train":
        path = lejepa.train(args.data, args.checkpoint)
        print(f"saved checkpoint: {path}")
    else:
        path = lejepa.infer(args.input, args.checkpoint, args.output)
        print(f"saved embeddings: {path}")

if __name__ == "__main__": main()
