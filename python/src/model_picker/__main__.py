"""CLI: python -m model_picker pick --goal "..." --task "..."  |  python -m model_picker models"""

from __future__ import annotations

import argparse
import json
import sys

from .picker import ModelPicker
from .types import ModelPickerError


def main() -> int:
    parser = argparse.ArgumentParser(prog="model-picker")
    parser.add_argument("--config", help="Path to the allowed-models config")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="Pick a model for a goal and task")
    p.add_argument("--goal", default="")
    p.add_argument("--task", default="")
    p.add_argument("--complexity")
    p.add_argument("--needs", nargs="*", default=[])
    p.add_argument("--input-tokens", type=int)
    p.add_argument("--output-tokens", type=int)
    p.add_argument("--min-quality", type=int)
    p.add_argument("--no-classifier", action="store_true")
    sub.add_parser("models", help="List allowed models with current prices")
    args = parser.parse_args()
    try:
        picker = ModelPicker.from_file(args.config)
        if args.cmd == "models":
            out = picker.list_models()
        else:
            out = picker.pick(
                args.goal, args.task, complexity=args.complexity, needs=args.needs,
                input_tokens=args.input_tokens, output_tokens=args.output_tokens,
                min_quality=args.min_quality, use_classifier=False if args.no_classifier else None,
            ).to_dict()
    except (ModelPickerError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
