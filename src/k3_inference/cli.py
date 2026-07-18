from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import yaml

from .checkpoint import inspect_checkpoint, validate_inventory
from .config import load_config
from .models import CheckpointInventory, TensorRecord
from .planner import build_capacity_plan, render_vllm_command


def _write_json(data: Any, output: str | None) -> None:
    rendered = json.dumps(data, indent=2, sort_keys=True)
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


def _inventory_from_json(path: str) -> CheckpointInventory:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tensors = [TensorRecord(**item) for item in raw.get("tensors", [])]
    return CheckpointInventory(
        source=raw["source"],
        tensors=tensors,
        files=raw.get("files", []),
        config=raw.get("config", {}),
        tokenizer_present=raw.get("tokenizer_present", False),
        chat_template_present=raw.get("chat_template_present", False),
        license_present=raw.get("license_present", False),
        warnings=raw.get("warnings", []),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="k3ctl")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = sub.add_parser("inspect", help="inspect local or Hugging Face weights")
    inspect_cmd.add_argument("source")
    inspect_cmd.add_argument("--revision")
    inspect_cmd.add_argument("--output")

    validate = sub.add_parser("validate-checkpoint", help="apply release gates")
    validate.add_argument("source")
    validate.add_argument("--profile", required=True)
    validate.add_argument("--revision")
    validate.add_argument("--output")

    config_cmd = sub.add_parser("validate-config", help="validate platform YAML")
    config_cmd.add_argument("config")

    plan = sub.add_parser("plan", help="render a capacity plan")
    plan.add_argument("config")
    plan.add_argument("--inventory")
    plan.add_argument("--output")

    render = sub.add_parser("render-command", help="render a vLLM launch command")
    render.add_argument("config")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        inventory = inspect_checkpoint(args.source, revision=args.revision)
        _write_json(inventory.to_dict(), args.output)
        return
    if args.command == "validate-checkpoint":
        inventory = inspect_checkpoint(args.source, revision=args.revision)
        profile = yaml.safe_load(Path(args.profile).read_text(encoding="utf-8"))
        errors = validate_inventory(inventory, profile)
        result = {"passed": not errors, "errors": errors, "inventory": inventory.to_dict()}
        _write_json(result, args.output)
        if errors:
            raise SystemExit(2)
        return
    if args.command == "validate-config":
        config = load_config(args.config)
        _write_json(config.model_dump(mode="json"), None)
        return
    if args.command == "plan":
        config = load_config(args.config)
        inventory = _inventory_from_json(args.inventory) if args.inventory else None
        _write_json(build_capacity_plan(config, inventory).to_dict(), args.output)
        return
    if args.command == "render-command":
        config = load_config(args.config)
        print(shlex.join(render_vllm_command(config)))
        return
    print(f"unsupported command: {args.command}", file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":  # pragma: no cover
    main()

