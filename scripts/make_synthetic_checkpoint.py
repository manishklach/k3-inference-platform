#!/usr/bin/env python3
"""Create a tiny header-valid checkpoint for CI without downloading model weights."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    header = {
        "model.embed_tokens.weight": {
            "dtype": "BF16",
            "shape": [1024, 1024],
            "data_offsets": [0, 2 * 1024 * 1024],
        },
        "__metadata__": {"format": "pt", "synthetic": "true"},
    }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + bytes(2 * 1024 * 1024)
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "max_position_embeddings": 8192,
                "model_type": "synthetic-k3",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (root / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
    (root / "LICENSE").write_text("Synthetic test artifact.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
