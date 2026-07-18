#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def analyze(path: Path, expected_experts: int) -> dict:
    counts: Counter[int] = Counter()
    token_routes = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        experts = event.get("expert_ids", [])
        counts.update(int(expert) for expert in experts)
        token_routes += len(experts)
    values = [counts[index] for index in range(expected_experts)]
    mean = statistics.fmean(values) if values else 0
    stdev = statistics.pstdev(values) if len(values) > 1 else 0
    probabilities = [value / token_routes for value in values if value and token_routes]
    entropy = -sum(p * math.log2(p) for p in probabilities)
    return {
        "expected_experts": expected_experts,
        "observed_experts": sum(value > 0 for value in values),
        "routes": token_routes,
        "mean_routes_per_expert": mean,
        "max_to_mean": max(values, default=0) / mean if mean else None,
        "coefficient_of_variation": stdev / mean if mean else None,
        "routing_entropy_bits": entropy,
        "top_experts": counts.most_common(20),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--experts", type=int, default=896)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.trace, args.experts)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

