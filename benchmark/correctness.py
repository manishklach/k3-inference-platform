from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx


def evaluate(text: str, case: dict[str, Any]) -> tuple[bool, str]:
    expected = case.get("expected", {})
    if "exact" in expected:
        passed = text.strip() == str(expected["exact"]).strip()
        return passed, "exact"
    if "contains" in expected:
        needles = expected["contains"]
        needles = [needles] if isinstance(needles, str) else needles
        passed = all(str(needle).lower() in text.lower() for needle in needles)
        return passed, "contains"
    if "regex" in expected:
        return bool(re.search(str(expected["regex"]), text, re.IGNORECASE)), "regex"
    return bool(text.strip()), "nonempty"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic K3 correctness gates")
    parser.add_argument("dataset")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="kimi-k3")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--output")
    args = parser.parse_args()

    cases = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    with httpx.Client(timeout=args.timeout) as client:
        for case in cases:
            payload = {
                "model": args.model,
                "messages": case["messages"],
                "temperature": 0,
                "max_tokens": int(case.get("max_tokens", 256)),
                "stream": False,
            }
            response = client.post(args.url, json=payload)
            response.raise_for_status()
            body = response.json()
            text = body["choices"][0]["message"]["content"]
            passed, method = evaluate(text, case)
            results.append(
                {"id": case["id"], "passed": passed, "method": method, "output": text}
            )

    report = {
        "passed": all(item["passed"] for item in results),
        "passed_cases": sum(item["passed"] for item in results),
        "total_cases": len(results),
        "results": results,
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not report["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
