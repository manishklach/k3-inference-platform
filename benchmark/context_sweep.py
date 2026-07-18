from __future__ import annotations

import argparse
import json
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure prefill behavior across context sizes")
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="kimi-k3")
    parser.add_argument("--sizes", default="1024,8192,32768,131072")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()

    results = []
    with httpx.Client(timeout=args.timeout) as client:
        for requested in (int(value) for value in args.sizes.split(",")):
            # Repeated short words are intentionally compressible and tokenizer-agnostic.
            prompt = ("alpha beta gamma delta " * ((requested // 4) + 1)).strip()
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            started = time.perf_counter()
            try:
                response = client.post(args.url, json=payload)
                elapsed = time.perf_counter() - started
                usage = response.json().get("usage", {}) if response.is_success else {}
                results.append(
                    {
                        "requested_tokens_approx": requested,
                        "status": response.status_code,
                        "latency_seconds": elapsed,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                    }
                )
            except httpx.HTTPError as exc:
                results.append(
                    {"requested_tokens_approx": requested, "status": "error", "error": str(exc)}
                )
    print(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main()
