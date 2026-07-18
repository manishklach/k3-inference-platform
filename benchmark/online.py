#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx


@dataclass
class Result:
    request_id: int
    status: int
    latency_seconds: float
    ttft_seconds: float | None
    output_tokens: int
    output_tokens_per_second: float
    inter_token_latency_seconds: float | None


async def one_request(
    client: httpx.AsyncClient,
    request_id: int,
    model: str,
    prompt: str,
    max_tokens: int,
) -> Result:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first_token_at: float | None = None
    output_tokens = 0
    token_times: list[float] = []
    status = 0
    async with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        status = response.status_code
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            choices = data.get("choices") or []
            if choices and choices[0].get("delta", {}).get("content"):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                token_times.append(time.perf_counter())
                output_tokens += 1
            usage = data.get("usage") or {}
            output_tokens = int(usage.get("completion_tokens", output_tokens))
    ended = time.perf_counter()
    ttft = first_token_at - started if first_token_at else None
    decode_seconds = max(ended - (first_token_at or started), 1e-9)
    intervals = [
        right - left for left, right in zip(token_times, token_times[1:], strict=False)
    ]
    return Result(
        request_id=request_id,
        status=status,
        latency_seconds=ended - started,
        ttft_seconds=ttft,
        output_tokens=output_tokens,
        output_tokens_per_second=output_tokens / decode_seconds,
        inter_token_latency_seconds=(statistics.fmean(intervals) if intervals else None),
    )


async def run(args: argparse.Namespace) -> dict:
    prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
    limits = httpx.Limits(max_connections=args.concurrency)
    timeout = httpx.Timeout(args.timeout)
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(base_url=args.url, limits=limits, timeout=timeout) as client:
        async def guarded(index: int) -> Result:
            async with semaphore:
                return await one_request(client, index, args.model, prompt, args.max_tokens)

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
        wall = time.perf_counter() - wall_start
    ttfts = [r.ttft_seconds for r in results if r.ttft_seconds is not None]
    itls = [r.inter_token_latency_seconds for r in results if r.inter_token_latency_seconds]
    total_tokens = sum(r.output_tokens for r in results)
    return {
        "configuration": vars(args),
        "summary": {
            "requests": len(results),
            "successful": sum(r.status == 200 for r in results),
            "wall_seconds": wall,
            "aggregate_output_tokens_per_second": total_tokens / max(wall, 1e-9),
            "mean_per_sequence_tokens_per_second": statistics.fmean(
                r.output_tokens_per_second for r in results
            ),
            "mean_ttft_seconds": statistics.fmean(ttfts) if ttfts else None,
            "p95_ttft_seconds": (
                sorted(ttfts)[max(0, int(len(ttfts) * 0.95) - 1)] if ttfts else None
            ),
            "mean_inter_token_latency_seconds": statistics.fmean(itls) if itls else None,
        },
        "results": [asdict(r) for r in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="kimi-k3")
    parser.add_argument("--prompt", default="Explain why decode is memory-bandwidth-bound.")
    parser.add_argument("--prompt-file")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", default="reports/online.json")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
