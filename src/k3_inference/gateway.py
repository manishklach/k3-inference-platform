from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .admission import AdmissionController, AdmissionDecision, AdmissionError
from .config import PlatformConfig, load_config
from .metrics import ACTIVE, ESTIMATED_INPUT, REJECTIONS, REQUESTS, TTFT, UPSTREAM_LATENCY


def create_app(config: PlatformConfig) -> FastAPI:
    controller = AdmissionController(config.gateway.tiers)
    client: httpx.AsyncClient | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal client
        headers = {}
        if config.gateway.upstream_api_key:
            headers["Authorization"] = f"Bearer {config.gateway.upstream_api_key}"
        client = httpx.AsyncClient(
            base_url=config.gateway.upstream_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(config.gateway.request_timeout_seconds),
        )
        yield
        await client.aclose()

    app = FastAPI(title="K3 Admission Gateway", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        assert client is not None
        try:
            response = await client.get("/health", timeout=5)
            if response.status_code >= 500:
                raise RuntimeError(f"upstream returned {response.status_code}")
        except Exception as exc:
            return JSONResponse({"status": "not-ready", "reason": str(exc)}, status_code=503)
        return JSONResponse({"status": "ready"})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        x_k3_service_tier: str | None = Header(default=None),
    ) -> Response:
        assert client is not None
        try:
            payload: dict[str, Any] = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "invalid JSON") from exc
        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise HTTPException(400, "messages must be a list")
        max_output = int(payload.get("max_tokens", payload.get("max_completion_tokens", 1024)))
        try:
            decision = controller.classify(messages, max_output, x_k3_service_tier)
            await controller.acquire(decision)
        except AdmissionError as exc:
            reason = "queue_timeout" if "queue timeout" in str(exc) else "admission"
            REJECTIONS.labels(x_k3_service_tier or "auto", reason).inc()
            REQUESTS.labels(x_k3_service_tier or "auto", "rejected").inc()
            raise HTTPException(429, str(exc)) from exc

        tier = decision.tier.name
        ACTIVE.labels(tier).inc()
        ESTIMATED_INPUT.labels(tier).observe(decision.estimated_input_tokens)
        started = time.perf_counter()
        stream = bool(payload.get("stream", False))

        if stream:
            return StreamingResponse(
                _stream_upstream(client, controller, decision, payload, started),
                media_type="text/event-stream",
            )
        try:
            upstream = await client.post("/v1/chat/completions", json=payload)
            REQUESTS.labels(tier, str(upstream.status_code)).inc()
            return Response(
                upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )
        finally:
            UPSTREAM_LATENCY.labels(tier, "false").observe(time.perf_counter() - started)
            ACTIVE.labels(tier).dec()
            controller.release(decision)

    return app


async def _stream_upstream(
    client: httpx.AsyncClient,
    controller: AdmissionController,
    decision: AdmissionDecision,
    payload: dict[str, Any],
    started: float,
) -> AsyncIterator[bytes]:
    tier = decision.tier.name
    first = True
    status = "200"
    try:
        async with client.stream("POST", "/v1/chat/completions", json=payload) as upstream:
            status = str(upstream.status_code)
            if upstream.status_code >= 400:
                yield await upstream.aread()
                return
            async for chunk in upstream.aiter_bytes():
                if first and chunk:
                    TTFT.labels(tier).observe(time.perf_counter() - started)
                    first = False
                yield chunk
    except Exception:
        status = "upstream_error"
        raise
    finally:
        REQUESTS.labels(tier, status).inc()
        UPSTREAM_LATENCY.labels(tier, "true").observe(time.perf_counter() - started)
        ACTIVE.labels(tier).dec()
        controller.release(decision)


def main() -> None:
    path = os.environ.get("K3_GATEWAY_CONFIG", "configs/dev.yaml")
    config = load_config(path)
    uvicorn.run(
        create_app(config),
        host=config.gateway.host,
        port=config.gateway.port,
        log_level=os.environ.get("K3_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
