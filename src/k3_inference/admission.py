from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any

from .config import TierSettings


class AdmissionError(ValueError):
    pass


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative tokenizer-free estimate used only by the gateway control plane."""
    characters = 0
    image_count = 0
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            characters += len(content)
        elif isinstance(content, list):
            for item in content:
                if item.get("type") in {"image", "image_url", "video"}:
                    image_count += 1
                else:
                    characters += len(str(item.get("text", "")))
    text_tokens = math.ceil(characters / 3.5)
    protocol_overhead = 12 * max(1, len(messages))
    multimodal_reserve = image_count * 4096
    return text_tokens + protocol_overhead + multimodal_reserve


@dataclass(frozen=True)
class AdmissionDecision:
    tier: TierSettings
    estimated_input_tokens: int
    requested_output_tokens: int


class AdmissionController:
    def __init__(self, tiers: list[TierSettings]) -> None:
        self.tiers = sorted(tiers, key=lambda tier: (tier.max_input_tokens, tier.max_output_tokens))
        self._semaphores = {
            tier.name: asyncio.Semaphore(tier.max_concurrency) for tier in self.tiers
        }

    def classify(
        self,
        messages: list[dict[str, Any]],
        max_output_tokens: int,
        requested_tier: str | None = None,
    ) -> AdmissionDecision:
        estimated = estimate_tokens(messages)
        candidates = self.tiers
        if requested_tier:
            candidates = [tier for tier in self.tiers if tier.name == requested_tier]
            if not candidates:
                raise AdmissionError(f"unknown service tier: {requested_tier}")
        for tier in candidates:
            if estimated <= tier.max_input_tokens and max_output_tokens <= tier.max_output_tokens:
                return AdmissionDecision(tier, estimated, max_output_tokens)
        raise AdmissionError(
            f"request requires approximately {estimated} input and {max_output_tokens} output "
            "tokens; no configured tier can admit it"
        )

    async def acquire(self, decision: AdmissionDecision) -> None:
        semaphore = self._semaphores[decision.tier.name]
        try:
            await asyncio.wait_for(
                semaphore.acquire(), timeout=decision.tier.queue_timeout_seconds
            )
        except TimeoutError as exc:
            raise AdmissionError(
                f"queue timeout for tier {decision.tier.name}"
            ) from exc

    def release(self, decision: AdmissionDecision) -> None:
        self._semaphores[decision.tier.name].release()

