from __future__ import annotations

import pytest

from k3_inference.admission import AdmissionController, AdmissionError, estimate_tokens
from k3_inference.config import TierSettings


@pytest.fixture
def controller() -> AdmissionController:
    return AdmissionController(
        [
            TierSettings(
                name="short", max_input_tokens=100, max_output_tokens=50, max_concurrency=2
            ),
            TierSettings(
                name="long", max_input_tokens=1000, max_output_tokens=200, max_concurrency=1
            ),
        ]
    )


def test_classifies_smallest_eligible_tier(controller: AdmissionController) -> None:
    decision = controller.classify([{"role": "user", "content": "hello"}], 10)
    assert decision.tier.name == "short"


def test_rejects_oversized_request(controller: AdmissionController) -> None:
    with pytest.raises(AdmissionError):
        controller.classify([{"role": "user", "content": "x" * 5000}], 300)


def test_images_receive_a_conservative_reserve() -> None:
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    assert estimate_tokens(messages) >= 4096
