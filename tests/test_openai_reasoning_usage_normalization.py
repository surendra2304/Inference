from types import SimpleNamespace

import pytest

from app.inference_runtime.contracts import CompletionRequest, Message, ProviderEndpoint
from app.providers.normalization import normalize


@pytest.mark.parametrize("usage", [
    {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "completion_tokens_details": {"reasoning_tokens": 30},
    },
    SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=20,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
    ),
])
def test_normalization_includes_reasoning_in_missing_total_but_keeps_visible_completion(usage):
    result = normalize(
        {"choices": [{"message": {"content": "answer"}}], "usage": usage},
        CompletionRequest(model="reasoning-model", messages=(Message(role="user", content="solve"),)),
        ProviderEndpoint(provider="openai-compatible", model="reasoning-model", capabilities=frozenset()),
        latency=0.01,
    )

    assert result.prompt_tokens == 100
    assert result.completion_tokens == 20
    assert result.total_tokens == 150


def test_provider_reported_total_remains_authoritative_with_reasoning_details():
    result = normalize(
        {
            "choices": [{"message": {"content": "answer"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 150,
                "completion_tokens_details": {"reasoning_tokens": 30},
            },
        },
        CompletionRequest(model="reasoning-model", messages=(Message(role="user", content="solve"),)),
        ProviderEndpoint(provider="openai-compatible", model="reasoning-model", capabilities=frozenset()),
        latency=0.01,
    )

    assert result.total_tokens == 150
