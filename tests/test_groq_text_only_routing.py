from __future__ import annotations

import pytest

from app.inference_runtime.config import RuntimeConfig
from app.inference_runtime.contracts import (
    Capability,
    CompletionRequest,
    CompletionResult,
    Message,
    ProviderEndpoint,
)
from app.inference_runtime.gateway import HardenedGateway


class _Transport:
    def __init__(self, provider: str):
        self.provider = provider
        self.calls = 0

    async def complete(self, request, endpoint, api_key):
        self.calls += 1
        return CompletionResult(
            text="ok",
            provider=endpoint.provider,
            model=endpoint.model,
            latency_seconds=0.001,
        )

    async def health(self):
        return True


def _gateway(*, vision: bool = True, only_groq: bool = False):
    gateway = HardenedGateway(
        RuntimeConfig(max_retries=0, request_timeout_seconds=1.0, default_budget_usd=1.0)
    )
    groq = _Transport("groq")
    gateway.register(
        ProviderEndpoint(
            provider="groq",
            model="groq-text",
            capabilities=frozenset({Capability.CHAT, Capability.STREAM}),
        ),
        groq,
    )
    if not only_groq:
        gemini = _Transport("gemini")
        capabilities = {Capability.CHAT, Capability.STREAM}
        if vision:
            capabilities.add(Capability.VISION)
        gateway.register(
            ProviderEndpoint(
                provider="gemini",
                model="gemini-multimodal",
                capabilities=frozenset(capabilities),
            ),
            gemini,
        )
        return gateway, groq, gemini
    return gateway, groq, None


def _request(content, **overrides):
    values = {
        "model": "auto",
        "messages": (Message(role="user", content=content),),
        "capabilities": frozenset({Capability.CHAT}),
        "timeout_seconds": 1.0,
    }
    values.update(overrides)
    return CompletionRequest(**values)


@pytest.mark.asyncio
async def test_image_content_is_routed_only_to_declared_vision_provider():
    gateway, groq, gemini = _gateway()

    result = await gateway.complete(
        _request(
            [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},
            ]
        )
    )

    assert result.provider == "gemini"
    assert gemini.calls == 1
    assert groq.calls == 0


@pytest.mark.asyncio
async def test_image_request_fails_closed_when_no_vision_endpoint_is_registered():
    gateway, groq, _ = _gateway(vision=False)

    with pytest.raises(RuntimeError, match="No provider endpoint satisfies"):
        await gateway.complete(
            _request([{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}])
        )

    assert groq.calls == 0


@pytest.mark.asyncio
async def test_audio_request_never_falls_back_to_text_only_groq():
    gateway, groq, _ = _gateway(only_groq=True)

    with pytest.raises(RuntimeError, match="No provider endpoint satisfies"):
        await gateway.complete(
            _request([{"type": "input_audio", "input_audio": {"data": "encoded", "format": "wav"}}])
        )

    assert groq.calls == 0


@pytest.mark.asyncio
async def test_unknown_structured_content_type_is_rejected_before_provider_call():
    gateway, groq, gemini = _gateway()

    with pytest.raises(ValueError, match="Unsupported structured message content type"):
        await gateway.complete(_request([{"type": "image_embedding", "data": "opaque"}]))

    assert groq.calls == 0
    assert gemini.calls == 0


@pytest.mark.asyncio
async def test_plain_text_request_can_still_use_groq():
    gateway, groq, _ = _gateway()

    result = await gateway.complete(_request("ordinary text"))

    assert result.provider == "groq"
    assert groq.calls == 1
