"""TASK-INF-CANON-03 — adaptive model selection respects capability.

Suitability selection ranked the full catalogue for every task type,
including vision: with the Gemini provider unavailable, a vision
request selected openai/gpt-oss-120b — a text-only model per the
provider-verified catalogue (app/routers/operational.py declares no
"vision" capability for it) — and the class-tier downgrade disclosure
read False because gpt-oss-120b is flagship-class. A text model
cannot serve a vision request at all, so capability is an eligibility
constraint, not a ranking preference: vision selection may only pick
a model declared vision-capable, and when none remains it must
select nothing (the honest no-selection path) rather than serve
capability-blind.
"""

import pytest

from app.api import v1_core_routes as v1

VISION_MODEL = "gpt-4-vision"  # unknown id with a vision hint


@pytest.fixture
def all_providers_available(monkeypatch):
    monkeypatch.setattr(v1, "_provider_available", lambda provider: True)


@pytest.fixture
def gemini_unavailable(monkeypatch):
    monkeypatch.setattr(v1, "_provider_available", lambda provider: provider != "gemini")


def _req(text: str, model: str = VISION_MODEL):
    return v1.ChatCompletionRequest(
        model=model,
        messages=[v1.ChatMessage(role="user", content=text)],
        max_tokens=256,
    )


def test_vision_capable_set_matches_provider_verified_catalogue():
    # app/routers/operational.py /models declares "vision" only for
    # these two catalogue models; flash-lite is not declared there.
    assert v1.VISION_CAPABLE_MODELS == {"gemini-3.8-flash", "gemini-3.6-flash"}
    catalogue_ids = {entry["id"].lower() for entry in v1.MODEL_CATALOG}
    assert v1.VISION_CAPABLE_MODELS <= catalogue_ids


def test_vision_request_selects_vision_capable_model(all_providers_available):
    sel = v1._select_best_suitable(_req("Describe the attached image"))
    assert sel is not None
    assert sel["task_type"] == "vision"
    assert sel["model"] == "gemini-3.8-flash"
    assert sel["capability_requirement"] == "vision"


def test_vision_never_selects_text_only_model(gemini_unavailable):
    # Regression: before TASK-INF-CANON-03 this selected
    # openai/gpt-oss-120b (text-only) with downgrade False.
    sel = v1._select_best_suitable(_req("Describe the attached image"))
    assert sel is not None
    assert sel["model"] in v1.VISION_CAPABLE_MODELS
    assert sel["model"] != "openai/gpt-oss-120b"


def test_vision_with_no_capable_candidate_selects_nothing(all_providers_available):
    sel = v1._select_best_suitable(
        _req("Describe the attached image"),
        exclude={"gemini-3.8-flash", "gemini-3.6-flash"},
    )
    assert sel is None


def test_non_vision_selection_unchanged(all_providers_available):
    chat = v1._select_best_suitable(_req("Hello, how are you today?", model="llama-3.3-70b-versatile"))
    assert chat is not None
    assert chat["task_type"] == "chat"
    assert chat["model"] == "gemini-3.8-flash"
    assert "capability_requirement" not in chat

    code = v1._select_best_suitable(_req("```python\nprint(1)\n```", model="llama-3.3-70b-versatile"))
    assert code is not None
    assert code["task_type"] == "code"
    assert code["model"] == "openai/gpt-oss-120b"
