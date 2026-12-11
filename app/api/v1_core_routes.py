"""Core v1 API Routes for Inference and ASTRA Reasoning Council.

Implements the stable versioned endpoints mandated by Prompt 2:
- POST /v1/ask
- POST /v1/debate
- POST /v1/trading/consult
- GET /v1/health
- GET /v1/capabilities
- GET /v1/quota

Strict Guarantees:
1. Every response returns all 13 canonical fields.
2. proposed_actions are strictly advisory objects with is_executable_command=False.
3. Confidential credentials are scrubbed before any model invocation.
4. Untrusted data is wrapped in strong isolation boundaries.
5. ASTRA is exposed as a deliberative council persona, not a fabricated model.
6. If evidence is insufficient, low confidence and missing data are returned.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.agents.base import Agent
from app.agents.debate import AgentPanelUnavailable, debate_engine
from app.agents.registry import agent_registry
from app.core.astra_profile import astra_profile
from app.core.config import settings
from app.core.dag import TaskComplexity
from app.core.orchestrator import orchestrator
from app.memory.base import TaskRecord
from app.providers.base import ProviderMessage, ProviderRequest
from app.providers.custom_endpoints import custom_catalog_entries, custom_provider_for_model
from app.providers.errors import TimeoutError as ProviderTimeoutError
from app.providers.gateway import (
    GROQ_PROMPT_TOKEN_LIMIT,
    TOKEN_ESTIMATE_DEN,
    TOKEN_ESTIMATE_NUM,
    model_gateway,
)
from app.providers.model_servability import model_servability_tracker
from app.providers.quota_ledger import quota_ledger
from app.providers.unified_manager import (
    UnifiedExecutionRequest,
    UnifiedExecutionResponse,
    unified_provider_manager,
)

from app.schemas.v1_models import (
    DebateRequest,
    InferenceAskRequest,
    InferenceTaskResponse,
    ProposedAction,
    ProviderMetadata,
)
from app.security.prompt_isolation import (
    CredentialLeakError,
    detect_credentials,
    scrub_credentials,
    scrub_credentials_dict,
    scrub_credentials_verified,
    wrap_untrusted_data,
)
from app.utils.confidence import DEGRADED_CONFIDENCE, UNVERIFIED_MODEL_CONFIDENCE
from app.utils.errors import correlation_id, internal_error, unavailable_detail
from app.utils.logger import logger
from app.version import VERSION

v1_router = APIRouter(prefix="/v1", tags=["Inference v1 Core Protocol"])


def _scrub_and_verify(raw_text: str, context: Any, trace_id: str) -> tuple[str, Any]:
    """Scrub credentials from prompt and context, then prove none survived.

    `detect_credentials` is the audit for `scrub_credentials`: if it still
    reports a credential after scrubbing, forwarding the request would violate
    prompt_isolation's invariant that confidential material never reaches a
    model provider, so the request is refused instead.
    """
    try:
        clean_text = scrub_credentials_verified(raw_text, field="prompt")
        clean_context = scrub_credentials_dict(context)
    except CredentialLeakError as exc:
        logger.error("Trace %s refused: %s", trace_id, exc)
        raise HTTPException(
            # The server is working correctly; it is refusing a request whose payload it
            # cannot guarantee is clean. Answering 500 said the SERVER had broken, which
            # told an on-call engineer to investigate a fault and told the client to stop
            # retrying, while the actionable fact is that this payload carries something
            # that looks like a credential. A 4xx also keeps a security refusal out of the
            # server-fault bucket where it was indistinguishable from a real crash.
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request refused: a credential could not be sanitized.",
        ) from exc

    residual = detect_credentials({"prompt": clean_text, "context": clean_context})
    if residual:
        logger.error("Trace %s refused; residual credentials: %s", trace_id, residual)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request refused: a credential could not be sanitized.",
        )
    return clean_text, clean_context


@v1_router.get("/health", status_code=status.HTTP_200_OK)
async def v1_health() -> dict[str, Any]:
    """Liveness and readiness check for Inference and ASTRA."""
    agents = agent_registry.list_agents()
    return {
        "status": "healthy",
        "service": "inference",
        "version": VERSION,
        "astra_profile": {
            "name": astra_profile.name,
            "role": astra_profile.role,
            "claim_gpt6": astra_profile.claim_gpt6,
            "evidence_policy": astra_profile.evidence_policy,
            "allowed_providers": astra_profile.allowed_providers,
        },
        "active_specialist_agents": len(agents),
        "registered_roles": [a.role for a in agents],
    }


@v1_router.get("/quota", status_code=status.HTTP_200_OK)
async def v1_quota() -> dict[str, Any]:
    """Free-tier quota accounting (TASK-INF-007).

    Per-provider, per-day usage measured against the declared free-tier
    limits (Gemini ~20 requests/day per key+model, resetting at midnight
    Pacific; Groq 8,000 tokens/minute fleet-wide, rolling), with buckets
    entering ``warning`` at 80% of a limit — before exhaustion, not after.
    Keys appear only as SHA-256 fingerprints. The snapshot's ``honesty``
    block states exactly what the counts do and do not cover.
    """
    return quota_ledger.snapshot()


@v1_router.get("/capabilities", status_code=status.HTTP_200_OK)
async def v1_capabilities() -> dict[str, Any]:
    """Capabilities catalog and advisory safety boundaries."""
    return {
        "service": "inference",
        "system": "FRIDAY Universe Inference & ASTRA",
        "version": VERSION,
        "capabilities": [
            "deliberative_reasoning",
            "multi_agent_debate",
            "trading_consultation",
            "credential_protection",
            "prompt_isolation",
            "advisory_proposed_actions",
            "insufficient_data_detection",
            "multi_model_synthesis",
        ],
        "debate_roles": [
            "proposer",
            "critic",
            "fact_checker",
            "data_analyst",
            "strategist",
            "synthesizer",
        ],
        "free_providers": astra_profile.allowed_providers,
        "advisory_only": True,
        "executable_authority": False,
        "claim_gpt6": False,
    }


#: Confidence for a single, unverified model call, used as the baseline for /v1/ask.
#:
#: This is a *policy prior*, not a measured accuracy: one model answered once, with
#: no second opinion, no evidence retrieval and no cross-examination, so the honest
#: claim is "probably useful, not verified". It is deliberately below every value the
#: deliberation engine reports for a panel (a two-specialist review lands at ~0.83, a
#: five-specialist debate at ~0.80): the shallowest path must not claim the most
#: certainty.
_SINGLE_CALL_BASE_CONFIDENCE = UNVERIFIED_MODEL_CONFIDENCE
#: Ceiling applied when the provider stopped at its token limit; a truncated answer is
#: materially incomplete. Kept equal to the deliberation engine's own truncation
#: ceiling so the two stacks cannot disagree about what truncation means.
_TRUNCATION_CONFIDENCE_CEILING = 0.55


def _derive_single_call_confidence(
    content: str,
    *,
    truncated: bool,
    served_by_fallback: bool,
) -> float:
    """Derive a confidence for a single model call from evidence, never a constant.

    Before this, ``/v1/ask`` returned a hardcoded ``0.92`` for *any* successful call,
    regardless of what came back: a two-word answer and a thorough analysis scored
    identically, a response from a fallback provider scored the same as a first-choice
    one, and the number was higher than the deliberation engine's confidence for a
    five-specialist debate. A constant published as calibrated confidence is a false
    claim about how much the answer can be trusted, so it is replaced by a value that
    moves with the evidence actually available.
    """
    if not content or not content.strip():
        # Nothing came back; there is nothing to be confident about.
        return 0.0

    confidence = _SINGLE_CALL_BASE_CONFIDENCE
    if len(content.strip()) >= 400:
        # A substantive answer is weak evidence that the model engaged with the task.
        confidence += 0.05
    if served_by_fallback:
        # The request did not reach the provider that was chosen for it; whatever it
        # did reach is less well matched to the task's capability profile.
        confidence -= 0.05
    if truncated:
        confidence = min(confidence, _TRUNCATION_CONFIDENCE_CEILING)
    return round(max(0.0, min(confidence, 0.75)), 2)


def _check_insufficient_data(text: str, context: dict[str, Any]) -> tuple[bool, list[str]]:
    """Checks whether the query or context explicitly lacks required evidence/data."""
    missing: list[str] = []
    text_lower = text.lower()

    indicators = [
        ("telemetry missing", "Historical trading telemetry data missing"),
        ("insufficient data", "Empirical evidence insufficient for high-confidence determination"),
        ("missing parameters", "Required configuration parameters omitted"),
        ("unspecified environment", "Runtime environment unspecified"),
        ("no data provided", "Input dataset empty or missing"),
    ]
    for pattern, description in indicators:
        if pattern in text_lower:
            missing.append(description)

    # Check context fields
    if context.get("status") == "INSUFFICIENT_DATA":
        missing.append("Status explicitly marked as INSUFFICIENT_DATA")
    if context.get("missing_data") and isinstance(context.get("missing_data"), list):
        for item in context["missing_data"]:
            if str(item) not in missing:
                missing.append(str(item))

    return (len(missing) > 0, missing)


@v1_router.post("/ask", response_model=InferenceTaskResponse, status_code=status.HTTP_200_OK)
async def ask_v1(
    request: InferenceAskRequest,
    x_trace_id: str | None = Header(None, alias="X-Trace-ID"),
) -> InferenceTaskResponse:
    """Deliberative reasoning endpoint compatible with FRIDAY TaskEnvelope.

    Guarantees all 13 canonical fields, credential scrubbing, and strictly advisory proposed_actions.
    """
    start_time = time.perf_counter()
    raw_prompt = request.prompt or "General query"
    task_id = request.task_id or f"task_{uuid.uuid4().hex[:12]}"
    trace_id = request.trace_id or x_trace_id or f"trace_{uuid.uuid4().hex[:8]}"

    # 1. Security: Scrub confidential credentials from prompt and context,
    #    verifying afterwards that none survived.
    clean_prompt, clean_context = _scrub_and_verify(raw_prompt, request.context, trace_id)

    # 2. Wrap untrusted data if provided
    if request.untrusted_data:
        isolated_block = wrap_untrusted_data(request.untrusted_data, source=request.untrusted_data_source)
        clean_prompt = f"{clean_prompt}\n\n[ISOLATED DATA OBSERVATION]:\n{isolated_block}"

    # 3. Check for insufficient data
    is_insufficient, missing_items = _check_insufficient_data(clean_prompt, clean_context)
    if is_insufficient:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=(
                "Insufficient empirical data to formulate a high-confidence conclusion. "
                f"Missing requirements: {', '.join(missing_items)}. "
                "In accordance with strict evidence policy, Inference refuses to hallucinate unsubstantiated results."
            ),
            reasoning_summary="Deliberation halted due to missing critical data or telemetry.",
            confidence=DEGRADED_CONFIDENCE,
            uncertainty=1.0,
            evidence=[],
            agents_used=["fact_checker", "synthesizer"],
            recommendations=[f"Provide missing data: {item}" for item in missing_items],
            proposed_actions=[],
            authorization_required=False,
            provider_metadata=ProviderMetadata(
                provider="internal_calibrator",
                model="evidence_guard",
                latency_ms=latency_ms,
            ),
            failure_state="INSUFFICIENT_DATA",
            status="DEGRADED",
            missing_data=missing_items,
        )

    # 4. Dispatch reasoning
    #
    # ``mode`` used to influence exactly one thing: ``fast_lane=(mode == "fast")``. Every
    # other accepted value ("deliberative", "consensus", "review") produced the same single
    # provider call, and the response said nothing about it — measured live, all four modes
    # returned byte-identical answers with the same confidence. The multi-agent modes now
    # run the deliberation engine and the response reports ``mode_requested`` /
    # ``mode_used``; "consensus" is an *outcome* label in this service (the panel agreed),
    # not a separate mode, so it maps onto "review" and the mapping is disclosed.
    mode_requested = request.mode
    multi_agent_mode = {"deliberative": "review", "consensus": "review", "review": "review",
                        "debate": "debate"}.get(request.mode)
    mode_mapping_note = (
        f"mode '{request.mode}' ran the multi-agent engine as '{multi_agent_mode}'"
        if multi_agent_mode and multi_agent_mode != request.mode
        else None
    )

    if multi_agent_mode is not None:
        try:
            from app.core.orchestrator import OrchestrationRequest, orchestrator

            result = await orchestrator.process_task(
                OrchestrationRequest(
                    question=clean_prompt,
                    mode=multi_agent_mode,
                    require_evidence=True,
                    context_data=clean_context,
                )
            )
        except AgentPanelUnavailable as exc:
            # Every specialist went dark. This endpoint's contract carries ``status`` /
            # ``failure_state`` / ``confidence`` precisely so a client can be told the panel
            # produced nothing — in band, with no fabricated prose in ``answer``.
            logger.warning("[V1_ASK] panel unavailable: %s", scrub_credentials(str(exc)))
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            # Agent ids and failure kinds only, computed once so the stored record and the
            # response quote the same correlation id. The stored record is served back verbatim
            # by ``GET /tasks/{id}``, so it must be safe at write time, not merely scrubbed later.
            panel_failure = unavailable_detail(exc, failures=exc.failures, prefix="panel")
            await _record_task_outcome(
                task_id, clean_prompt,
                f"Panel unavailable: {panel_failure}", mode=request.mode,
                status_value="failed", confidence=DEGRADED_CONFIDENCE,
                metadata={"trace_id": trace_id, "error": panel_failure},
            )
            return InferenceTaskResponse(
                task_id=task_id,
                trace_id=trace_id,
                answer=(
                    "No specialist produced a result, so no answer is offered. "
                    "Every configured provider and peer agent was unavailable for this request."
                ),
                reasoning_summary="Deliberation could not start: the specialist panel was unavailable.",
                confidence=DEGRADED_CONFIDENCE,
                uncertainty=1.0,
                evidence=[],
                agents_used=[],
                recommendations=["Retry, or ask with mode='fast' for a single-model answer."],
                proposed_actions=[],
                authorization_required=False,
                provider_metadata=ProviderMetadata(
                    provider="multi_provider_council",
                    model="deliberation_engine",
                    latency_ms=latency_ms,
                ),
                # Agent ids and failure *kinds* only. The exception's own text carries the
                # provider's message, and a provider's 401 typically quotes the key it
                # rejected; [FACT] the sibling DELIBERATION_FAILED path below was measured
                # publishing "password=..." verbatim inside ``answer``.
                failure_state=panel_failure,
                status="DEGRADED",
                mode_requested=mode_requested,
                mode_used=None,
                mode_mapping_note=mode_mapping_note,
            )
        except Exception as exc:  # noqa: BLE001 - reported, never fabricated over
            reference = correlation_id("deliberation")
            logger.error(
                "[V1_ASK] multi-agent deliberation failed [%s]: %s", reference,
                scrub_credentials(str(exc)), exc_info=True,
            )
            latency_ms = int((time.perf_counter() - start_time) * 1000)
            await _record_task_outcome(
                task_id, clean_prompt,
                f"Deliberation failed (correlation id {reference})", mode=request.mode,
                status_value="failed", confidence=DEGRADED_CONFIDENCE,
                metadata={"trace_id": trace_id, "error": f"deliberation failed (correlation id {reference})"},
            )
            return InferenceTaskResponse(
                task_id=task_id, trace_id=trace_id,
                answer=(
                    "Deliberation could not be completed: the multi-agent panel did not "
                    "produce a result. No answer is fabricated in its place."
                ),
                reasoning_summary="Multi-agent deliberation failed before synthesis.",
                confidence=DEGRADED_CONFIDENCE, uncertainty=1.0, evidence=[],
                agents_used=[],
                recommendations=["Retry, or ask with mode='fast' for a single-model answer."],
                proposed_actions=[], authorization_required=False,
                provider_metadata=ProviderMetadata(provider="multi_provider_council",
                                                   model="deliberation_engine",
                                                   latency_ms=latency_ms),
                failure_state=f"DELIBERATION_FAILED (correlation id {reference})",
                status="DEGRADED",
                mode_requested=mode_requested, mode_used=None, mode_mapping_note=mode_mapping_note,
            )

        latency_ms = int((time.perf_counter() - start_time) * 1000)
        await _record_task_outcome(
            task_id, clean_prompt, result.answer, mode=result.mode_used,
            status_value="degraded" if result.degraded else "completed",
            confidence=result.confidence,
            metadata={
                "trace_id": trace_id, "run_id": result.run_id,
                "deliberation_outcome": result.deliberation_outcome,
                "agents_used": result.agents_used, "models_used": result.models_used,
                "unresolved_disagreements": result.unresolved_disagreements,
                "degraded": result.degraded, "degradation_reasons": result.degradation_reasons,
                "failed_agents": result.failed_agents,
            },
        )
        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=result.answer,
            reasoning_summary=(
                f"Deliberated in '{result.mode_used}' mode across {len(result.agents_used)} "
                f"specialist role(s); outcome '{result.deliberation_outcome or 'n/a'}'."
            ),
            confidence=result.confidence,
            uncertainty=round(max(0.0, 1.0 - result.confidence), 4),
            evidence=result.key_evidence,
            agents_used=result.agents_used,
            recommendations=(
                ["Resolve the recorded disagreements before acting on this answer."]
                if result.unresolved_disagreements
                else ["Proceed with the consensus view; monitor for contradicting evidence."]
            ),
            proposed_actions=[],
            authorization_required=bool(result.unresolved_disagreements),
            provider_metadata=ProviderMetadata(
                provider=result.provider_used or "multi_provider_council",
                model="deliberation_engine",
                fallback_chain=result.models_used,
                total_tokens=result.total_tokens,
                latency_ms=latency_ms,
            ),
            failure_state=(
                # Scrubbed again at the boundary: whatever composed these reasons, the client
                # must not receive credential-looking text (see app/utils/errors.py for the
                # measured case that motivated the rule).
                scrub_credentials("; ".join(result.degradation_reasons)) if result.degraded else None
            ),
            status="DEGRADED" if result.degraded else "SUCCESS",
            mode_requested=mode_requested,
            mode_used=result.mode_used,
            mode_mapping_note=mode_mapping_note,
        )

    try:
        astra_instruction = (
            f"[{astra_profile.name} DELIBERATIVE REASONING COUNCIL - {astra_profile.role}]\n"
            f"Evidence Policy: {astra_profile.evidence_policy}\n"
            "Analyze the inquiry rigorously. Provide a clear, actionable conclusion, "
            "highlight key assumptions, and state any residual uncertainty.\n\n"
            f"Inquiry: {clean_prompt}"
        )

        exec_req = UnifiedExecutionRequest(
            provider="auto",
            agent_role="system_architect",
            prompt=astra_instruction,
            context=clean_context,
            fast_lane=(request.mode == "fast"),
            max_tokens=2000,
        )
        resp = await unified_provider_manager.execute(exec_req)
        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # ── Honest degradation gate ────────────────────────────────────────────────
        # If no model produced output we must NOT report SUCCESS, must not claim
        # empirical verification, and must not assign a confident score. The
        # evidence policy (STRICT_EMPIRICAL) requires returning uncertainty here.
        if resp.degraded:
            logger.warning(
                "[V1_ASK] degraded (no model output): %s", resp.error or "unknown provider failure"
            )
            return InferenceTaskResponse(
                task_id=task_id,
                trace_id=trace_id,
                answer=(
                    "No model provider could be reached for this request, so Inference "
                    "deliberated with zero evidence. No answer is asserted rather than "
                    "fabricating a conclusion."
                ),
                reasoning_summary=(
                    f"Deliberation halted: all model calls failed ({resp.error}). "
                    "Per STRICT_EMPIRICAL policy, low confidence is returned instead of a guess."
                ),
                confidence=DEGRADED_CONFIDENCE,
                uncertainty=1.0,
                evidence=[],
                agents_used=["astra_council"],
                recommendations=[
                    "Configure a provider API key (GEMINI_API_KEYS / GROQ_API_KEYS, etc.)",
                    f"Inspect provider health at /health/providers (failed: {resp.provider_used})",
                    "Retry once the provider pool reports active keys",
                ],
                proposed_actions=[],
                authorization_required=False,
                provider_metadata=ProviderMetadata(
                    provider=resp.provider_used,
                    model=resp.model_used,
                    latency_ms=latency_ms,
                ),
                failure_state=resp.error or "all_provider_calls_failed",
                status="DEGRADED",
                mode_requested=request.mode,
                mode_used="fast",
            )

        # Formulate advisory proposed actions
        advisory_actions: list[ProposedAction] = []
        if "action" in clean_prompt.lower() or "recommend" in clean_prompt.lower() or "fix" in clean_prompt.lower():
            advisory_actions.append(
                ProposedAction(
                    action="review_reasoning_advisory",
                    target="friday_central_os",
                    parameters={"summary": resp.content[:200]},
                    rationale="Advisory action proposed by ASTRA reasoning council.",
                    is_executable_command=False,
                    requires_authorization=True,
                    risk_level="low",
                )
            )

        # Derive the confidence from what actually came back instead of publishing a
        # constant (see _derive_single_call_confidence).
        truncated = (resp.finish_reason or "").lower() in ("length", "max_tokens")
        # A policy substitution (self-hosted tier under LOCAL_PREFERRED) is the intended
        # path, not a fault; only an actual fallback costs confidence.
        served_by_fallback = bool(resp.served_by_provider) and not resp.served_by_policy
        served_from_self_hosted = bool(resp.served_by_policy)
        derived_confidence = _derive_single_call_confidence(
            resp.content, truncated=truncated, served_by_fallback=served_by_fallback
        )
        basis = [
            "one model call, no cross-examination",
            f"provider={resp.provider_used}",
        ]
        if truncated:
            basis.append("output truncated at the token ceiling")
        if served_by_fallback:
            basis.append(f"served by a fallback provider ({resp.served_by_provider})")
        if served_from_self_hosted:
            basis.append("served by the self-hosted tier (LOCAL_PREFERRED)")
        if not (resp.content or "").strip():
            basis.append("empty completion")

        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=resp.content,
            reasoning_summary=(
                f"Synthesized across deliberative council via {resp.provider_used} "
                f"({resp.model_used}). Confidence basis: {', '.join(basis)}."
            ),
            confidence=derived_confidence,
            uncertainty=round(1.0 - derived_confidence, 2),
            evidence=[f"Empirical provider verification via {resp.provider_used}:{resp.model_used}"],
            agents_used=["astra_council", resp.agent_role or "system_architect"],
            recommendations=["Review deliberative findings before initiating state-changing actions."],
            proposed_actions=advisory_actions,
            authorization_required=len(advisory_actions) > 0,
            provider_metadata=ProviderMetadata(
                provider=resp.provider_used,
                model=resp.model_used,
                prompt_tokens=resp.token_usage.get("prompt_tokens", 0),
                completion_tokens=resp.token_usage.get("completion_tokens", 0),
                total_tokens=resp.token_usage.get("total_tokens", 0),
                latency_ms=latency_ms,
            ),
            failure_state=None,
            status="SUCCESS",
            mode_requested=request.mode,
            mode_used="fast",
        )

    except Exception as exc:
        # This is the catch-all for everything the fast path raises. It used to put
        # ``f"...: {exc}"`` into ``answer`` and ``str(exc)`` into ``failure_state``, so a
        # provider's message reached the caller verbatim (measured: a marked secret came back
        # in both fields). The text is logged, scrubbed, under a correlation id instead.
        detail, reference = internal_error(
            logger, exc, doing_what="answer generation", prefix="ask",
        )
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=(
                "No answer was produced: the service hit an internal error. Quote correlation "
                f"id {reference} when reporting this; the details are in the server log."
            ),
            reasoning_summary="Provider invocation failed; fallback activated.",
            confidence=DEGRADED_CONFIDENCE,
            uncertainty=1.0,
            evidence=[],
            agents_used=["astra_council"],
            recommendations=["Verify provider health or retry with fast mode."],
            proposed_actions=[],
            authorization_required=False,
            provider_metadata=ProviderMetadata(
                provider="fallback",
                model="none",
                latency_ms=latency_ms,
            ),
            failure_state=f"internal_error ({reference})",
            status="ERROR",
            mode_requested=request.mode,
            mode_used="fast",
        )


async def _record_task_outcome(
    task_id: str,
    question: str,
    result: str,
    *,
    mode: str,
    status_value: str,
    confidence: float | None,
    metadata: dict[str, Any],
) -> None:
    """Persist a task record for a route that drives the engine directly.

    ``GET /tasks/{task_id}`` is the documented way to read a task back, so every route
    that answers with a ``task_id`` must make that id resolvable. Measured live: a
    ``POST /v1/debate`` returned 200 with ``task_53017bc07162`` while the read-back
    answered 404, because this route never went through ``Orchestrator.process_task``.
    Persistence failure is logged and never fabricates success.
    """
    try:
        await orchestrator.record_task(
            TaskRecord(
                id=task_id,
                question=question,
                mode=mode,
                status=status_value,
                result=result,
                confidence=confidence,
                completed_at=datetime.now(timezone.utc),
                metadata=metadata,
            )
        )
    except Exception as exc:  # noqa: BLE001 - the answer already happened; report, don't mask
        logger.error("[V1_DEBATE] Task record for %s could not be persisted: %s", task_id, exc)


@v1_router.post("/debate", response_model=InferenceTaskResponse, status_code=status.HTTP_200_OK)
async def debate_v1(
    request: DebateRequest,
    x_trace_id: str | None = Header(None, alias="X-Trace-ID"),
) -> InferenceTaskResponse:
    """Multi-agent deliberative debate across the 6 canonical roles.

    Roles: proposer, critic, fact_checker, data_analyst, strategist, synthesizer.
    Guarantees all 13 canonical fields, credential scrubbing, and calibrated uncertainty.
    """
    start_time = time.perf_counter()
    topic = request.topic or "Deliberative system evaluation"
    task_id = request.task_id or f"task_{uuid.uuid4().hex[:12]}"
    trace_id = request.trace_id or x_trace_id or f"trace_{uuid.uuid4().hex[:8]}"

    # 1. Security: Scrub credentials (verified) and wrap untrusted data
    clean_topic, clean_context = _scrub_and_verify(topic, request.context, trace_id)

    if request.untrusted_data:
        isolated_data = wrap_untrusted_data(request.untrusted_data, source=request.untrusted_data_source)
        clean_topic = f"{clean_topic}\n\n[ISOLATED OBSERVATION]:\n{isolated_data}"

    # 2. Check for insufficient data
    is_insufficient, missing_items = _check_insufficient_data(clean_topic, clean_context)
    if is_insufficient:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        await _record_task_outcome(
            task_id,
            clean_topic,
            "Debate halted: insufficient core evidence.",
            mode="debate",
            status_value="completed",
            confidence=DEGRADED_CONFIDENCE,
            metadata={
                "failure_state": "INSUFFICIENT_DATA",
                "missing_data": missing_items,
                "trace_id": trace_id,
                "provider": "debate_council",
            },
        )
        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=(
                "Debate cannot proceed with high confidence due to missing core evidence. "
                f"Missing items: {', '.join(missing_items)}."
            ),
            reasoning_summary="Fact_checker and Data_analyst flagged missing required evidence.",
            confidence=DEGRADED_CONFIDENCE,
            uncertainty=1.0,
            evidence=[],
            agents_used=["proposer", "critic", "fact_checker", "synthesizer"],
            recommendations=[f"Supply required evidence: {item}" for item in missing_items],
            proposed_actions=[],
            authorization_required=False,
            provider_metadata=ProviderMetadata(
                provider="debate_council",
                model="fact_checker_audit",
                latency_ms=latency_ms,
            ),
            failure_state="INSUFFICIENT_DATA",
            status="DEGRADED",
            missing_data=missing_items,
        )

    # 3. Retrieve participating specialist agents for the 6 roles
    required_role_ids = ["proposer", "critic", "fact_checker", "data_analyst", "strategist", "synthesizer"]
    participating_agents: list[Agent] = []
    for rid in required_role_ids:
        agent = agent_registry.get_agent(rid)
        if not agent and rid == "proposer":
            agent = agent_registry.get_agent("researcher")
        if agent:
            participating_agents.append(agent)

    try:
        collab_result = await debate_engine.run_collaboration(
            task_id=task_id,
            question=clean_topic,
            participating_agents=participating_agents if len(participating_agents) >= 2 else None,
            complexity=TaskComplexity.STRATEGIC,
        )
        latency_ms = int((time.perf_counter() - start_time) * 1000)

        # Build advisory proposed actions
        advisory_actions: list[ProposedAction] = [
            ProposedAction(
                action="apply_debate_consensus",
                target="system_architect",
                parameters={"debate_id": collab_result.debate_id},
                rationale="Advisory consensus produced by 6-role multi-agent deliberation.",
                is_executable_command=False,
                requires_authorization=True,
                risk_level="medium",
            )
        ]

        # Extract agents used
        agents_used_ids = [a.id for a in participating_agents] if participating_agents else collab_result.participating_agents

        await _record_task_outcome(
            task_id,
            clean_topic,
            collab_result.final_answer,
            mode="debate",
            status_value="degraded" if collab_result.degraded else "completed",
            confidence=collab_result.confidence,
            metadata={
                "trace_id": trace_id,
                "debate_id": collab_result.debate_id,
                "deliberation_outcome": collab_result.mode_used,
                "agents_used": agents_used_ids,
                "models_used": collab_result.models_used,
                "unresolved_disagreements": collab_result.unresolved_disagreements,
                "degraded": collab_result.degraded,
                "degradation_reasons": collab_result.degradation_reasons,
                "agent_coverage": collab_result.agent_coverage,
                "failed_agents": collab_result.failed_agents,
            },
        )

        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=collab_result.final_answer,
            reasoning_summary=(
                f"Deliberated across {len(agents_used_ids)} specialist roles. "
                f"Consensus mode: {collab_result.mode_used}. Disagreements resolved: {len(collab_result.unresolved_disagreements)}."
            ),
            confidence=collab_result.confidence,
            uncertainty=round(1.0 - collab_result.confidence, 4),
            evidence=collab_result.key_evidence,
            agents_used=agents_used_ids,
            recommendations=[
                "Implement agreed consensus points.",
                "Maintain audit log of dissenting viewpoints.",
            ],
            proposed_actions=advisory_actions,
            authorization_required=True,
            provider_metadata=ProviderMetadata(
                provider="multi_provider_council",
                model="consensus_ensemble",
                fallback_chain=collab_result.models_used,
                total_tokens=collab_result.total_tokens,
                latency_ms=latency_ms,
            ),
            failure_state=None,
            status="SUCCESS",
        )

    except Exception as exc:
        # Both ``answer`` and ``failure_state`` used to interpolate the exception verbatim,
        # so a panel failure published the provider text of every specialist that went dark —
        # measured: "Provider 'groq' has no configured credential..." repeated six times, and
        # with a real provider's 401 the rejected key travels the same path. The client gets
        # what it needs (the debate could not run, why in aggregate, and a correlation id);
        # the exception text goes to the server log where it belongs.
        reference = correlation_id("debate")
        logger.error("[V1_DEBATE] debate execution failure [%s]: %s", reference, exc,
                     exc_info=True)
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        await _record_task_outcome(
            task_id,
            topic,
            f"Debate deliberation encountered an error (correlation id {reference})",
            mode="debate",
            status_value="failed",
            confidence=DEGRADED_CONFIDENCE,
            metadata={"trace_id": trace_id, "error": f"debate failed (correlation id {reference})"},
        )
        return InferenceTaskResponse(
            task_id=task_id,
            trace_id=trace_id,
            answer=(
                "Debate deliberation encountered an error and no consensus was produced. "
                f"Quote correlation id {reference} when reporting this; the details are in "
                "the server log."
            ),
            reasoning_summary="Multi-agent debate interrupted by provider or system error.",
            confidence=DEGRADED_CONFIDENCE,
            uncertainty=1.0,
            evidence=[],
            agents_used=required_role_ids,
            recommendations=["Retry debate with simplified constraints or check provider health."],
            proposed_actions=[],
            authorization_required=False,
            provider_metadata=ProviderMetadata(
                provider="debate_fallback",
                model="none",
                latency_ms=latency_ms,
            ),
            failure_state=f"DEBATE_FAILED (correlation id {reference})",
            status="ERROR",
        )


class ChatMessage(BaseModel):
    role: str = "user"
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: str = Field(default="auto", min_length=1, max_length=200)
    messages: list[ChatMessage] = Field(default_factory=list)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=128000)
    stream: bool = False


#: TASK-REL-030 — the /v1/models catalogue is the gateway's public contract:
#: every entry below was verified against its provider before being listed
#: (provider-direct audit on Server 1, 2026-11-14; the TASK-REL-030 board
#: entry carries the full evidence table). Removed as retired or unservable
#: in this deployment: llama-3.3-70b-versatile and llama-3.1-8b-instant
#: (Groq 404 model_not_found), gemini-2.5-flash (Google 404, "no longer
#: available to new users"), liquid/lfm-2.5-2.6b:free (absent from
#: OpenRouter's live catalogue), cerebras/llama-3.3-70b (no Cerebras keys
#: configured here) and nvidia/nemotron-3-super-120b-a12b (403 with the
#: configured NVIDIA key). Routing resolves the provider from this table
#: FIRST: the previous substring ladder had no nvidia/openrouter branch at
#: all, so those models fell through to groq, failed there, and were
#: silently replaced by the fallback ladder behind an HTTP 200.
MODEL_CATALOG: list[dict[str, str]] = [
    {"id": "gemini-3.8-flash", "owned_by": "google", "provider": "gemini"},
    {"id": "gemini-3.6-flash", "owned_by": "google", "provider": "gemini"},
    # TASK-INF-016: the fast tier, admitted for adaptive routing (the
    # owner's per-task choice: simple -> speed). GeminiProvider's
    # adapter catalogue gained the same id in TASK-INF-015. Admission
    # here is what lets a NAMED fast request serve under its own name:
    # a non-catalogue id would be substituted by REL-043 selection and
    # a serve of it contained as a policy breach. Live generation with
    # this deployment's keys is a post-merge probe (see INF-015).
    {"id": "gemini-3.5-flash-lite", "owned_by": "google", "provider": "gemini"},
    {"id": "openai/gpt-oss-120b", "owned_by": "groq", "provider": "groq"},
    {"id": "qwen/qwen3.8-27b", "owned_by": "groq", "provider": "groq"},
    {"id": "meta-llama/llama-3.3-70b-instruct", "owned_by": "openrouter", "provider": "openrouter"},
    # The nvidia/ prefix usually means NVIDIA NIM, but the ":free" id below
    # is an OpenRouter listing (verified present in its live catalogue) —
    # catalogue ownership, checked first, keeps it off the 403-broken
    # NVIDIA route.
    {"id": "nvidia/nemotron-3.5-lightning:free", "owned_by": "openrouter", "provider": "openrouter"},
]

_CATALOG_PROVIDERS: dict[str, str] = {entry["id"].lower(): entry["provider"] for entry in MODEL_CATALOG}


def _provider_for_model(model: str) -> str:
    """Resolve which provider serves an explicitly requested model.

    Catalogue ownership wins. The substring fallbacks below preserve the
    historical behaviour for non-catalogue ids, with the two branches the
    old ladder lacked (nvidia-prefixed ids, OpenRouter-style free ids)
    added ahead of the generic "openai" match.
    """
    norm_model = (model or "").lower().strip()
    if norm_model in _CATALOG_PROVIDERS:
        return _CATALOG_PROVIDERS[norm_model]
    # TASK-IG-INF-02: a model owned by an operator-configured custom
    # endpoint resolves to that endpoint's provider, ahead of the
    # substring fallbacks (a custom id could contain any substring).
    custom_provider = custom_provider_for_model(norm_model)
    if custom_provider:
        return custom_provider
    if "gemini" in norm_model:
        return "gemini"
    if norm_model.startswith("openai/gpt-oss"):
        # Groq hosts the gpt-oss family under the "openai/" prefix (see the
        # /models catalog: owned_by "groq"). The generic "openai" substring
        # match below would misroute it to the OpenAI provider, which has no
        # credentials here, silently dropping the request to the fallback
        # ladder instead of serving the explicitly requested model.
        return "groq"
    if norm_model.startswith("nvidia/"):
        return "nvidia"
    if norm_model.endswith(":free") or norm_model.startswith("meta-llama/"):
        return "openrouter"
    if any(k in norm_model for k in ("gpt-4", "gpt-3", "o1", "o3", "openai")):
        return "openai"
    if "mistral" in norm_model or "codestral" in norm_model:
        return "mistral"
    if "cerebras" in norm_model:
        return "cerebras"
    return "groq"


def _is_custom_model(model: str) -> bool:
    """Whether a model id is owned by an enabled TASK-IG-INF-02 custom endpoint.

    Custom models are addressable exactly like catalogue models (the
    caller named a real, configured route), so best-suitable
    substitution must not replace them; unlike catalogue models they
    were never benchmark-admitted, so selection never picks one
    unasked either.
    """
    return custom_provider_for_model((model or "").lower().strip()) is not None


# ---------------------------------------------------------------------------
# TASK-REL-043 — best-suitable-model selection (owner policy, 2026-11-15:
# "Inference should give the best suitable model from the models it have").
#
# REL-032 made the catalogue truthful, but a request naming a model the
# gateway does not have (a retired or unknown id) was still forwarded
# verbatim: the provider 404'd, and the gateway's fallback ladder served
# whatever it reached first — observed live, a request for the retired
# llama-3.3-70b-versatile was answered by a free-tier lightweight
# (nvidia/nemotron-3.5-super-vl:free). Under the owner's policy the
# substitute is CHOSEN here, from the verified catalogue only, by declared
# suitability for the request's task type — never by ladder accident. The
# same selection supplies the one bounded retry when a catalogue model's
# own route comes back degraded, so the honest REL-032 503 reaches the
# caller only once the best suitable alternative has also failed.
# Substitution is never silent: the provenance block gains ``selected_as``
# (the suitability basis) and an explicit downgrade flag when the best
# available suitable model is a materially weaker class than requested.
# ---------------------------------------------------------------------------

#: Capability classes by tier value (higher is stronger). The downgrade
#: disclosure compares the requested model's class against the selected
#: substitute's class.
MODEL_CLASS_TIERS: dict[str, int] = {"flagship": 3, "standard": 2, "economy": 1}

#: Declared quality class of every verified-catalogue model. Keys are
#: exactly the MODEL_CATALOG ids; a catalogue id missing here is treated
#: as "standard" by the selection code (never silently top-class).
MODEL_CLASSES: dict[str, str] = {
    "gemini-3.8-flash": "flagship",
    "openai/gpt-oss-120b": "flagship",
    "gemini-3.6-flash": "standard",
    "gemini-3.5-flash-lite": "economy",
    "meta-llama/llama-3.3-70b-instruct": "standard",
    "qwen/qwen3.8-27b": "standard",
    "nvidia/nemotron-3.5-lightning:free": "economy",
}

#: Best-suitable ranking per task type: verified-catalogue ids, best
#: first. Every list ranks the FULL catalogue — selection never leaves
#: the catalogue, and availability filtering (provider health, retry
#: exclusions) happens at selection time, not by editing these lists.
#: Rationale, briefly: the Gemini flashes are the catalogue's only
#: multimodal models and its long-context class; gpt-oss-120b is the
#: strongest reasoner/coder and is served at Groq speed; qwen3.8-27b is
#: the fidelity-proven mid-size coder (TASK-REL-021); llama-3.3-70b is
#: the general 70B instruct; the nemotron :free listing is the economy
#: rung of last resort, not a peer substitute for a flagship request.
MODEL_SUITABILITY: dict[str, list[str]] = {
    "chat": [
        "gemini-3.8-flash",
        "openai/gpt-oss-120b",
        "meta-llama/llama-3.3-70b-instruct",
        "gemini-3.6-flash",
        "qwen/qwen3.8-27b",
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
    ],
    # TASK-INF-016: the adaptive-routing task type for provably small
    # tasks (arithmetic, short lookups, short rewrites — classified by
    # _infer_task_type with the same heuristics FRIDAY's escalation
    # classifier uses). The fast Flash-Lite tier leads; the rest of
    # the ranking is the catalogue's economy-to-flagship ladder so a
    # health-filtered fast pick degrades upward, never off-catalogue.
    "simple": [
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
        "gemini-3.6-flash",
        "qwen/qwen3.8-27b",
        "meta-llama/llama-3.3-70b-instruct",
        "gemini-3.8-flash",
        "openai/gpt-oss-120b",
    ],
    "reasoning": [
        "openai/gpt-oss-120b",
        "gemini-3.8-flash",
        "qwen/qwen3.8-27b",
        "meta-llama/llama-3.3-70b-instruct",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
    ],
    "code": [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "gemini-3.8-flash",
        "meta-llama/llama-3.3-70b-instruct",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
    ],
    "long_context": [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "openai/gpt-oss-120b",
        "meta-llama/llama-3.3-70b-instruct",
        "qwen/qwen3.8-27b",
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
    ],
    "vision": [
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "openai/gpt-oss-120b",
        "meta-llama/llama-3.3-70b-instruct",
        "qwen/qwen3.8-27b",
        "gemini-3.5-flash-lite",
        "nvidia/nemotron-3.5-lightning:free",
    ],
}

#: TASK-IG-INF-01 — declared context windows (tokens) for every
#: verified-catalogue model, matching the provider-verified catalogue
#: in app/routers/operational.py. REL-043's long_context ranking orders
#: candidates, but ranking alone cannot promise a fit: a 500k-token
#: request ranked onto a 131k-window model fails at the provider, or
#: worse, is silently truncated by it. Selection therefore also
#: FILTERS by fit (see _ranked_suitable_models) and discloses overflow
#: when no catalogue window can hold the request (see
#: _select_best_suitable). A catalogue id missing here is treated as
#: window 0 — unknown capacity is never assumed to fit.
MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gemini-3.8-flash": 2097152,
    "gemini-3.6-flash": 2097152,
    "gemini-3.5-flash-lite": 1048576,
    "openai/gpt-oss-120b": 131072,
    "qwen/qwen3.8-27b": 131072,
    "meta-llama/llama-3.3-70b-instruct": 131072,
    "nvidia/nemotron-3.5-lightning:free": 131072,
}

#: TASK-INF-CANON-03 — catalogue models declared vision-capable in the
#: provider-verified catalogue (app/routers/operational.py /models:
#: only the two Gemini flashes carry the "vision" capability).
#: gemini-3.5-flash-lite is NOT declared vision-capable there, so it
#: is not eligible for vision selection until that catalogue verifies
#: it — capability is never assumed from a model family name.
VISION_CAPABLE_MODELS: frozenset[str] = frozenset(
    {"gemini-3.8-flash", "gemini-3.6-flash"}
)

#: Request-size estimation uses the gateway's calibrated estimator
#: constants (TASK-INF-021: 2.6 chars/token, exact form 5/13), imported
#: from app.providers.gateway so selection and the guard can never drift
#: apart (TASK-INF-012). It drives routing fit only, never billing.

#: Fit-filter floor: the context window shared by the catalogue's whole
#: standard tier. A request estimated at or below this fits every
#: catalogue model, so fit filtering cannot change the pick and stays
#: off; above it, only the long-window models can hold the request.
_CONTEXT_FIT_FLOOR_TOKENS = 131072

#: TASK-IG-INF-01-FIX-01: fit-routed oversized requests get a longer
#: end-to-end route deadline. The TASK-INF-035 live probes showed a
#: fit-routed Gemini first attempt needs more than the standard 60 s
#: budget (L3A hit the 60 s budget; L4 served in 60.03 s). The
#: multiplier applies ONLY when best-suitable selection actually ran
#: with fit accounting — the "auto" path keeps the standard budget,
#: because the gateway ladder, not this route, chooses there.
_FIT_ROUTED_TIMEOUT_MULTIPLIER = 2.0


def _estimate_context_tokens(req: ChatCompletionRequest) -> int:
    """Estimated total context a request needs: prompt plus reserved output.

    The reserved output counts against the window because providers
    enforce the window over prompt + completion together.
    """
    chars = sum(len(msg.content or "") for msg in req.messages)
    return chars * TOKEN_ESTIMATE_NUM // TOKEN_ESTIMATE_DEN + max(0, int(req.max_tokens or 0))


def _estimate_prompt_tokens(req: ChatCompletionRequest) -> int:
    """Estimated PROMPT tokens, mirroring the gateway's own estimator.

    TASK-INF-012: the gateway's TASK-REL-047 guard estimates prompt
    tokens at the calibrated 2.6 chars/token (TASK-INF-021;
    app.providers.gateway.estimate_prompt_tokens) and refuses to run an
    over-limit prompt on
    Groq. Selection must estimate identically so it can see the same
    boundary; any drift between the two estimators reopens the gap
    where selection picks a Groq model the gateway will not execute.
    """
    chars = sum(len(msg.content or "") for msg in req.messages)
    return chars * TOKEN_ESTIMATE_NUM // TOKEN_ESTIMATE_DEN


#: Task-type inference hints. Deliberately small and deterministic: the
#: inference reads only the request's shape (model-id hints, prompt text,
#: prompt size) — no model call and no heuristics beyond these tables.
_CODE_HINTS = (
    "```",
    "def ",
    "class ",
    "function ",
    "traceback",
    "stack trace",
    "syntaxerror",
    "compile error",
    "#include",
    "console.log",
)
_REASONING_HINTS = (
    "step by step",
    "prove that",
    "theorem",
    "derive the",
    "logic puzzle",
    "syllogism",
)
_LONG_CONTEXT_MIN_CHARS = 24000

#: TASK-INF-016 — simple-task hints for adaptive routing. These mirror
#: the heuristics FRIDAY's escalation classifier uses (a math
#: expression, a short lookup, a short rewrite): a request of this
#: shape is provably small, so suitability selection may lead with the
#: fast tier instead of a flagship. Complex markers are checked FIRST
#: in _infer_task_type (code fences/markers, long context, reasoning
#: markers) and always win — simple is a narrow, late verdict.
_SIMPLE_MATH_RES = (
    re.compile(r"\b(?:what is|calculate|compute|evaluate)\b[^.?!]{0,60}?\d"),
    re.compile(r"\d+\s*(?:\+|-|\*|/|×|÷)\s*\d+"),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:percent|%)\b"),
    re.compile(r"\b(?:sum|total|average|mean|product|difference|quotient)\s+of\b[^.?!]{0,40}?\d"),
)
_SIMPLE_LOOKUP_RES = (
    re.compile(r"^(?:what|who|when|where|which|how many|how much)\b[^.?!]{0,80}\??$"),
    re.compile(r"\b(?:capital of|meaning of|definition of|translate)\b"),
)
_SIMPLE_REWRITE_RES = (
    re.compile(r"\b(?:rewrite|rephrase|reword|paraphrase|shorten)\b"),
    re.compile(r"\bfix\s+(?:the\s+)?(?:grammar|spelling)\b"),
)


def _looks_simple(text: str) -> bool:
    """Whether a (lowercased) prompt is a provably small task."""
    if any(p.search(text) for p in _SIMPLE_MATH_RES):
        return True
    if len(text) <= 600 and any(p.search(text) for p in _SIMPLE_REWRITE_RES):
        return True
    if len(text) <= 200 and any(p.search(text) for p in _SIMPLE_LOOKUP_RES):
        return True
    return False

#: Requested-class inference for ids the catalogue does not know (the
#: class of a catalogue id is declared in MODEL_CLASSES and always wins).
#: Heuristic by design — it only drives the downgrade DISCLOSURE, and it
#: errs toward flagging: size tokens first, then premium/economy markers.
_FLAGSHIP_SIZE_HINTS = ("405b", "120b", "70b")
_ECONOMY_SIZE_HINTS = ("1b", "3b", "7b", "8b")
_FLAGSHIP_NAME_HINTS = ("gpt-4", "gpt-5", "opus", "ultra", "max", "-pro", "pro-", "sonnet")
_ECONOMY_NAME_HINTS = ("mini", "nano", "lite", "lightning", ":free", "small", "haiku", "instant")


def _infer_task_type(req: ChatCompletionRequest) -> str:
    """Infer the task type for suitability selection from request shape.

    Deterministic and documented: a vision hint in the requested model
    id wins; then code markers in the prompt; then prompt size (long
    context); then reasoning markers; then (TASK-INF-016) the simple
    shapes — arithmetic, short lookups, short rewrites; otherwise
    plain chat.
    """
    model_hint = (req.model or "").lower()
    if "vision" in model_hint or "-vl" in model_hint:
        return "vision"
    text = "\n".join(msg.content for msg in req.messages).lower()
    if any(hint in text for hint in _CODE_HINTS):
        return "code"
    if len(text) >= _LONG_CONTEXT_MIN_CHARS:
        return "long_context"
    if any(hint in text for hint in _REASONING_HINTS):
        return "reasoning"
    # TASK-INF-016: simple is checked LAST, after every complex marker,
    # so a short-but-structural request never falls to the fast tier.
    if _looks_simple(text):
        return "simple"
    return "chat"


def _requested_class(model: str) -> str:
    """Class of the model the caller asked for (downgrade disclosure)."""
    norm = (model or "").lower().strip()
    if norm in MODEL_CLASSES:
        return MODEL_CLASSES[norm]
    if any(hint in norm for hint in _FLAGSHIP_SIZE_HINTS):
        return "flagship"
    if any(hint in norm for hint in _ECONOMY_SIZE_HINTS):
        return "economy"
    if any(hint in norm for hint in _FLAGSHIP_NAME_HINTS):
        return "flagship"
    if any(hint in norm for hint in _ECONOMY_NAME_HINTS):
        return "economy"
    return "standard"


def _provider_available(provider: str) -> bool:
    """Whether a provider is currently fit to be selected (health-aware).

    Consults the gateway's live health tracker — the same singleton the
    gateway records outcomes into. A provider the tracker judges
    unhealthy (e.g. quota-dead on repeated 429s) is not "available" for
    selection. Any failure to consult the tracker fails OPEN (treated as
    available): health is a selection signal, never a reason by itself
    to refuse service.
    """
    try:
        report = model_gateway.get_provider_health(provider)
    except Exception:  # noqa: BLE001 - health lookup must never break routing
        return True
    return bool(getattr(report, "is_healthy", True))


def _ranked_suitable_models(
    task_type: str,
    exclude: set[str] | None = None,
    required_tokens: int = 0,
    groq_over_limit: bool = False,
) -> list[str]:
    """Ranked verified-catalogue candidates for a task type, best first.

    Exclusions (already-tried models) are dropped first. TASK-IG-INF-01's
    context-window fit filter runs next: when ``required_tokens`` is
    positive, candidates whose declared context window cannot hold the
    request are dropped; if NO candidate can hold it, the pool is
    returned ordered by window size, largest first — the caller gets the
    best possible holder, and _select_best_suitable discloses the
    overflow instead of letting the provider truncate in silence.

    TASK-IG-INF-01-FIX-01: fit runs BEFORE the availability overlays.
    Before this fix it ran last, so a provider-health verdict could
    drop every long-window model before fit ever saw them (TASK-INF-035
    L4: route-level health judged Gemini unhealthy, the fit filter then
    ran over 131k-window models only, and the request was served by
    ladder luck, not by the fit choice). The availability overlays now
    filter within the fitting set instead: models whose provider is
    currently unhealthy are dropped, and if health filtering would
    empty the list, the fitting ranking is returned instead — health is
    advisory, the gateway's own ladder remains the backstop, and a
    half-open probe may still succeed. Selection never returns a model
    outside the verified catalogue.

    TASK-REL-049 adds the model-level counterpart of the provider
    filter: servability quarantine (see
    app.providers.model_servability) drops a model that has stopped
    serving even while its provider stays healthy, under the same
    never-empty fallback discipline.

    TASK-INF-012 adds the Groq size-guard overlay: when
    ``groq_over_limit`` is set, the request's estimated prompt exceeds
    the gateway's TASK-REL-047 Groq prompt guard, so Groq-routed
    candidates are dropped — the gateway would divert them to its
    catalogue-blind dynamic fallback ladder, whose free-model serve
    the TASK-REL-043 containment then rejects, turning a servable
    request into a 503. Under the same never-empty discipline as the
    other overlays, if dropping Groq empties the pool the unfiltered
    pool is kept.

    TASK-INF-CANON-03 adds capability eligibility for vision: a
    vision task may only select a model declared vision-capable
    (VISION_CAPABLE_MODELS). Unlike the availability overlays this
    is a hard eligibility constraint, not a preference signal — a
    text-only model cannot serve a vision request at all, and the
    class-tier downgrade disclosure cannot express the loss (a
    flagship text model reads as "no downgrade"). The filter runs
    before fit and the availability overlays, which then operate
    within the capable set under their usual never-empty discipline;
    if exclusions empty the capable set the pool is empty and the
    caller takes the honest no-selection path instead of a
    capability-blind serve.
    """
    ranked = MODEL_SUITABILITY.get(task_type) or MODEL_SUITABILITY["chat"]
    excluded = {(item or "").lower() for item in (exclude or set())}
    pool = [
        model_id
        for model_id in ranked
        if model_id.lower() not in excluded and model_id.lower() in _CATALOG_PROVIDERS
    ]
    # TASK-INF-CANON-03: vision capability eligibility (see docstring).
    if task_type == "vision":
        pool = [model_id for model_id in pool if model_id.lower() in VISION_CAPABLE_MODELS]
    # TASK-IG-INF-01-FIX-01: context-window fit filter FIRST, before
    # the availability overlays — a long-window model must not be
    # removed before fit runs (see the docstring; TASK-INF-035 L4).
    # When nothing fits, the overflow fallback returns the pool ordered
    # by window size, largest first, and the availability overlays are
    # skipped: with nothing fitting, the choice is the largest holder
    # either way, and the overflow is disclosed by the caller.
    if required_tokens > 0 and pool:
        fitting = [
            model_id
            for model_id in pool
            if MODEL_CONTEXT_WINDOWS.get(model_id.lower(), 0) >= required_tokens
        ]
        if fitting:
            pool = fitting
        else:
            return sorted(
                pool,
                key=lambda model_id: MODEL_CONTEXT_WINDOWS.get(model_id.lower(), 0),
                reverse=True,
            )
    healthy = [
        model_id
        for model_id in pool
        if _provider_available(_CATALOG_PROVIDERS[model_id.lower()])
    ]
    pool = healthy or pool
    # TASK-REL-049: model-level servability overlay. A model quarantined
    # by the servability tracker (10+ consecutive non-serves — the
    # gemini-3.8-flash failure shape TASK-INF-005 measured) is dropped
    # even when its provider is healthy; a quarantined model whose
    # probe is due keeps its rank position as a half-open trial. If the
    # overlay would empty the list, the unfiltered pool is kept —
    # servability, like provider health, is a selection signal, never
    # by itself a reason to refuse service.
    visible = [m for m in pool if not model_servability_tracker.is_quarantined(m)]
    probes = [
        m
        for m in pool
        if model_servability_tracker.is_quarantined(m) and model_servability_tracker.probe_due(m)
    ]
    if visible or probes:
        keep = set(visible) | set(probes)
        pool = [m for m in pool if m in keep]
    # TASK-INF-012: Groq size-guard overlay. Runs after the
    # availability overlays, within the fitting set, so the fit
    # filter's overflow fallback still orders the surviving pool.
    if groq_over_limit and pool:
        non_groq = [
            model_id
            for model_id in pool
            if _CATALOG_PROVIDERS[model_id.lower()] != "groq"
        ]
        if non_groq:
            pool = non_groq
    return pool



def _select_best_suitable(
    req: ChatCompletionRequest, exclude: set[str] | None = None
) -> dict[str, Any] | None:
    """Choose the best suitable verified-catalogue model for a request.

    Returns a selection record — chosen model and provider, the
    suitability basis recorded in provenance (``selected_as``), and the
    downgrade disclosure — or None when every catalogue model has been
    excluded (nothing suitable remains to try).
    """
    task_type = _infer_task_type(req)
    # TASK-IG-INF-01: fit-check the selection against declared context
    # windows whenever the estimated request size exceeds the window of
    # the catalogue's standard tier (131,072 — every non-Gemini model).
    # Below that floor every catalogue model can hold the request, so
    # fit cannot change the pick and REL-043 behaviour is untouched.
    # The check applies across task types on purpose: a 500k-token
    # codebase request classifies as "code", and it needs a window
    # that fits exactly as much as a long document does.
    required_tokens = _estimate_context_tokens(req)
    fit_applied = required_tokens > _CONTEXT_FIT_FLOOR_TOKENS
    # TASK-INF-012: mirror the gateway's TASK-REL-047 Groq prompt-size
    # guard at selection time. An over-limit prompt whose ranking is
    # Groq-topped cannot be executed by its pick: the gateway diverts
    # it to the catalogue-blind dynamic ladder and TASK-REL-043
    # containment rejects that serve, so the request 503s even though
    # verified non-Groq models could serve it. Drop Groq candidates
    # for over-limit prompts (never-empty: see _ranked_suitable_models).
    prompt_tokens_estimate = _estimate_prompt_tokens(req)
    groq_over_limit = prompt_tokens_estimate > GROQ_PROMPT_TOKEN_LIMIT
    candidates = _ranked_suitable_models(
        task_type,
        exclude=exclude,
        required_tokens=required_tokens if fit_applied else 0,
        groq_over_limit=groq_over_limit,
    )
    if not candidates:
        return None
    chosen = candidates[0]
    requested_class = _requested_class(req.model)
    served_class = MODEL_CLASSES.get(chosen.lower(), "standard")
    downgrade = MODEL_CLASS_TIERS[served_class] < MODEL_CLASS_TIERS[requested_class]

    # TASK-REL-049: surface the servability state behind this choice —
    # the chosen model's own state, whether it is a half-open probe,
    # and the ranked alternates that were skipped under quarantine
    # (probe-due quarantined models are candidates, not alternates).
    ranked = MODEL_SUITABILITY.get(task_type) or MODEL_SUITABILITY["chat"]
    excluded = {(item or "").lower() for item in (exclude or set())}
    quarantined_alternates = [
        model_servability_tracker.selection_view(model_id)
        for model_id in ranked
        if model_id.lower() in _CATALOG_PROVIDERS
        and model_id.lower() != chosen.lower()
        and model_id.lower() not in excluded
        and model_servability_tracker.is_quarantined(model_id)
        and not model_servability_tracker.probe_due(model_id)
    ]
    record: dict[str, Any] = {
        "model": chosen,
        "provider": _provider_for_model(chosen),
        "task_type": task_type,
        "selected_as": f"best_suitable_for_{task_type}",
        "requested_class": requested_class,
        "served_class": served_class,
        "downgrade": downgrade,
        "servability": model_servability_tracker.selection_view(chosen),
        "quarantined_alternates": quarantined_alternates,
        "probe": model_servability_tracker.is_quarantined(chosen),
        "downgrade_reason": (
            f"requested a {requested_class}-class model; the best available suitable "
            f"model is {chosen} ({served_class}-class)"
            if downgrade
            else None
        ),
        # TASK-INF-012: disclose when the Groq size guard shaped this
        # selection, so provenance shows why a Groq-topped ranking did
        # not serve its top pick.
        "groq_size_guard": (
            {
                "prompt_tokens_estimate": prompt_tokens_estimate,
                "limit": GROQ_PROMPT_TOKEN_LIMIT,
            }
            if groq_over_limit
            else None
        ),
    }
    if task_type == "vision":
        # TASK-INF-CANON-03: disclose the capability constraint that
        # shaped this selection, so provenance shows the pick was
        # restricted to vision-capable catalogue models.
        record["capability_requirement"] = "vision"
    if fit_applied:
        window = MODEL_CONTEXT_WINDOWS.get(chosen.lower(), 0)
        record["estimated_context_tokens"] = required_tokens
        record["context_window"] = window
        # Honest disclosure: the request is larger than every window in
        # the catalogue. The largest holder was still chosen (see
        # _ranked_suitable_models), but the caller must be told the
        # context may not fit — never serve a truncated read as a
        # whole-document answer in silence.
        record["context_overflow"] = required_tokens > window
    return record


@v1_router.get("/models", status_code=status.HTTP_200_OK)
async def list_models() -> dict[str, Any]:
    """OpenAI-compatible models catalog listing available gateway models."""
    configured_models = [
        {"id": entry["id"], "object": "model", "owned_by": entry["owned_by"], "permission": []}
        for entry in MODEL_CATALOG
    ]
    # TASK-IG-INF-02: operator-configured custom endpoint models are
    # listed too (owned_by "custom:<name>") so clients can discover the
    # routes this deployment actually offers.
    for entry in custom_catalog_entries():
        configured_models.append(
            {"id": entry["id"], "object": "model", "owned_by": entry["owned_by"], "permission": []}
        )
    configured_models.append({"id": "auto", "object": "model", "owned_by": "inference", "permission": []})
    return {"object": "list", "data": configured_models}


@v1_router.post("/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """OpenAI-compatible chat completions gateway with streaming and multi-provider fallback."""
    prompt_parts = []
    system_instruction = "You are Inference, the centralized LLM gateway and deliberation engine for the FRIDAY Universe."
    for msg in req.messages:
        if msg.role == "system":
            system_instruction = msg.content
        else:
            prompt_parts.append(f"{msg.role}: {msg.content}")

    prompt = "\n".join(prompt_parts) if prompt_parts else "Hello"
    tokens = max(1, min(int(req.max_tokens or 1024), 128000))

    if req.stream:
        stream_model = req.model if req.model != "auto" else "openai/gpt-oss-120b"
        if (
            req.model != "auto"
            and req.model.lower() not in _CATALOG_PROVIDERS
            and not _is_custom_model(req.model)
        ):
            # TASK-REL-043: the same best-suitable selection as the
            # non-stream path — a named model the gateway does not have
            # is not forwarded to the streaming gateway either.
            stream_selection = _select_best_suitable(req)
            if stream_selection is not None:
                stream_model = stream_selection["model"]
        prov_req = ProviderRequest(
            messages=[ProviderMessage(role=m.role, content=m.content) for m in req.messages],
            system_instruction=system_instruction,
            model=stream_model,
            temperature=req.temperature,
            max_tokens=tokens,
        )
        provider = _provider_for_model(prov_req.model or req.model)

        async def _stream_generator():
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            try:
                async for chunk in model_gateway.stream(provider=provider, request=prov_req, stage_name="chat_stream"):
                    payload = {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
            except Exception as exc:
                error_code = "provider_timeout" if isinstance(exc, ProviderTimeoutError) else "provider_error"
                error_payload = {
                    "error": {
                        "message": "The provider could not complete the stream.",
                        "type": "gateway_error",
                        "code": error_code,
                    }
                }
                yield f"data: {json.dumps(error_payload)}\n\n"
            else:
                end_payload = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_payload)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream_generator(), media_type="text/event-stream")

    exec_tokens = max(50, min(tokens, 8192))
    exec_temp = max(0.0, min(float(req.temperature if req.temperature is not None else 0.7), 2.0))
    exec_provider: Literal["auto", "gemini", "groq", "cerebras", "mistral", "openai", "openrouter", "nvidia", "cohere", "huggingface"]
    if req.model == "auto":
        exec_provider = "auto"
    else:
        exec_provider = _provider_for_model(req.model)

    # TASK-REL-043: best-suitable selection. A named model the gateway
    # does not have is never forwarded verbatim — it can only 404 at the
    # provider and be replaced by ladder accident — so the route selects
    # the best suitable verified-catalogue model up front. Catalogue
    # models execute under their own name exactly as before; `selection`
    # stays None for them unless their route degrades (bounded retry
    # below). `exec_provider` above remains the REQUESTED route and is
    # what the degraded response below reports as `requested_provider`.
    selection: dict[str, Any] | None = None
    attempt_model = req.model
    attempt_provider = exec_provider
    # TASK-REL-049: a catalogue model under servability quarantine is
    # redirected through the same best-suitable selection instead of
    # being executed into the substitution cascade TASK-INF-005
    # measured — unless its probe is due, in which case this request
    # IS the probe and it executes under its own name.
    named_quarantined = (
        req.model != "auto"
        and req.model.lower() in _CATALOG_PROVIDERS
        and model_servability_tracker.is_quarantined(req.model)
        and not model_servability_tracker.probe_due(req.model)
    )
    if (
        req.model != "auto"
        and not _is_custom_model(req.model)
        and (req.model.lower() not in _CATALOG_PROVIDERS or named_quarantined)
    ):
        selection = _select_best_suitable(req)
        if selection is not None:
            attempt_model = selection["model"]
            attempt_provider = selection["provider"]
            if named_quarantined:
                selection["redirected_from_quarantined"] = model_servability_tracker.selection_view(
                    req.model
                )

    # TASK-IG-INF-01-FIX-01: fit accounting for "auto" too. The default
    # path never runs best-suitable selection, so an oversized "auto"
    # request was served with no fit fields in provenance at all
    # (TASK-INF-035 L2: a 400k-char doc served with no fit accounting).
    # The fit record is computed for disclosure ONLY — the serve path is
    # untouched: "auto" still delegates the model choice to the gateway
    # ladder (that is its contract), and this record never selects a
    # model. It is attached to provenance below when fit accounting
    # applies (estimated size above the standard-tier floor); below the
    # floor it stays None and the "auto" path is byte-identical.
    auto_fit: dict[str, Any] | None = None
    if req.model == "auto" and _estimate_context_tokens(req) > _CONTEXT_FIT_FLOOR_TOKENS:
        auto_fit = _select_best_suitable(req)

    async def _execute_custom_once(model: str, provider: str, timeout_s: float | None = None) -> UnifiedExecutionResponse:
        """TASK-IG-INF-02: serve a custom-endpoint model via the gateway.

        UnifiedExecutionRequest.provider is a fixed Literal of built-in
        providers, so custom providers cannot ride the unified manager;
        they execute through model_gateway directly (which owns their
        key pools, rate limiters and health tracking) and the gateway's
        ProviderResponse is adapted to the unified shape. A gateway
        failure becomes a degraded result so the caller's bounded
        REL-043 retry and honest-503 logic apply unchanged.
        """
        started = time.perf_counter()
        try:
            resp = await model_gateway.execute(
                provider,
                ProviderRequest(
                    messages=[ProviderMessage(role=m.role, content=m.content) for m in req.messages],
                    system_instruction=system_instruction,
                    model=model,
                    temperature=exec_temp,
                    max_tokens=exec_tokens,
                    extra_params={"timeout": timeout_s} if timeout_s is not None else {},
                ),
                stage_name="chat_custom_endpoint",
            )
        except Exception as exc:
            return UnifiedExecutionResponse(
                provider_used=provider,
                model_used=model,
                agent_role="system_architect",
                content="",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                timestamp=time.time(),
                status="degraded",
                degraded=True,
                error=f"{provider}: {exc.__class__.__name__}",
            )
        return UnifiedExecutionResponse(
            provider_used=provider,
            model_used=resp.model or model,
            agent_role="system_architect",
            content=resp.content,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            timestamp=time.time(),
            token_usage={
                "prompt_tokens": resp.prompt_tokens or 0,
                "completion_tokens": resp.completion_tokens or 0,
                "total_tokens": resp.total_tokens or 0,
            },
            finish_reason=resp.finish_reason,
            served_by_provider=provider,
        )

    async def _execute_once(model: str, provider: str, timeout_s: float | None = None):
        if provider.startswith("custom-"):
            return await _execute_custom_once(model, provider, timeout_s=timeout_s)
        return await unified_provider_manager.execute(
            UnifiedExecutionRequest(
                provider=provider,  # type: ignore[arg-type]  # pydantic validates the Literal at runtime
                model=None if model == "auto" else model,
                agent_role="system_architect",
                prompt=f"{system_instruction}\n\n{prompt}",
                temperature=exec_temp,
                max_tokens=exec_tokens,
                # Never fast_lane on this surface. "auto" delegates the
                # CHOICE of model; it is not a request for the 60-token
                # fast lane. Passing fast_lane=True for every "auto"
                # caller made the unified manager silently clamp
                # max_tokens to 60, force groq/openai/gpt-oss-20b and
                # replace the system prompt with a 40-word instruction:
                # a caller asking for 2,500 tokens received a 60-token
                # stub with finish_reason="length" and no disclosure
                # (measured live 2026-11-17: 4/4 auto probes at
                # max_tokens=800 stopped at exactly 60). The fast lane
                # stays available only where it is the explicit
                # contract: /v1/ask with mode="fast" and the FRIDAY /ask
                # fast lane, both of which ask for it by name.
                fast_lane=False,
                timeout=timeout_s,
            )
        )

    def _attempt_failed(result) -> bool:
        # TASK-REL-043 containment: an attempt failed the owner's policy
        # when the provider stack reports it degraded — OR when it
        # "succeeded" only by serving a model OUTSIDE the verified
        # catalogue. The gateway's fallback ladder still contains a
        # best-free-model rung (observed live 2026-11-15, minutes after
        # this policy first deployed: the selected gemini-3.8-flash hit
        # the gateway's request deadline and the ladder served
        # nvidia/nemotron-3.5-super-vl:free behind HTTP 200 — the exact
        # substitution the owner banned). Selection at this layer is
        # therefore paired with containment at this layer: a
        # non-catalogue serve counts as a failed attempt, is retried
        # once with the next-best suitable model, and otherwise gets the
        # honest 503 below — never passed through silently. The 'auto'
        # policy path is exempt: delegating the choice is its contract.
        if result.degraded:
            return True
        if req.model == "auto":
            return False
        served = (result.model_used or "").lower()
        if served in _CATALOG_PROVIDERS:
            return False
        # TASK-IG-INF-02 composition: a custom-endpoint model serving
        # under its own explicitly requested name is a legitimate
        # serve, not a ladder breach — containment targets unasked
        # substitutions, and custom models are addressable only when a
        # caller names them explicitly.
        return not (_is_custom_model(req.model) and served == req.model.lower())

    def _record_attempt_outcome(attempted_model: str, result) -> None:
        # TASK-REL-049: feed the servability tracker from the outcomes
        # this layer can actually observe (the unified result's
        # model_used / degraded). Tracking must never break routing, so
        # failures here are swallowed — fail-open, the same philosophy
        # as _provider_available.
        try:
            usage = result.token_usage or {}
            if (
                not result.degraded
                and usage.get("prompt_tokens", 0) == 0
                and usage.get("completion_tokens", 0) == 0
            ):
                # TASK-INF-005 finding 4's signature: an L1 cache
                # replay — no live attempt happened, so no outcome is
                # attributable to any model.
                return
            served_model = (result.model_used or "").lower()
            if attempted_model == "auto":
                if not result.degraded and served_model in _CATALOG_PROVIDERS:
                    model_servability_tracker.record_serve(served_model)
                return
            if result.degraded:
                model_servability_tracker.record_outcome(attempted_model, "failed")
            elif served_model == attempted_model.lower():
                model_servability_tracker.record_outcome(attempted_model, "served")
            else:
                model_servability_tracker.record_outcome(attempted_model, "substituted")
                if served_model in _CATALOG_PROVIDERS:
                    model_servability_tracker.record_serve(served_model)
        except Exception:  # noqa: BLE001 - tracking must never break routing
            pass

    # TASK-INF-010: ONE end-to-end deadline spans the first attempt and the
    # bounded policy retry below. Before this, every _execute_once ran a
    # full gateway execution under its own fresh REQUEST_TIMEOUT budget, so
    # a degraded provider could hold a single HTTP request for ~2x the
    # gateway budget — measured live 2026-11-16: a 24.3s request ending in
    # this 503 (FRD-005 re-run evidence), and a 43.9s repro in which the
    # retry's fresh primary slice alone burned 36.1s on a hanging provider.
    # Each attempt now receives only the budget that remains.
    # TASK-IG-INF-01-FIX-01: a fit-routed oversized request gets a
    # longer end-to-end budget. TASK-INF-035 measured a fit-routed
    # Gemini first attempt at 60.03 s against this 60 s budget — the
    # route cut off a servable request. The extension applies only when
    # best-suitable selection ran with fit accounting (the "auto" path
    # keeps the standard budget; see above). The bounded policy retry
    # shares the same deadline, so the extension covers it too.
    fit_routed = selection is not None and "estimated_context_tokens" in selection
    route_timeout = float(settings.REQUEST_TIMEOUT or 60.0)
    if fit_routed:
        route_timeout *= _FIT_ROUTED_TIMEOUT_MULTIPLIER
    route_deadline = time.monotonic() + route_timeout

    def _remaining_budget() -> float:
        return route_deadline - time.monotonic()

    res = await _execute_once(
        attempt_model, attempt_provider, timeout_s=max(_remaining_budget(), 0.1)
    )
    _record_attempt_outcome(attempt_model, res)
    if _attempt_failed(res) and req.model != "auto":
        # One bounded policy retry: the best suitable catalogue model
        # that has not been tried yet (for a catalogue request, the
        # requested model itself is excluded). Only a retry that passes
        # the policy is served; otherwise the first failed result stands
        # and the honest 503 below reports it — best-suitable service
        # first, refusal only when nothing suitable could answer.
        retry = _select_best_suitable(
            req, exclude={req.model.lower(), attempt_model.lower()}
        )
        if retry is not None:
            remaining = _remaining_budget()
            if remaining < 2.0:
                # TASK-INF-010: no useful gateway pass fits in what is left
                # of the shared budget. Starting the retry anyway would
                # either be cut off mid-ladder or (pre-fix) silently open a
                # second full budget; the first failed result stands.
                logger.info(
                    "CHAT: Skipping the policy retry for model '%s': only %.2fs of the "
                    "shared request budget remains (TASK-INF-010).",
                    req.model,
                    remaining,
                )
            else:
                retry_res = await _execute_once(
                    retry["model"], retry["provider"], timeout_s=remaining
                )
                _record_attempt_outcome(retry["model"], retry_res)
                if not _attempt_failed(retry_res):
                    res = retry_res
                    selection = retry
    if _attempt_failed(res):
        # TASK-REL-030: a degraded unified result means NO model answered.
        # The pre-fix handler returned it as HTTP 200 with an empty
        # completion, presenting an infrastructure failure as a successful
        # answer. Fail honestly instead, in the REL-026 shape: a retryable
        # error naming the requested route and the public failure reason.
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": {
                    "message": res.error
                    or (
                        "No provider could answer this request."
                        if res.degraded
                        else "The request could only be served by a model outside the verified catalogue, which the model-selection policy does not allow."
                    ),
                    "type": "gateway_error",
                    "code": "provider_degraded",
                },
                "requested_model": req.model,
                "requested_provider": exec_provider,
                "retryable": True,
            },
        )
    created = int(time.time())
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    usage = res.token_usage or {}
    usage_block: dict[str, Any] = {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }
    if usage.get("reasoning_tokens") is not None:
        # TASK-INF-009: OpenAI-shaped detail. completion_tokens above
        # counts VISIBLE output; reasoning_tokens is the hidden thinking
        # share, already included in total_tokens. Reporting it closes
        # the previously unexplained gap between the three numbers (and
        # is how a still-truncated answer's cost stays attributable).
        usage_block["completion_tokens_details"] = {
            "reasoning_tokens": usage["reasoning_tokens"]
        }
    body: dict[str, Any] = {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created,
        "model": res.model_used or req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": res.content,
                },
                # Missing metadata is unknown, not proof of completed generation.
                "finish_reason": res.finish_reason,
            }
        ],
        "usage": usage_block,
    }
    # TASK-REL-030: fallback substitution is legitimate gateway behaviour,
    # but it must never be silent. When a different provider or model than
    # the one requested produced the answer, say so in the body (the
    # OpenAI-shaped fields above stay intact for compatible clients).
    served_model = res.model_used or req.model
    substituted = bool(
        (res.served_by_provider and res.served_by_provider != exec_provider)
        or (req.model != "auto" and served_model != req.model)
    )
    if substituted:
        body["provenance"] = {
            "requested_model": req.model,
            "requested_provider": exec_provider,
            "served_by_provider": res.provider_used,
            "served_by_model": served_model,
            "served_by_policy": bool(res.served_by_policy),
            "fallback_reason": res.fallback_reason,
        }
        if selection is not None:
            # TASK-REL-043: this substitute was CHOSEN by the suitability
            # policy, not reached by ladder accident — record the basis,
            # the model the policy picked (the gateway ladder may still
            # have moved on from it; served_by_model above is the truth
            # about what answered), and the explicit downgrade flag when
            # the best available suitable model is a weaker class than
            # the caller asked for.
            body["provenance"]["selected_as"] = selection["selected_as"]
            body["provenance"]["selected_model"] = selection["model"]
            body["provenance"]["downgrade"] = selection["downgrade"]
            body["provenance"]["downgrade_reason"] = selection["downgrade_reason"]
            if "capability_requirement" in selection:
                # TASK-INF-CANON-03: the capability constraint behind
                # this pick (vision picks come only from the declared
                # vision-capable catalogue set).
                body["provenance"]["capability_requirement"] = selection[
                    "capability_requirement"
                ]

            if "context_overflow" in selection:
                # TASK-IG-INF-01: surface the fit accounting — the
                # estimated request size, the chosen model's declared
                # window, and whether the request overflows every
                # window in the catalogue.
                body["provenance"]["estimated_context_tokens"] = selection[
                    "estimated_context_tokens"
                ]
                body["provenance"]["context_window"] = selection["context_window"]
                body["provenance"]["context_overflow"] = selection["context_overflow"]
                if fit_routed:
                    # TASK-IG-INF-01-FIX-01: the extended route budget
                    # this fit-routed request ran under, so the live
                    # re-probe can see the extension applied.
                    body["provenance"]["route_timeout_seconds"] = route_timeout

            # TASK-REL-049: the servability state behind the choice —
            # the chosen model's own state, whether it is a half-open
            # probe, the ranked alternates skipped under quarantine,
            # and (when the caller's named model was redirected) the
            # quarantined state it was redirected away from.
            body["provenance"]["servability"] = {
                "chosen": selection["servability"],
                "quarantined_alternates": selection["quarantined_alternates"],
                "probe": selection["probe"],
            }
            if selection.get("redirected_from_quarantined") is not None:
                body["provenance"]["servability"]["redirected_from_quarantined"] = selection[
                    "redirected_from_quarantined"
                ]
    # TASK-IG-INF-01-FIX-01: "auto" fit disclosure. The ladder chose
    # the model (that is the "auto" contract), but the provenance still
    # says whether the request fit the window of the model the policy
    # would have picked. Runs whether or not a substitution was
    # recorded — the fit accounting is about the request size, not
    # about which provider answered. "fit_selected_model" names the
    # model whose window the accounting describes; unlike
    # "selected_model" above, nothing was selected for execution here.
    if auto_fit is not None and "estimated_context_tokens" in auto_fit:
        provenance = body.setdefault(
            "provenance",
            {
                "requested_model": req.model,
                "requested_provider": exec_provider,
            },
        )
        provenance["estimated_context_tokens"] = auto_fit["estimated_context_tokens"]
        provenance["context_window"] = auto_fit["context_window"]
        provenance["context_overflow"] = auto_fit["context_overflow"]
        provenance["fit_selected_model"] = auto_fit["model"]
    return body



