from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from backend.agent.context import AgentRuntimeContext, RuntimeBudget
from backend.agent.middleware import TerminalResponseMiddleware
from backend.agent.runtime import AgentRuntime
from backend.core.settings import RagSettings
from backend.rag.citation_guard import (
    CITATION_GUARD_FALLBACK_ANSWER,
    CitationAudit,
    CitationGuard,
    CitationRepair,
    ClaimAssessment,
    RawCitationAudit,
    RawClaimAssessment,
    format_evidence,
    normalize_audit,
)
from backend.runs.request_context import RunRequestContext


class RecordingInvoker:
    def __init__(self, *responses: BaseModel | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[type[BaseModel], str]] = []

    async def __call__(
        self,
        schema: type[BaseModel],
        prompt: str,
    ) -> BaseModel:
        self.calls.append((schema, prompt))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _documents() -> list[dict[str, object]]:
    return [
        {
            "filename": "星云投影仪 X1 产品手册",
            "page_number": 2,
            "text": "星云投影仪 X1 在节能模式下的标称续航为 18 小时。",
        },
        {
            "filename": "星云投影仪 X1 产品手册",
            "page_number": 3,
            "text": "使用随附的 65 W 充电器时，完全充满需要 2.5 小时。",
        },
        {
            "filename": "星云投影仪 X1 产品手册",
            "page_number": 2,
            "text": "标准模式下的标称续航为 7 小时。",
        },
    ]


def _trace_documents() -> list[dict[str, object]]:
    documents = []
    for index, item in enumerate(_documents(), 1):
        documents.append(
            {
                **item,
                "chunk_id": f"chunk-{index}",
                "document_id": "doc-smoke",
                "document_version_id": "docver-smoke",
                "section_id": f"section-{index}",
                "index_version": "catalog-v1",
                "chunk_level": 2,
            }
        )
    return documents


def _context() -> tuple[RunRequestContext, AgentRuntimeContext]:
    request_context = RunRequestContext.create(
        user_id="alice",
        thread_id="thread-1",
        tenant_id="default",
    )
    context = AgentRuntimeContext(
        request_context=request_context,
        user_id="alice",
        thread_id="thread-1",
        run_id="run-1",
        budget=RuntimeBudget(
            recursion_limit=32,
            max_model_calls=4,
            max_tool_calls=6,
            max_repeated_tool_calls=2,
            max_context_tokens=200,
            response_reserve_tokens=40,
        ),
    )
    return request_context, context


def _guard(
    *,
    mode: str,
    verifier: RecordingInvoker,
    repairer: RecordingInvoker | None = None,
) -> CitationGuard:
    return CitationGuard(
        mode=mode,  # type: ignore[arg-type]
        verifier=verifier,
        repairer=repairer or RecordingInvoker(),
        timeout_seconds=1,
        maximum_claims=4,
        maximum_evidence_characters=1024,
    )


def test_normalize_audit_distinguishes_partial_bad_and_missing_citations() -> None:
    raw = CitationAudit(
        claims=[
            ClaimAssessment(
                claim="X1 节能模式续航 18 小时。[1]",
                cited_ids=[1],
                verdict="supported",
            ),
            ClaimAssessment(
                claim="X1 充满需要 2 小时。[2]",
                cited_ids=[2],
                verdict="partial",
                reason="证据写的是 2.5 小时。",
            ),
            ClaimAssessment(
                claim="X1 防水等级为 IP68。[99]",
                cited_ids=[99],
                verdict="supported",
            ),
            ClaimAssessment(
                claim="X1 重量为 500 克。",
                cited_ids=[1],
                verdict="supported",
            ),
        ]
    )

    audit, metrics = normalize_audit(raw, evidence_count=3, maximum_claims=4)

    assert [item.verdict for item in audit.claims] == [
        "supported",
        "partial",
        "unsupported",
        "uncited",
    ]
    assert audit.claims[2].cited_ids == []
    assert metrics.claim_count == 4
    assert metrics.supported_count == 1
    assert metrics.violation_count == 3
    assert metrics.support_rate == 0.25


def test_normalize_audit_maps_markers_from_original_answer_not_model_claims() -> None:
    raw = CitationAudit(
        claims=[
            ClaimAssessment(
                claim="星云 X1 的标称续航为 18 小时。",
                cited_ids=[99],
                verdict="supported",
            ),
            ClaimAssessment(
                claim="重量为 500 克。",
                cited_ids=[1],
                verdict="supported",
            ),
        ]
    )
    answer = "星云 X1 的标称续航为 **18 小时**[1][2]。 重量为 500 克。"

    audit, metrics = normalize_audit(
        raw,
        evidence_count=3,
        maximum_claims=4,
        answer=answer,
    )

    assert audit.claims[0].cited_ids == [1, 2]
    assert audit.claims[0].verdict == "supported"
    assert audit.claims[1].cited_ids == []
    assert audit.claims[1].verdict == "uncited"
    assert metrics.supported_count == 1
    assert metrics.uncited_count == 1


def test_format_evidence_keeps_all_citation_numbers_within_budget() -> None:
    documents = [
        {"filename": f"manual-{index}.pdf", "text": "证据" * 1000}
        for index in range(1, 5)
    ]

    evidence = format_evidence(documents, maximum_characters=2048)

    assert all(f"[{index}] manual-{index}.pdf" in evidence for index in range(1, 5))
    assert len(evidence) <= 2048
    assert "truncated" in evidence


@pytest.mark.asyncio
async def test_audit_mode_reports_violations_without_rewriting_or_repairing() -> None:
    verifier = RecordingInvoker(
        RawCitationAudit(
            claims=[
                RawClaimAssessment(
                    claim="X1 节能模式续航 18 小时。",
                    cited_ids=[1],
                    verdict="supported",
                ),
                RawClaimAssessment(
                    claim="X1 充满需要 2 小时。",
                    cited_ids=[2],
                    verdict="partial",
                ),
            ]
        )
    )
    repairer = RecordingInvoker()
    guard = _guard(mode="audit", verifier=verifier, repairer=repairer)
    answer = "X1 节能模式续航 18 小时[1]。 X1 充满需要 2 小时[2]。"

    outcome = await guard.arun(
        answer=answer,
        question="X1 的续航和充电时间？",
        documents=_documents(),
    )

    assert outcome.content == answer
    assert outcome.changed is False
    assert outcome.status == "violations"
    assert outcome.metrics.claim_count == 2
    assert outcome.metrics.violation_count == 1
    assert outcome.repair_attempted is False
    assert repairer.calls == []
    assert verifier.calls[0][0] is RawCitationAudit
    assert "[1] 星云投影仪 X1 产品手册 page 2" in verifier.calls[0][1]


@pytest.mark.asyncio
async def test_enforce_mode_repairs_once_and_records_structured_finding() -> None:
    verifier = RecordingInvoker(
        RawCitationAudit(
            claims=[
                RawClaimAssessment(
                    claim="X1 充满需要 2 小时。[2]",
                    cited_ids=[2],
                    verdict="partial",
                    reason="证据写的是 2.5 小时。",
                )
            ]
        )
    )
    repairer = RecordingInvoker(
        CitationRepair(revised_answer="X1 完全充满需要 2.5 小时。[2]")
    )
    guard = _guard(mode="enforce", verifier=verifier, repairer=repairer)

    outcome = await guard.arun(
        answer="X1 完全充满需要 2 小时。[2]",
        question="X1 完全充满需要多久？",
        documents=_documents(),
    )

    assert outcome.status == "repaired"
    assert outcome.changed is True
    assert outcome.content == "X1 完全充满需要 2.5 小时。[2]"
    assert outcome.repair_attempted is True
    assert outcome.repair_applied is True
    assert len(verifier.calls) == 1
    assert len(repairer.calls) == 1
    assert repairer.calls[0][0] is CitationRepair
    assert "AUDIT_FINDINGS" in repairer.calls[0][1]
    assert "证据写的是 2.5 小时" in repairer.calls[0][1]


@pytest.mark.asyncio
async def test_supported_answer_passes_without_repair_call() -> None:
    verifier = RecordingInvoker(
        RawCitationAudit(
            claims=[
                RawClaimAssessment(
                    claim="X1 在节能模式下的标称续航为 18 小时。[1]",
                    cited_ids=[1],
                    verdict="supported",
                )
            ]
        )
    )
    repairer = RecordingInvoker()
    guard = _guard(mode="enforce", verifier=verifier, repairer=repairer)
    answer = "X1 在节能模式下的标称续航为 18 小时[1]。"

    outcome = await guard.arun(
        answer=answer,
        question="节能模式续航多久？",
        documents=_documents(),
    )

    assert outcome.status == "passed"
    assert outcome.content == answer
    assert outcome.changed is False
    assert outcome.metrics.support_rate == 1.0
    assert repairer.calls == []


@pytest.mark.asyncio
async def test_audit_timeout_keeps_original_answer_and_returns_safe_error_code() -> (
    None
):
    guard = _guard(
        mode="audit",
        verifier=RecordingInvoker(TimeoutError("slow verifier")),
    )
    answer = "X1 的标称续航为 18 小时。[1]"

    outcome = await guard.arun(
        answer=answer,
        question="续航多久？",
        documents=_documents(),
    )

    assert outcome.status == "error"
    assert outcome.content == answer
    assert outcome.changed is False
    assert outcome.error_code == "CITATION_GUARD_AUDIT_TIMEOUT"
    assert "slow verifier" not in outcome.trace_fields(mode="audit").values()


@pytest.mark.asyncio
async def test_enforce_verifier_failure_refuses_to_publish_unverified_answer() -> None:
    guard = _guard(
        mode="enforce",
        verifier=RecordingInvoker(RuntimeError("private upstream detail")),
    )

    outcome = await guard.arun(
        answer="X1 的标称续航为 18 小时。[1]",
        question="续航多久？",
        documents=_documents(),
    )

    assert outcome.status == "fallback"
    assert outcome.content == CITATION_GUARD_FALLBACK_ANSWER
    assert outcome.changed is True
    assert outcome.fallback_applied is True
    assert outcome.error_code == "CITATION_GUARD_AUDIT_FAILED"
    assert "private upstream detail" not in str(outcome.trace_fields(mode="enforce"))


@pytest.mark.asyncio
async def test_enforce_repair_failure_also_uses_safe_fallback() -> None:
    verifier = RecordingInvoker(
        RawCitationAudit(
            claims=[
                RawClaimAssessment(
                    claim="X1 充满需要 2 小时。[2]",
                    cited_ids=[2],
                    verdict="partial",
                )
            ]
        )
    )
    repairer = RecordingInvoker(RuntimeError("repair failed"))
    guard = _guard(mode="enforce", verifier=verifier, repairer=repairer)

    outcome = await guard.arun(
        answer="X1 充满需要 2 小时。[2]",
        question="充满需要多久？",
        documents=_documents(),
    )

    assert outcome.status == "fallback"
    assert outcome.content == CITATION_GUARD_FALLBACK_ANSWER
    assert outcome.metrics.violation_count == 1
    assert outcome.repair_attempted is True
    assert outcome.repair_applied is False
    assert outcome.fallback_applied is True


@pytest.mark.asyncio
async def test_terminal_middleware_enforce_replaces_answer_and_annotates_rag_trace() -> (
    None
):
    request_context, context = _context()
    request_context.store_rag_trace(
        {
            "route": "answer",
            "retrieval_status": "answerable",
            "retrieved_chunks": _trace_documents(),
        }
    )
    guard = _guard(
        mode="enforce",
        verifier=RecordingInvoker(
            RawCitationAudit(
                claims=[
                    RawClaimAssessment(
                        claim="X1 充满需要 2 小时。[2]",
                        cited_ids=[2],
                        verdict="partial",
                        reason="证据写的是 2.5 小时。",
                    )
                ]
            )
        ),
        repairer=RecordingInvoker(
            CitationRepair(revised_answer="X1 完全充满需要 2.5 小时。[2]")
        ),
    )
    draft = "X1 完全充满需要 2 小时。[2]"
    try:
        update = await TerminalResponseMiddleware(citation_guard=guard).aafter_agent(
            {
                "messages": [
                    HumanMessage(content="X1 完全充满需要多久？"),
                    AIMessage(content=draft),
                ]
            },
            SimpleNamespace(context=context),
        )
        trace = request_context.rag_trace_snapshot()
        events = list(context.trace_events)
    finally:
        request_context.close()

    assert update is not None
    assert update["messages"][0].text == "X1 完全充满需要 2.5 小时。[2]"
    assert trace is not None
    assert trace["citation_guard_mode"] == "enforce"
    assert trace["citation_guard_status"] == "repaired"
    assert trace["citation_guard_claim_count"] == 1
    assert trace["citation_guard_violation_count"] == 1
    assert trace["citation_guard_repair_applied"] is True
    event = next(
        item for item in events if item["stage"] == "rag.citation_guard.completed"
    )
    assert event["citation_guard_status"] == "repaired"
    assert draft not in json.dumps(event, ensure_ascii=False)
    assert "证据写的是 2.5 小时" not in json.dumps(event, ensure_ascii=False)


@pytest.mark.asyncio
async def test_terminal_middleware_audit_keeps_answer_but_persists_metrics() -> None:
    request_context, context = _context()
    request_context.store_rag_trace(
        {
            "route": "answer",
            "retrieval_status": "answerable",
            "retrieved_chunks": _trace_documents(),
        }
    )
    guard = _guard(
        mode="audit",
        verifier=RecordingInvoker(
            RawCitationAudit(
                claims=[
                    RawClaimAssessment(
                        claim="X1 重量为 500 克。",
                        cited_ids=[],
                        verdict="unsupported",
                    )
                ]
            )
        ),
    )
    try:
        update = await TerminalResponseMiddleware(citation_guard=guard).aafter_agent(
            {
                "messages": [
                    HumanMessage(content="X1 重量多少？"),
                    AIMessage(content="X1 重量为 500 克。"),
                ]
            },
            SimpleNamespace(context=context),
        )
        trace = request_context.rag_trace_snapshot()
    finally:
        request_context.close()

    assert update is None
    assert trace is not None
    assert trace["citation_guard_mode"] == "audit"
    assert trace["citation_guard_status"] == "violations"
    assert trace["citation_guard_uncited_count"] == 1
    assert trace["citation_guard_violation_count"] == 1


def test_enforce_mode_buffers_only_after_a_rag_trace_exists() -> None:
    request_context, context = _context()
    context.citation_guard_enforce = True
    runtime = AgentRuntime(agent=SimpleNamespace(), context=context)
    try:
        assert runtime._requires_terminal_buffering() is False
        request_context.store_rag_trace(
            {
                "route": "answer",
                "retrieval_status": "answerable",
                "retrieved_chunks": _trace_documents(),
            }
        )
        assert runtime._requires_terminal_buffering() is True
    finally:
        request_context.close()


def test_citation_guard_settings_default_off_and_validate_mode() -> None:
    settings = RagSettings(_env_file=None)
    assert settings.citation_guard_mode == "off"
    assert settings.citation_guard_max_claims == 12

    enabled = RagSettings(
        _env_file=None,
        RAG_CITATION_GUARD_MODE="enforce",
        RAG_CITATION_GUARD_MAX_CLAIMS=8,
        RAG_CITATION_GUARD_MAX_EVIDENCE_CHARACTERS=8192,
    )
    assert enabled.citation_guard_mode == "enforce"
    assert enabled.citation_guard_max_claims == 8
    assert enabled.citation_guard_max_evidence_characters == 8192

    with pytest.raises(ValidationError):
        RagSettings(_env_file=None, RAG_CITATION_GUARD_MODE="invalid")
