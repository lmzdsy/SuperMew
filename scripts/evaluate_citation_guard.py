from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from backend.agent.models import ModelRegistry, ModelRole
from backend.core.settings import get_settings
from backend.rag.citation_guard import CitationGuard, CitationGuardMode


class EvaluationDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    page_number: int | str | None = None
    text: str = Field(min_length=1)


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    documents: list[EvaluationDocument] = Field(min_length=1)
    expected_violation: bool | None = None
    required_answer_terms: list[str] = Field(default_factory=list)
    forbidden_answer_terms: list[str] = Field(default_factory=list)


def load_cases(path: Path) -> list[EvaluationCase]:
    cases = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        if not line.strip():
            continue
        try:
            cases.append(EvaluationCase.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"{path}:{line_number}: invalid case: {exc}") from exc
    if not cases:
        raise ValueError("evaluation dataset is empty")
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("evaluation case ids must be unique")
    return cases


def percentile(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("summary field must be an integer")
    return value


def summarize(results: list[dict[str, object]]) -> dict[str, object]:
    claims = sum(_as_int(item["claim_count"]) for item in results)
    supported = sum(_as_int(item["supported_count"]) for item in results)
    labeled = 0
    correct = 0
    false_positive = 0
    false_negative = 0
    repair_checks = 0
    repair_checks_passed = 0
    for item in results:
        expected = item.get("expected_violation")
        predicted = item.get("predicted_violation")
        if expected is None or predicted is None:
            continue
        labeled += 1
        if expected == predicted:
            correct += 1
        elif expected is False and predicted is True:
            false_positive += 1
        elif expected is True and predicted is False:
            false_negative += 1
        constraint_result = item.get("answer_constraints_passed")
        if constraint_result is not None:
            repair_checks += 1
            if constraint_result is True:
                repair_checks_passed += 1
    elapsed = [_as_int(item["elapsed_ms"]) for item in results]
    return {
        "cases": len(results),
        "claims": claims,
        "supported_claims": supported,
        "violations": sum(_as_int(item["violation_count"]) for item in results),
        "support_rate": round(supported / claims, 4) if claims else None,
        "statuses": dict(Counter(str(item["status"]) for item in results)),
        "expected_violation_labels": labeled,
        "label_accuracy": round(correct / labeled, 4) if labeled else None,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "answer_constraint_checks": repair_checks,
        "answer_constraint_checks_passed": repair_checks_passed,
        "mean_elapsed_ms": round(sum(elapsed) / len(elapsed), 1) if elapsed else 0,
        "p95_elapsed_ms": percentile(elapsed, 0.95),
    }


async def evaluate(
    cases: list[EvaluationCase],
    *,
    guard: CitationGuard,
) -> dict[str, object]:
    results: list[dict[str, object]] = []
    for case in cases:
        outcome = await guard.arun(
            answer=case.answer,
            question=case.question,
            documents=[document.model_dump() for document in case.documents],
        )
        predicted = None
        if outcome.status not in {"error"}:
            predicted = outcome.metrics.violation_count > 0 or (
                outcome.status == "fallback"
            )
        constraints_passed: bool | None = None
        if case.required_answer_terms or case.forbidden_answer_terms:
            constraints_passed = all(
                term in outcome.content for term in case.required_answer_terms
            ) and not any(
                term in outcome.content for term in case.forbidden_answer_terms
            )
        results.append(
            {
                "id": case.id,
                "status": outcome.status,
                "changed": outcome.changed,
                "claim_count": outcome.metrics.claim_count,
                "supported_count": outcome.metrics.supported_count,
                "partial_count": outcome.metrics.partial_count,
                "unsupported_count": outcome.metrics.unsupported_count,
                "uncited_count": outcome.metrics.uncited_count,
                "violation_count": outcome.metrics.violation_count,
                "support_rate": outcome.metrics.support_rate,
                "repair_attempted": outcome.repair_attempted,
                "repair_applied": outcome.repair_applied,
                "fallback_applied": outcome.fallback_applied,
                "elapsed_ms": outcome.elapsed_ms,
                "error_code": outcome.error_code,
                "expected_violation": case.expected_violation,
                "predicted_violation": predicted,
                "answer_constraints_passed": constraints_passed,
            }
        )
    return {
        "guard_mode": guard.mode,
        "results": results,
        "summary": summarize(results),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG citation guard on JSONL cases."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("audit", "enforce"),
        default=None,
        help="override RAG_CITATION_GUARD_MODE",
    )
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = get_settings()
    mode: CitationGuardMode = args.mode or settings.rag.citation_guard_mode
    if mode == "off":
        raise SystemExit("Citation guard is off; pass --mode audit or enforce.")
    cases = load_cases(args.dataset)
    registry = ModelRegistry(settings=settings.models)
    guard = CitationGuard.from_models(
        mode=mode,
        verifier_model=registry.get(ModelRole.GRADER),
        repair_model=registry.get(ModelRole.ANSWER),
        structured_output_method=settings.models.structured_output_method,
        timeout_seconds=settings.rag.citation_guard_timeout_seconds,
        maximum_claims=settings.rag.citation_guard_max_claims,
        maximum_evidence_characters=(
            settings.rag.citation_guard_max_evidence_characters
        ),
    )
    report = asyncio.run(evaluate(cases, guard=guard))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
