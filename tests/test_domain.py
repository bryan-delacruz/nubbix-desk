import pytest
from pydantic import ValidationError

from src.domain.errors import LLMError, TicketServiceError, ToolInputError
from src.domain.models import Domain, RouteDecision
from src.domain.stopping import (
    Budget,
    ErrorAction,
    StopReason,
    call_signature,
    limit_reached,
    triage,
)


def test_route_rejects_unknown_domain():
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"domains": ["Legal"], "intent": "question"})


def test_route_requires_domain_inside_scope_and_drops_it_outside():
    with pytest.raises(ValidationError):
        RouteDecision(domains=[], intent="question")
    assert RouteDecision(domains=[Domain.HR], intent="out_of_scope").domains == []


def test_route_deduplicates_domains():
    assert RouteDecision(domains=["IT", "IT", "HR"], intent="question").domains == [Domain.IT, Domain.HR]


@pytest.mark.parametrize("steps,cost,elapsed,expected", [
    (8, 0, 0, StopReason.MAX_STEPS), (1, 0.02, 0, StopReason.BUDGET), (1, 0, 90, StopReason.TIMEOUT), (1, 0.001, 1, None),
])
def test_limit_reached(steps, cost, elapsed, expected):
    assert limit_reached(steps, cost, elapsed, Budget()) == expected


def test_budget_rejects_invalid_values():
    with pytest.raises(ValueError):
        Budget(max_steps=0)


def test_call_signature_ignores_case_and_key_order():
    assert call_signature("t", {"a": " X ", "b": 1}) == call_signature("t", {"b": 1, "a": "x"})


@pytest.mark.parametrize("error,action", [
    (ToolInputError("x"), ErrorAction.FEEDBACK),
    (TicketServiceError("NOT_FOUND", "x"), ErrorAction.FEEDBACK),
    (TicketServiceError("UNAVAILABLE", "x"), ErrorAction.RETRY),
    (TicketServiceError("INTERNAL", "x"), ErrorAction.ABORT),
    (LLMError("x", transient=True), ErrorAction.RETRY),
    (LLMError("x"), ErrorAction.ABORT),
    (TimeoutError(), ErrorAction.RETRY),
    (RuntimeError(), ErrorAction.ABORT),
])
def test_triage(error, action):
    assert triage(error) == action
