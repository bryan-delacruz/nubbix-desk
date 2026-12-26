import json

import pytest

from agents.handwritten_agent import (
    OUT_OF_SCOPE_ANSWER,
    HandwrittenAgent,
    ModelTurn,
    ToolCall,
)
from agents.tools import DeskTools
from src.domain.errors import LLMError
from src.domain.models import Usage
from src.domain.stopping import Budget
from tests.fakes import FakeKnowledge, FakeTickets


class ScriptedModel:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.calls = 0

    async def respond(self, system, items, tools, max_tokens):
        self.calls += 1
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def turn(text="", *calls):
    tool_calls = [ToolCall(f"c{n}", name, json.dumps(args)) for n, (name, args) in enumerate(calls)]
    return ModelTurn(text, tool_calls, Usage("gpt-6-luna", 1000, 100), [])


def agent(model, budget: Budget | None = None, clock=None):
    tools = DeskTools(FakeKnowledge(), FakeTickets(), "ana@nubbix.com", "text-embedding-3-small")
    kwargs = {"clock": clock} if clock else {}
    return HandwrittenAgent(model, tools, _prompt(), budget or Budget(), **kwargs)


def _prompt():
    from src.domain.models import Prompt
    return Prompt(version="t", description="t", max_tokens=100, system="{employee_email}", user="{query}")


async def test_answers_after_search_and_tracks_route():
    response = await agent(ScriptedModel(turn("", ("search_docs", {"domain": "HR", "query": "vacaciones"})), turn("14 días [hr.md_0]"))).run("q")
    assert response.stop_reason == "respuesta" and response.route == ["HR"] and response.steps == 2
    assert response.tools_used == ["search_docs"] and response.cost_usd > 0


async def test_out_of_scope_answer():
    response = await agent(ScriptedModel(turn(OUT_OF_SCOPE_ANSWER))).run("restaurante")
    assert response.stop_reason == "fuera_de_alcance" and response.route == []


async def test_repeated_call_stops_loop():
    call = ("search_docs", {"domain": "IT", "query": "vpn"})
    response = await agent(ScriptedModel(turn("", call), turn("", call))).run("q")
    assert response.stop_reason == "llamada_repetida" and "persona" in response.answer


async def test_max_steps_stops_loop():
    model = ScriptedModel(*[turn("", ("search_docs", {"domain": "IT", "query": f"q{n}"})) for n in range(5)])
    response = await agent(model, Budget(max_steps=3)).run("q")
    assert response.stop_reason == "max_pasos" and model.calls == 3


async def test_budget_stops_loop():
    model = ScriptedModel(*[turn("", ("search_docs", {"domain": "IT", "query": f"q{n}"})) for n in range(5)])
    response = await agent(model, Budget(max_cost_usd=0.0002)).run("q")
    assert response.stop_reason == "presupuesto"


async def test_timeout_stops_loop():
    ticks = iter([0, 100, 100, 100])
    response = await agent(ScriptedModel(), Budget(max_seconds=5), clock=lambda: next(ticks)).run("q")
    assert response.stop_reason == "tiempo" and response.steps == 0


async def test_transient_llm_error_is_retried_once():
    model = ScriptedModel(LLMError("429", transient=True), turn("ok"))
    response = await agent(model).run("q")
    assert response.stop_reason == "respuesta" and model.calls == 2


async def test_permanent_llm_error_aborts():
    response = await agent(ScriptedModel(LLMError("401"))).run("q")
    assert response.stop_reason == "error" and "error técnico" in response.answer


async def test_tool_input_error_is_fed_back_to_model():
    model = ScriptedModel(turn("", ("search_docs", {"domain": "Legal", "query": "x"})), turn("corregido"))
    response = await agent(model).run("q")
    assert response.stop_reason == "respuesta" and response.answer == "corregido"


async def test_not_found_ticket_is_fed_back():
    model = ScriptedModel(turn("", ("get_ticket_status", {"ticket_id": "TICK-D0E1F2"})), turn("No existe"))
    response = await agent(model).run("q")
    assert response.stop_reason == "respuesta" and response.route == ["IT"]


async def test_create_ticket_uses_authenticated_email():
    a = agent(ScriptedModel(turn("", ("create_ticket", {"category": "IT", "description": "VPN caída", "employee_email": "x@nubbix.com"})), turn("Listo")))
    response = await a.run("q")
    assert response.ticket_id == "TICK-00000F"
    assert a.tools.tickets.created == [("ana@nubbix.com", "IT", "VPN caída")]


async def test_unknown_tool_and_bad_json_are_fed_back():
    bad = ModelTurn("", [ToolCall("c", "drop_db", "{not json")], Usage("gpt-6-luna"), [])
    response = await agent(ScriptedModel(bad, turn("ok"))).run("q")
    assert response.stop_reason == "respuesta"


@pytest.mark.parametrize("code", ["INTERNAL"])
async def test_internal_ticket_error_aborts(code):
    from src.domain.errors import TicketServiceError

    class Broken(FakeTickets):
        async def get_ticket_status(self, ticket_id, employee_email):
            raise TicketServiceError(code, "x")

    tools = DeskTools(FakeKnowledge(), Broken(), "ana@nubbix.com", "m")
    model = ScriptedModel(turn("", ("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})))
    response = await HandwrittenAgent(model, tools, _prompt(), Budget()).run("q")
    assert response.stop_reason == "error"


async def test_empty_final_answer_is_an_error():
    response = await agent(ScriptedModel(turn(""))).run("q")
    assert response.stop_reason == "error" and response.answer


async def test_create_ticket_retry_reuses_request_id():
    from src.domain.errors import TicketServiceError

    keys = []

    class Flaky(FakeTickets):
        async def create_ticket(self, employee_email, category, description, request_id=""):
            keys.append(request_id)
            if len(keys) == 1:
                raise TicketServiceError("UNAVAILABLE", "x")
            return await super().create_ticket(employee_email, category, description, request_id)

    tools = DeskTools(FakeKnowledge(), Flaky(), "ana@nubbix.com", "m")
    model = ScriptedModel(turn("", ("create_ticket", {"category": "IT", "description": "VPN caída en el hotel"})), turn("Listo"))
    response = await HandwrittenAgent(model, tools, _prompt(), Budget()).run("q")
    assert response.ticket_id and len(keys) == 2 and keys[0] and keys[0] == keys[1]
