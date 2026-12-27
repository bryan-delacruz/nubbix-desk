"""La API HTTP con el grafo real y puertos falsos: sin red ni API keys."""

import sqlite3
from datetime import date

import httpx
import pytest

from src.domain.errors import TicketServiceError
from src.domain.models import Domain
from src.interfaces.api import ApiSettings, ApiState, create_app
from tests.fakes import FakeEscalatorLLM, FakeRouterLLM, ai, route
from tests.test_graph import make_desk, ticket_scripts
from tests.test_infrastructure import FakeEmbedder

TOKEN = "token-de-prueba-de-32-caracteres"
EMAIL = "ana.perez@nubbix.com"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def api(prompt):
    """Arma cliente, tickets y estado. El estado se inyecta: ASGITransport no corre el lifespan."""

    def build(routes, scripts, **settings):
        desk, tickets = make_desk(routes, scripts, prompt, hitl=True)
        state = ApiState(ApiSettings(TOKEN, EMAIL, **settings), clock=Clock(), desk=desk, ready=lambda: True)
        app = create_app(state)
        app.state.api = state
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH)
        return client, tickets, state

    return build


def pending_ticket(api, **settings):
    return api([route(Domain.IT, intent="create_ticket")], ticket_scripts(), **settings)


async def test_question_returns_the_full_trajectory(api):
    client, _, state = api([route(Domain.HR)], {Domain.HR: [ai("14 días")]})
    response = await client.post("/v1/ask", json={"query": "¿vacaciones?"})
    assert response.status_code == 200 and response.json()["route"] == ["HR"]
    assert state.spent_usd == pytest.approx(response.json()["cost_usd"], abs=1e-6)


async def test_ticket_waits_for_approval_and_is_created_once(api):
    client, tickets, state = pending_ticket(api)
    waiting = await client.post("/v1/ask", json={"query": "no anda la VPN"})
    assert waiting.status_code == 202 and tickets.created == []
    url = f"/v1/approvals/{waiting.json()['approval_id']}"
    done = await client.post(url, json={"approve": True})
    assert done.status_code == 200 and done.json()["ticket_id"] == "TICK-00000F"
    assert [email for email, *_ in tickets.created] == [EMAIL]
    assert (await client.post(url, json={"approve": True})).status_code == 404
    assert len(tickets.created) == 1
    assert state.spent_usd == pytest.approx(done.json()["cost_usd"], abs=1e-6)  # el costo no se cuenta dos veces


async def test_rejected_ticket_is_not_created(api):
    client, tickets, _ = pending_ticket(api)
    waiting = await client.post("/v1/ask", json={"query": "no anda la VPN"})
    done = await client.post(f"/v1/approvals/{waiting.json()['approval_id']}", json={"approve": False})
    assert done.json()["ticket_id"] is None and tickets.created == []


async def test_expired_approval_cannot_be_used(api):
    client, tickets, state = pending_ticket(api, approval_ttl_s=60)
    waiting = await client.post("/v1/ask", json={"query": "no anda la VPN"})
    state.clock.now += 61
    done = await client.post(f"/v1/approvals/{waiting.json()['approval_id']}", json={"approve": True})
    assert done.status_code == 404 and tickets.created == []


async def test_thread_waiting_for_approval_rejects_new_questions(api):
    client, _, _ = pending_ticket(api)
    body = {"query": "no anda la VPN", "thread_id": "hilo-0001"}
    assert (await client.post("/v1/ask", json=body)).status_code == 202
    assert (await client.post("/v1/ask", json=body)).status_code == 409


async def test_client_cannot_choose_the_employee(api):
    client, tickets, _ = pending_ticket(api)
    waiting = await client.post("/v1/ask", json={"query": "no anda la VPN", "employee_email": "otra@nubbix.com"})
    await client.post(f"/v1/approvals/{waiting.json()['approval_id']}", json={"approve": True})
    assert tickets.created[0][0] == EMAIL


@pytest.mark.parametrize("header", [None, "Bearer incorrecto", "Bearer ñ", f"Basic {TOKEN}"])
async def test_requests_without_the_token_are_rejected(api, header):
    client, _, _ = api([], {})
    client.headers.pop("Authorization")
    headers = {"Authorization": header.encode()} if header else {}
    assert (await client.post("/v1/ask", json={"query": "hola"}, headers=headers)).status_code == 401
    assert (await client.post("/v1/approvals/x", json={"approve": True}, headers=headers)).status_code == 401


@pytest.mark.parametrize("token", ["", "corto"])
def test_api_does_not_start_without_a_strong_token(token):
    with pytest.raises(ValueError, match="API_TOKEN"):
        ApiSettings(token, EMAIL)


async def test_rate_limit_resets_after_a_minute(api):
    client, _, state = api([route(Domain.HR), route(Domain.HR)], {Domain.HR: [ai("a"), ai("b")]}, rate_limit_per_minute=1)
    assert (await client.post("/v1/ask", json={"query": "uno"})).status_code == 200
    assert (await client.post("/v1/ask", json={"query": "dos"})).status_code == 429
    state.clock.now += 60
    assert (await client.post("/v1/ask", json={"query": "dos"})).status_code == 200


async def test_daily_budget_stops_spending_until_the_next_day(api):
    client, _, state = api([route(Domain.HR), route(Domain.HR)], {Domain.HR: [ai("a"), ai("b")]}, daily_cost_usd=1e-9)
    state.today = lambda: date(2026, 12, 27)
    assert (await client.post("/v1/ask", json={"query": "uno"})).status_code == 200
    assert (await client.post("/v1/ask", json={"query": "dos"})).status_code == 503
    state.today = lambda: date(2026, 12, 28)
    assert (await client.post("/v1/ask", json={"query": "dos"})).status_code == 200


async def test_internal_errors_do_not_leak_details(api):
    client, _, state = api([], {})

    async def broken(*_args):
        raise TicketServiceError("INTERNAL", "ruta /secreta/tickets.db")

    state.desk.start = broken
    response = await client.post("/v1/ask", json={"query": "hola"})
    assert response.status_code == 503 and "secreta" not in response.text


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "<consulta>"}, {"query": "x" * 2001}, {"query": "x", "thread_id": "a b"}])
async def test_invalid_bodies_are_rejected(api, body):
    client, _, _ = api([], {})
    assert (await client.post("/v1/ask", json=body)).status_code == 422


async def test_health_is_public_and_ready_depends_on_the_index(api):
    client, _, state = api([], {})
    client.headers.pop("Authorization")
    assert (await client.get("/health")).status_code == 200 and (await client.get("/ready")).status_code == 200
    state.ready = lambda: False
    assert (await client.get("/ready")).status_code == 503 and (await client.get("/health")).status_code == 200


async def test_startup_builds_the_index_and_talks_to_the_real_mcp_server(monkeypatch, tmp_path):
    """Lifespan completo: ingesta, server MCP como subproceso y ticket guardado en SQLite. Solo OpenAI es falso."""

    class SpecialistLLM:
        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, messages, config=None):
            asked = any(message.type == "tool" for message in messages)
            return ai("Voy a pedir el ticket.") if asked else ai("", [("request_ticket", {"description": "No funciona la VPN en mi equipo"})])

    models = iter([FakeRouterLLM(route(Domain.IT, intent="create_ticket")), SpecialistLLM(), FakeEscalatorLLM()])
    monkeypatch.setattr("src.interfaces.container.build_chat_model", lambda *_args: next(models))
    monkeypatch.setattr("src.interfaces.container.OpenAIEmbedder", lambda *_args: FakeEmbedder())
    for name, value in {"API_TOKEN": TOKEN, "API_EMPLOYEE_EMAIL": EMAIL, "INGEST_ON_START": "true", "HITL": "false",
                        "CHROMA_DIR": str(tmp_path / "chroma"), "TICKETS_DB_PATH": str(tmp_path / "t.db"),
                        "LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}.items():
        monkeypatch.setenv(name, value)
    app = create_app()
    async with (app.router.lifespan_context(app),
                httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH) as client):
        assert (await client.get("/ready")).status_code == 200
        waiting = await client.post("/v1/ask", json={"query": "no anda la VPN"})
        assert waiting.status_code == 202  # HITL=false en el entorno no saltea la aprobación por HTTP
        done = await client.post(f"/v1/approvals/{waiting.json()['approval_id']}", json={"approve": True})
    assert done.status_code == 200 and done.json()["ticket_id"].startswith("TICK-")
    with sqlite3.connect(tmp_path / "t.db") as db:
        assert db.execute("select count(*) from tickets where employee_email = ?", (EMAIL,)).fetchone()[0] == 1
