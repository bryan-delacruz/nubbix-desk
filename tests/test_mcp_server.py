import sqlite3

import pytest
from mcp import Client

from mcp_server.repository import TicketRepository
from mcp_server.seed import seed
from mcp_server.server import build_server
from mcp_server.validation import (
    InvalidArgument,
    clean_category,
    clean_description,
    clean_email,
    clean_ticket_id,
)
from src.domain.errors import TicketServiceError
from src.infrastructure.mcp_tickets import McpTicketGateway

ANA = "ana.perez@nubbix.com"


@pytest.mark.parametrize("bad", ["", "ana@gmail.com", "a b@nubbix.com", "x@nubbix.com.ar", 42, None])
def test_email_validation(bad):
    with pytest.raises(InvalidArgument):
        clean_email(bad)


def test_cleaners_normalize():
    assert clean_email(" Ana.Perez@NUBBIX.com ") == ANA
    assert clean_ticket_id(" tick-a1b2c3 ") == "TICK-A1B2C3"
    assert clean_category("finance") == "Finance"
    assert clean_description("hola\x00   mundo  largo") == "hola mundo largo"


@pytest.mark.parametrize("bad", ["TICK-1", "TICK-A1B2C3'; DROP TABLE tickets;--", "../etc", 1])
def test_ticket_id_validation(bad):
    with pytest.raises(InvalidArgument):
        clean_ticket_id(bad)


def test_description_and_category_limits():
    with pytest.raises(InvalidArgument):
        clean_description("corto")
    with pytest.raises(InvalidArgument):
        clean_description("x" * 1001)
    with pytest.raises(InvalidArgument):
        clean_category("Legal")


@pytest.fixture
def repository(tmp_path):
    repository = TicketRepository(tmp_path / "t.db")
    seed(repository.path)
    return repository


def connect(repository):
    # Server en memoria (mismo código que el proceso stdio), sin lanzar un subproceso.
    return McpTicketGateway(repository.path, client=Client(build_server(repository)))


async def test_create_and_get_own_ticket(repository):
    async with connect(repository) as gateway:
        created = await gateway.create_ticket(ANA, "it", "No me funciona la VPN del hotel")
        assert created["ticket_id"].startswith("TICK-") and created["category"] == "IT" and created["status"] == "OPEN"
        assert "employee_email" not in created
        assert (await gateway.get_ticket_status(created["ticket_id"], ANA))["status"] == "OPEN"


async def test_other_employee_ticket_is_not_found(repository):
    async with connect(repository) as gateway:
        with pytest.raises(TicketServiceError) as error:
            await gateway.get_ticket_status("TICK-D0E1F2", ANA)
        assert error.value.code == "NOT_FOUND"


@pytest.mark.parametrize("args,code", [
    (("TICK-ZZ", ANA), "INVALID_ARGUMENT"),
    (("TICK-A1B2C3", "evil@gmail.com"), "INVALID_ARGUMENT"),
    (("TICK-ABCDEF", ANA), "NOT_FOUND"),
])
async def test_status_errors_are_typed(repository, args, code):
    async with connect(repository) as gateway:
        with pytest.raises(TicketServiceError) as error:
            await gateway.get_ticket_status(*args)
        assert error.value.code == code


async def test_create_rejects_invalid_input(repository):
    async with connect(repository) as gateway:
        with pytest.raises(TicketServiceError) as error:
            await gateway.create_ticket(ANA, "Legal", "Descripción suficientemente larga")
        assert error.value.code == "INVALID_ARGUMENT"


async def test_wrong_argument_types_rejected_by_schema(repository):
    async with Client(build_server(repository)) as client:
        result = await client.call_tool("get_ticket_status", {"ticket_id": 123})
    assert result.is_error


async def test_internal_errors_do_not_leak_details(repository, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error at /secret/path")

    monkeypatch.setattr(repository, "create", broken)
    async with McpTicketGateway(repository.path, client=Client(build_server(repository))) as gateway:
        with pytest.raises(TicketServiceError) as error:
            await gateway.create_ticket(ANA, "IT", "No me funciona la VPN del hotel")
    assert error.value.code == "INTERNAL" and "secret" not in error.value.message


def test_seed_is_idempotent(repository):
    assert seed(repository.path) == 0


def test_explicit_duplicate_id_raises(repository):
    with pytest.raises(sqlite3.IntegrityError):
        repository.create(ANA, "IT", "duplicado", ticket_id="TICK-A1B2C3")


async def test_request_id_makes_creation_idempotent_per_employee(repository):
    key, text = "a1b2c3d4-0000", "No me funciona la VPN del hotel"
    async with connect(repository) as gateway:
        first = await gateway.create_ticket(ANA, "IT", text, key)
        assert await gateway.create_ticket(ANA, "IT", text, key) == first
        other = await gateway.create_ticket("luis.gomez@nubbix.com", "IT", text, key)
        assert other["ticket_id"] != first["ticket_id"]  # la clave de otro empleado no da acceso a su ticket
        assert (await gateway.create_ticket(ANA, "IT", text))["ticket_id"] != first["ticket_id"]
        with pytest.raises(TicketServiceError) as error:
            await gateway.create_ticket(ANA, "IT", text, "'; DROP")
        assert error.value.code == "INVALID_ARGUMENT"
