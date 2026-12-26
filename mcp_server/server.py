"""Server MCP de tickets de Nubbix: corre como proceso separado (stdio por defecto).

Uso:
    python -m mcp_server.server                       # stdio (lo lanza el agente)
    python -m mcp_server.server --transport streamable-http   # para probar con MCP Inspector

Tools:
- create_ticket(employee_email, category, description, request_id opcional)
- get_ticket_status(ticket_id, employee_email)

Cada respuesta es un objeto con "ok". Los errores son tipados:
- INVALID_ARGUMENT: el cliente mandó algo inválido (corregible).
- NOT_FOUND: el ticket no existe o no es de ese empleado (no se revela cuál de los dos).
- INTERNAL: falló el server; el detalle queda en el log, no se devuelve.
"""

import argparse
import logging
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from mcp_server.repository import TicketRepository
from mcp_server.validation import (
    InvalidArgument,
    clean_category,
    clean_description,
    clean_email,
    clean_request_id,
    clean_ticket_id,
)

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "tickets.db"
log = logging.getLogger("nubbix.tickets")


def error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def build_server(repository: TicketRepository) -> MCPServer:
    server = MCPServer("nubbix-tickets", instructions="Base de tickets internos de Nubbix (IT, HR, Finance).")

    @server.tool()
    def create_ticket(employee_email: str, category: str, description: str, request_id: str = "") -> dict:
        """Crea un ticket en estado OPEN y devuelve su ID. category: IT, HR o Finance.

        request_id (opcional): clave de idempotencia. Repetir la llamada con la misma clave devuelve el mismo ticket.
        """
        try:
            ticket = repository.create(clean_email(employee_email), clean_category(category), clean_description(description),
                                       request_id=clean_request_id(request_id))
        except InvalidArgument as invalid:
            return error("INVALID_ARGUMENT", str(invalid))
        except Exception:
            log.exception("create_ticket falló")
            return error("INTERNAL", "No se pudo crear el ticket")
        return {"ok": True, "ticket": public(ticket)}

    @server.tool()
    def get_ticket_status(ticket_id: str, employee_email: str) -> dict:
        """Devuelve el estado de un ticket del empleado. Otro empleado recibe NOT_FOUND."""
        try:
            ticket_id, email = clean_ticket_id(ticket_id), clean_email(employee_email)
            ticket = repository.get(ticket_id)
        except InvalidArgument as invalid:
            return error("INVALID_ARGUMENT", str(invalid))
        except Exception:
            log.exception("get_ticket_status falló")
            return error("INTERNAL", "No se pudo consultar el ticket")
        if ticket is None or ticket["employee_email"] != email:
            return error("NOT_FOUND", f"No existe el ticket {ticket_id} para este empleado")
        return {"ok": True, "ticket": public(ticket)}

    return server


def public(ticket: dict) -> dict:
    """Campos que se devuelven al cliente (sin el email del dueño)."""
    return {key: ticket[key] for key in ("ticket_id", "category", "description", "status", "created_at", "updated_at")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Server MCP de tickets de Nubbix")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)  # en stdio, stdout es el canal MCP: el log va a stderr
    repository = TicketRepository(Path(os.getenv("TICKETS_DB_PATH") or DEFAULT_DB))
    build_server(repository).run(args.transport)


if __name__ == "__main__":
    main()
