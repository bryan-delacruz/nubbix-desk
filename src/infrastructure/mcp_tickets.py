"""Cliente MCP de tickets: implementa el puerto TicketGateway hablando con mcp_server por stdio.

Lanza el server como proceso separado y mantiene una sesión abierta mientras dura el contexto.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Self

from mcp import Client, MCPError, StdioServerParameters

from src.domain.errors import TicketServiceError

ROOT = Path(__file__).resolve().parents[2]
CALL_TIMEOUT_S = 10.0


class McpTicketGateway:
    def __init__(self, db_path: Path, client: Client | None = None):
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            # Solo lo necesario: el server no recibe las API keys del agente.
            env={"TICKETS_DB_PATH": str(db_path), "PATH": os.environ.get("PATH", "")},
            cwd=ROOT,
        )
        self._client = client or Client(params, read_timeout_seconds=CALL_TIMEOUT_S)

    async def __aenter__(self) -> Self:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._client.__aexit__(*exc)

    async def create_ticket(self, employee_email: str, category: str, description: str, request_id: str = "") -> dict[str, Any]:
        return await self._call("create_ticket", {"employee_email": employee_email, "category": category,
                                                  "description": description, "request_id": request_id})

    async def get_ticket_status(self, ticket_id: str, employee_email: str) -> dict[str, Any]:
        return await self._call("get_ticket_status", {"ticket_id": ticket_id, "employee_email": employee_email})

    async def _call(self, tool: str, arguments: dict) -> dict[str, Any]:
        try:
            result = await self._client.call_tool(tool, arguments)
        except (TimeoutError, ConnectionError, OSError, MCPError, RuntimeError) as error:
            raise TicketServiceError("UNAVAILABLE", f"El server de tickets no respondió ({type(error).__name__})") from error
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            is_validation = "validation error" in text.lower() or "validationerror" in text.lower()
            raise TicketServiceError("INVALID_ARGUMENT" if is_validation else "INTERNAL", "La herramienta rechazó la llamada")
        try:
            payload = result.structured_content or json.loads(text)
        except json.JSONDecodeError as error:
            raise TicketServiceError("INTERNAL", "Respuesta del server con formato inválido") from error
        if isinstance(payload, dict) and "result" in payload and "ok" not in payload:
            payload = payload["result"]
        if not isinstance(payload, dict):
            raise TicketServiceError("INTERNAL", "Respuesta del server con formato inválido")
        if not payload.get("ok"):
            problem = payload.get("error", {})
            raise TicketServiceError(problem.get("code", "INTERNAL"), problem.get("message", "Error desconocido"))
        ticket = payload.get("ticket")
        if not isinstance(ticket, dict):
            raise TicketServiceError("INTERNAL", "Respuesta del server sin datos de ticket")
        return ticket
