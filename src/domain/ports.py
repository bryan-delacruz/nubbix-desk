"""Puertos: lo que agentes y grafo necesitan del mundo exterior (inversión de dependencias).

Los adaptadores de src/infrastructure/ los implementan con OpenAI, Chroma, BM25, MCP y Langfuse.
Los tests los reemplazan por fakes, sin red.
"""

from typing import Any, Protocol

from src.domain.models import Domain, SearchResult


class KnowledgeBase(Protocol):
    """Búsqueda en la documentación de un dominio (el índice RAG de M2)."""

    def search(self, domain: Domain, query: str, top_k: int = 4) -> SearchResult: ...


class TicketGateway(Protocol):
    """Acceso a la base de tickets. La implementación real habla con el server MCP."""

    async def create_ticket(self, employee_email: str, category: str, description: str, request_id: str = "") -> dict[str, Any]:
        """request_id: clave de idempotencia; un reintento con la misma clave no crea otro ticket."""
        ...

    async def get_ticket_status(self, ticket_id: str, employee_email: str) -> dict[str, Any]: ...


class Tracer(Protocol):
    """Trazabilidad de una consulta (Langfuse o nada)."""

    def new_trace_id(self) -> str | None: ...

    def callbacks(self, trace_id: str | None) -> list: ...

    def observation(self, trace_id: str | None, name: str, kind: str = "span", **fields: Any) -> Any:
        """Context manager de un span (con .update(output=...)) para código sin callbacks de LangChain."""
        ...

    def score(self, trace_id: str | None, name: str, value: float, comment: str | None = None) -> None: ...

    def flush(self) -> None: ...
