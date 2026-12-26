"""Herramientas de los agentes, con permisos mínimos en el código.

DeskTools se crea para UN empleado: el email lo pone el código, nunca el modelo, así un agente
no puede consultar ni crear tickets a nombre de otra persona. Cada especialista recibe un
DeskTools limitado a su dominio (allowed_domains).
"""

import json
import uuid
from typing import Any

from src.domain.errors import ToolInputError
from src.domain.models import Domain, SearchResult, Usage
from src.domain.ports import KnowledgeBase, TicketGateway
from src.infrastructure.pricing import cost_of

MAX_QUERY_CHARS = 500


def parse_domain(value: Any, allowed: tuple[Domain, ...]) -> Domain:
    for domain in allowed:
        if isinstance(value, str) and value.strip().lower() == domain.value.lower():
            return domain
    raise ToolInputError(f"domain debe ser uno de: {', '.join(domain.value for domain in allowed)}")


def require_text(arguments: dict, name: str, max_chars: int = MAX_QUERY_CHARS) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolInputError(f"Falta el argumento '{name}' (texto)")
    return value.strip()[:max_chars]


def format_chunks(result: SearchResult) -> str:
    if not result.chunks:
        return "Sin resultados en la documentación."
    return "\n\n".join(f"[{item.chunk.chunk_id}] ({item.chunk.section})\n{item.chunk.content}" for item in result.chunks)


class DeskTools:
    def __init__(self, knowledge: KnowledgeBase, tickets: TicketGateway, employee_email: str,
                 embedding_model: str, allowed_domains: tuple[Domain, ...] = tuple(Domain)):
        self.knowledge = knowledge
        self.tickets = tickets
        self.employee_email = employee_email
        self.embedding_model = embedding_model
        self.allowed_domains = allowed_domains
        self.cost_usd = 0.0  # embeddings de las búsquedas
        self.sources: list[str] = []
        self._request_ids: dict[tuple[str, str], str] = {}  # misma propuesta, misma clave: un reintento no duplica el ticket

    def search_docs(self, arguments: dict) -> str:
        domain = parse_domain(arguments.get("domain", self.allowed_domains[0].value), self.allowed_domains)
        result = self.knowledge.search(domain, require_text(arguments, "query"))
        self.cost_usd += cost_of(Usage(self.embedding_model, result.embedding_tokens))
        self.sources.extend(item.chunk.chunk_id for item in result.chunks if item.chunk.chunk_id not in self.sources)
        return format_chunks(result)

    async def get_ticket_status(self, arguments: dict) -> str:
        ticket = await self.tickets.get_ticket_status(require_text(arguments, "ticket_id", 20), self.employee_email)
        return json.dumps(ticket, ensure_ascii=False)

    async def create_ticket(self, arguments: dict) -> str:
        category = parse_domain(arguments.get("category"), self.allowed_domains)
        description = require_text(arguments, "description", 1000)
        request_id = self._request_ids.setdefault((category.value, description), str(uuid.uuid4()))
        ticket = await self.tickets.create_ticket(self.employee_email, category.value, description, request_id)
        return json.dumps(ticket, ensure_ascii=False)
