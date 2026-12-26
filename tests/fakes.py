"""Fakes de los puertos: los tests corren sin red ni API keys."""

from langchain_core.messages import AIMessage

from src.domain.errors import TicketServiceError
from src.domain.models import Chunk, Domain, RouteDecision, ScoredChunk, SearchResult


def ai(content: str = "", tool_calls: list | None = None) -> AIMessage:
    calls = [{"name": name, "args": args, "id": f"call_{n}"} for n, (name, args) in enumerate(tool_calls or [])]
    return AIMessage(content=content, tool_calls=calls, usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100})


class FakeKnowledge:
    def __init__(self):
        self.calls = []

    def search(self, domain: Domain, query: str, top_k: int = 4) -> SearchResult:
        self.calls.append((domain, query))
        chunk = Chunk(f"{domain.value.lower()}.md_0", f"{domain.value.lower()}.md", "Sección", f"Regla de {domain.value}")
        return SearchResult([ScoredChunk(chunk, 0.5)], embedding_tokens=10)


class FakeTickets:
    def __init__(self):
        self.tickets = {"TICK-A1B2C3": {"ticket_id": "TICK-A1B2C3", "employee_email": "ana@nubbix.com", "category": "IT", "status": "OPEN"}}
        self.created = []

    async def create_ticket(self, employee_email, category, description, request_id=""):
        ticket = {"ticket_id": "TICK-00000F", "category": category, "status": "OPEN", "description": description}
        self.created.append((employee_email, category, description))
        return ticket

    async def get_ticket_status(self, ticket_id, employee_email):
        ticket = self.tickets.get(ticket_id)
        if not ticket or ticket["employee_email"] != employee_email:
            raise TicketServiceError("NOT_FOUND", "No existe")
        return ticket


class _Structured:
    def __init__(self, outputs):
        self.outputs = outputs

    async def ainvoke(self, messages, config=None):
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        return {"raw": ai(), "parsed": item}


class FakeRouterLLM:
    def __init__(self, *decisions):
        self.decisions = list(decisions)

    def with_structured_output(self, *args, **kwargs):
        return _Structured(self.decisions)


class FakeToolLLM:
    """Devuelve mensajes guionados por dominio (lo detecta en el system prompt)."""

    def __init__(self, scripts: dict[Domain, list[AIMessage]]):
        self.scripts = {domain: list(messages) for domain, messages in scripts.items()}

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, config=None):
        system = messages[0].content
        for domain, script in self.scripts.items():
            if f"especialista de {domain.value}" in system:
                return script.pop(0)
        raise AssertionError("dominio sin guion")


def route(*domains: Domain, intent: str = "question") -> RouteDecision:
    return RouteDecision(domains=list(domains), intent=intent)


class FakeEscalatorLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def with_structured_output(self, *args, **kwargs):
        fake = self

        class _Run:
            async def ainvoke(self, messages, config=None):
                fake.calls += 1
                item = fake.outputs.pop(0) if fake.outputs else None
                if isinstance(item, Exception):
                    raise item
                return {"raw": ai(), "parsed": item}

        return _Run()
