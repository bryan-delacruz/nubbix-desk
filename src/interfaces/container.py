"""Composition root: el único lugar que conoce las clases concretas y arma las piezas."""

from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agents.desk import NubbixDesk
from agents.escalator import Escalator
from agents.graph import GraphDeps, build_graph
from agents.handwritten_agent import HandwrittenAgent, OpenAIResponsesModel
from agents.router import Router
from agents.specialist import Specialist
from agents.tools import DeskTools
from src.domain.models import Domain
from src.domain.ports import TicketGateway, Tracer
from src.infrastructure.chat_model import build_chat_model
from src.infrastructure.config import Settings, load_settings
from src.infrastructure.knowledge_base import HybridKnowledgeBase, OpenAIEmbedder
from src.infrastructure.mcp_tickets import McpTicketGateway
from src.infrastructure.prompts import load_prompt
from src.infrastructure.tracing import LangfuseTracer, NoopTracer

# El checkpoint guarda tipos propios del estado: se permiten solo esos al deserializar.
CHECKPOINT_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[
    ("src.domain.models", name)
    for name in ("RouteDecision", "Domain", "SpecialistResult", "TicketRequest", "Usage", "ScoredChunk", "Chunk")
])


class Container:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self._knowledge = None
        self._tracer = None

    def knowledge(self) -> HybridKnowledgeBase:
        if self._knowledge is None:
            embedder = OpenAIEmbedder(self.settings.openai_api_key, self.settings.embedding_model)
            self._knowledge = HybridKnowledgeBase(embedder, self.settings.chroma_dir)
        return self._knowledge

    def tickets(self, db_path: Path | None = None) -> McpTicketGateway:
        """Gateway MCP (async context manager): lanza el server de tickets como proceso aparte."""
        return McpTicketGateway(db_path or self.settings.tickets_db_path)

    def tracer(self) -> Tracer:
        if self._tracer is None:
            s = self.settings
            self._tracer = LangfuseTracer(s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_host) if s.tracing_enabled else NoopTracer()
        return self._tracer

    def desk(self, tickets: TicketGateway, hitl: bool | None = None, tags: list[str] | None = None) -> NubbixDesk:
        s = self.settings
        router_prompt, specialist_prompt = load_prompt("router"), load_prompt("specialist")
        router = Router(build_chat_model(s.openai_api_key, s.chat_model, s.reasoning_effort, router_prompt.max_tokens), s.chat_model, router_prompt)
        specialist_llm = build_chat_model(s.openai_api_key, s.chat_model, s.reasoning_effort, specialist_prompt.max_tokens)
        specialists = {domain: Specialist(domain, specialist_llm, s.chat_model, specialist_prompt) for domain in Domain}
        escalator_prompt = load_prompt("escalator")
        escalator = Escalator(build_chat_model(s.openai_api_key, s.chat_model, s.reasoning_effort, escalator_prompt.max_tokens),
                              s.chat_model, escalator_prompt)
        deps = GraphDeps(router, specialists, escalator, self.knowledge(), tickets, s.embedding_model, s.budget,
                         s.hitl if hitl is None else hitl)
        graph = build_graph(deps, InMemorySaver(serde=CHECKPOINT_SERDE))
        return NubbixDesk(graph, self.tracer(), tags)

    def handwritten_agent(self, tickets: TicketGateway, employee_email: str) -> HandwrittenAgent:
        s = self.settings
        tools = DeskTools(self.knowledge(), tickets, employee_email, s.embedding_model)
        model = OpenAIResponsesModel(s.openai_api_key, s.chat_model, s.reasoning_effort)
        return HandwrittenAgent(model, tools, load_prompt("handwritten_agent"), s.budget, tracer=self.tracer())
