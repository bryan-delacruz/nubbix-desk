"""Entidades del dominio de Nubbix Desk. Sin I/O: solo datos y validación."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Domain(StrEnum):
    HR = "HR"
    IT = "IT"
    FINANCE = "Finance"


@dataclass(frozen=True)
class DomainSpec:
    source: str  # documento del corpus que forma la base de conocimiento del especialista
    scope: str  # de qué se ocupa el especialista (va en su prompt)


# Registro de dominios: sumar un especialista es agregar un Domain, su DomainSpec y su
# descripción en prompts/router.yaml. El grafo, las herramientas y los evals no cambian.
DOMAINS: dict[Domain, DomainSpec] = {
    Domain.HR: DomainSpec("hr_policies.md", "políticas de personas, licencias, beneficios y ausencias."),
    Domain.IT: DomainSpec("it_manual.md", "equipos, accesos, seguridad y soporte técnico."),
    Domain.FINANCE: DomainSpec("finance_processes.md", "gastos, reintegros, compras, sueldos y comprobantes."),
}

Intent = Literal["question", "create_ticket", "ticket_status", "out_of_scope"]


class RouteDecision(BaseModel):
    """Salida validada del orquestador. Un dominio inexistente no pasa la validación."""

    model_config = ConfigDict(extra="forbid")

    domains: list[Domain] = Field(default_factory=list, max_length=3)
    intent: Intent
    reason: str = Field(default="", max_length=300)

    @field_validator("domains")
    @classmethod
    def unique(cls, value: list[Domain]) -> list[Domain]:
        return list(dict.fromkeys(value))  # sin repetidos, en el orden del modelo

    @model_validator(mode="after")
    def coherent(self) -> "RouteDecision":
        # Fuera de alcance no tiene dominios; cualquier otra intención necesita al menos uno.
        if self.intent == "out_of_scope":
            self.domains = []
        elif not self.domains:
            raise ValueError("Una consulta dentro del alcance necesita al menos un dominio")
        return self


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    section: str
    content: str


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    chunks: list[ScoredChunk]
    embedding_tokens: int = 0


@dataclass(frozen=True)
class Usage:
    """Tokens de una llamada a un modelo. El costo se calcula con la tabla de precios."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class TicketRequest:
    """Ticket que un especialista propone. Se crea solo después de la confirmación (HITL)."""

    domain: Domain
    description: str


@dataclass
class SpecialistResult:
    domain: Domain
    answer: str
    stop_reason: str
    steps: int = 0
    cost_usd: float = 0.0
    tools_used: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    ticket_request: TicketRequest | None = None


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    description: str
    max_tokens: int = Field(gt=0, le=4000)
    system: str
    user: str = "{query}"


class DeskResponse(BaseModel):
    """Contrato de salida: la respuesta y la trayectoria (ruta, herramientas, pasos, costo)."""

    query: str
    route: list[str]
    intent: str
    answer: str
    tools_used: list[str]
    steps: int
    stop_reason: str
    cost_usd: float
    latency_s: float
    sources: list[str] = Field(default_factory=list)
    ticket_id: str | None = None
    escalation: dict | None = None
    trace_id: str | None = None
