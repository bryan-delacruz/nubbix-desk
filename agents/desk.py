"""Fachada de Nubbix Desk: corre el grafo para una consulta y arma la respuesta con su trayectoria.

Si el grafo se pausa para confirmar un ticket (human-in-the-loop), pregunta al `approver`
(la terminal en el CLI, una política fija en los evals) y retoma con Command(resume=...).
"""

import asyncio
import hashlib
import hmac
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from langgraph.types import Command

from agents.graph import initial_state
from mcp_server.validation import clean_email
from src.domain.models import DeskResponse
from src.domain.ports import Tracer

Approver = Callable[[dict], Awaitable[str]]
MAX_QUERY_CHARS = 2000
# Los prompts encierran la consulta en <consulta>...</consulta>: el empleado no puede cerrar la etiqueta.
CITATION = re.compile(r"\[([\w.\-]+\.md_\d+)\]")
DELIMITER = re.compile(r"</?\s*consulta\s*>", re.IGNORECASE)
MAX_RESUMES = 3  # una consulta propone a lo sumo un ticket; el margen evita un loop de reanudaciones


async def always_approve(_payload: dict) -> str:
    return "si"


async def deny_by_default(_payload: dict) -> str:
    return "no"


def pseudonym(email: str) -> str:
    """ID estable del empleado para Langfuse, sin exponer su email."""
    salt = os.getenv("LANGFUSE_PSEUDONYM_SALT", "")
    if salt:
        digest = hmac.new(salt.encode(), email.encode(), hashlib.sha256).hexdigest()[:12]
    else:
        digest = hashlib.sha256(email.encode()).hexdigest()[:12]
    return "emp-" + digest


def cited_sources(answer: str, retrieved: list[str]) -> list[str]:
    """Chunks citados en la respuesta que de verdad se recuperaron (una cita inventada no cuenta)."""
    return [chunk_id for chunk_id in dict.fromkeys(CITATION.findall(answer)) if chunk_id in retrieved]


class NubbixDesk:
    def __init__(self, graph, tracer: Tracer, tags: list[str] | None = None):
        self.graph = graph
        self.tracer = tracer
        self.tags = tags or []

    async def ask(self, query: str, employee_email: str, approver: Approver = deny_by_default,
                  thread_id: str | None = None) -> DeskResponse:
        employee_email = clean_email(employee_email)
        query = DELIMITER.sub("", query).strip()[:MAX_QUERY_CHARS]
        if not query:
            raise ValueError("La consulta está vacía")
        started = time.perf_counter()
        trace_id = self.tracer.new_trace_id()
        user_id = pseudonym(employee_email)
        scoped_thread_id = f"{user_id}:{thread_id}" if thread_id else str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": scoped_thread_id},
            "callbacks": self.tracer.callbacks(trace_id),
            "run_name": "nubbix_desk",
            "metadata": {"langfuse_user_id": user_id, "langfuse_tags": ["nubbix-desk", *self.tags]},
        }
        state = await self.graph.ainvoke(initial_state(query, employee_email), config)
        for _ in range(MAX_RESUMES):
            interrupts = state.get("__interrupt__")
            if not interrupts:
                break
            answer = await approver(interrupts[0].value)
            state = await self.graph.ainvoke(Command(resume=answer), config)
        if state.get("__interrupt__"):
            state = {**state, "stop_reason": "cancelado_por_usuario"}
        await asyncio.to_thread(self.tracer.flush)  # hace red: no bloquea otras consultas
        decision = state.get("route")
        return DeskResponse(
            query=query,
            route=[domain.value for domain in decision.domains] if decision else [],
            intent=decision.intent if decision else "unknown",
            answer=state.get("answer", ""),
            tools_used=state.get("tools_used", []),
            steps=state.get("steps", 0),
            stop_reason=state.get("stop_reason", "error"),
            cost_usd=round(state.get("cost_usd", 0.0), 6),
            latency_s=round(time.perf_counter() - started, 2),
            sources=cited_sources(state.get("answer", ""), [s for r in state.get("results", []) for s in r.sources]),
            ticket_id=", ".join(state.get("ticket_ids", [])) or None,
            escalation=state.get("escalation"),
            trace_id=trace_id,
        )
