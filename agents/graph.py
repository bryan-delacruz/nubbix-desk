"""Grafo multi-agente de Nubbix Desk (LangGraph): orquestador + especialistas + HITL.

    START -> router --(fuera de alcance)--> out_of_scope -> finalize -> END
                    --(error o sin presupuesto)--> router_error -> escalate -> finalize
                    --(Send x dominio)-----> specialist (en paralelo) -> merge
    merge --(ticket propuesto)--> confirm_ticket (interrupt) -> create_ticket -> [escalate] -> finalize
          --(corte o sin respuesta)--> escalate -> finalize
          --(resuelta)--> finalize

- Memoria: `history` vive en el checkpointer por thread_id; el router y los especialistas ven
  las últimas consultas del mismo hilo (extra credit).
- Escalador: deriva a un humano con el resumen del caso cuando no hay respuesta (extra credit).

- Estado tipado (DeskState) con reducers para juntar los resultados de las ramas paralelas.
- Checkpointer: guarda el estado en cada paso; permite pausar en confirm_ticket y retomar.
- Presupuesto por consulta (pasos, costo, tiempo): el router consume primero y el resto se
  reparte entre los especialistas de la consulta.
"""

import operator
import time
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send, interrupt

from agents.escalator import Escalator, escalation_reason
from agents.router import Router
from agents.specialist import Specialist
from agents.tool_runner import run_tool
from agents.tools import DeskTools
from src.domain.models import Domain, RouteDecision, SpecialistResult, TicketRequest
from src.domain.ports import KnowledgeBase, TicketGateway
from src.domain.stopping import Budget, StopReason, limit_reached
from src.infrastructure.pricing import cost_of

OUT_OF_SCOPE_ANSWER = "Solo puedo ayudarte con consultas de HR, IT y Finance de Nubbix. ¿Hay algo de eso en lo que te pueda ayudar?"
ROUTER_ERROR_ANSWER = "No pude clasificar tu consulta. Intenta reformularla o escribe a la mesa de ayuda por Slack (#it-help)."
EXHAUSTED_ANSWER = "Tu consulta llegó al límite de {limit} antes de que un especialista pudiera responderla."
EXHAUSTED_LIMITS = {StopReason.MAX_STEPS: "pasos", StopReason.BUDGET: "costo", StopReason.TIMEOUT: "tiempo"}
APPROVALS = {"si", "sí", "s", "yes", "y", "ok", "confirmo", "dale"}
MAX_HISTORY_TURNS = 3  # memoria: últimas consultas del mismo hilo que ven el router y los especialistas
MAX_HISTORY_ANSWER_CHARS = 400


class DeskState(TypedDict, total=False):
    query: str
    employee_email: str
    started_at: float
    route: RouteDecision | None
    results: Annotated[list[SpecialistResult], operator.add]
    steps: Annotated[int, operator.add]
    cost_usd: Annotated[float, operator.add]
    tools_used: Annotated[list[str], operator.add]
    pending_tickets: list[TicketRequest]
    ticket_approved: bool
    ticket_ids: list[str]
    answer: str
    stop_reason: str
    escalation: dict | None
    history: list[dict]  # memoria del hilo: persiste en el checkpointer entre consultas


class SpecialistTask(TypedDict):
    domain: Domain
    query: str
    history: str
    employee_email: str
    started_at: float
    budget: Budget


def format_history(history: list[dict]) -> str:
    """Las últimas consultas del hilo como texto para los prompts ("" si es la primera)."""
    if not history:
        return ""
    lines = [f"- Empleado: {turn['query']}\n  Nubbix Desk ({', '.join(turn['route']) or 'sin ruta'}): {turn['answer']}"
             for turn in history[-MAX_HISTORY_TURNS:]]
    return "Conversación previa con este empleado (la más reciente al final):\n" + "\n".join(lines) + "\n\n"


def split_budget(budget: Budget, steps_used: int, cost_used: float, branches: int) -> Budget:
    """Lo que queda del presupuesto, repartido entre las ramas. La suma nunca supera el total de la consulta.

    dispatch ya comprobó que queda al menos un paso por rama.
    """
    branches = max(branches, 1)
    return Budget(
        max_steps=max(1, (budget.max_steps - steps_used) // branches),
        max_cost_usd=max(budget.max_cost_usd - cost_used, 1e-6) / branches,
        max_seconds=budget.max_seconds,
        max_tool_retries=budget.max_tool_retries,
    )


def merge_answers(results: list[SpecialistResult]) -> str:
    """Una respuesta por dominio, en el orden del router. Sin LLM extra: más barato y trazable."""
    if len(results) == 1:
        return results[0].answer
    return "\n\n".join(f"**{result.domain.value}:** {result.answer}" for result in results)


def overall_stop(results: list[SpecialistResult]) -> str:
    """La consulta termina bien solo si todas las ramas respondieron; si no, el primer corte."""
    for result in results:
        if result.stop_reason != StopReason.ANSWER.value:
            return result.stop_reason
    return StopReason.ANSWER.value


@dataclass(frozen=True)
class GraphDeps:
    """Todo lo que el grafo necesita, inyectado (el grafo no crea clientes ni lee configuración)."""

    router: Router
    specialists: dict[Domain, Specialist]
    escalator: Escalator
    knowledge: KnowledgeBase
    tickets: TicketGateway
    embedding_model: str
    budget: Budget
    hitl: bool


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver):
    router, specialists, knowledge, tickets = deps.router, deps.specialists, deps.knowledge, deps.tickets
    embedding_model, budget, hitl = deps.embedding_model, deps.budget, deps.hitl

    def exhausted(state: DeskState) -> StopReason | None:
        """Límite que impide despachar: hace falta al menos un paso por especialista."""
        spent = limit_reached(state.get("steps", 0), state.get("cost_usd", 0.0), time.monotonic() - state["started_at"], budget)
        if spent is None and state["route"] and budget.max_steps - state.get("steps", 0) < len(state["route"].domains):
            return StopReason.MAX_STEPS
        return spent

    async def route(state: DeskState, config: RunnableConfig) -> dict:
        result = await router.classify(state["query"], format_history(state.get("history", [])), config, budget.max_steps)
        return {
            "route": result.decision,
            "steps": len(result.usages),
            "cost_usd": sum(cost_of(usage) for usage in result.usages),
        }

    def dispatch(state: DeskState) -> list[Send] | str:
        decision = state.get("route")
        if decision is None:
            return "router_error"
        if decision.intent == "out_of_scope":
            return "out_of_scope"
        if exhausted(state):
            return "router_error"
        share = split_budget(budget, state.get("steps", 0), state.get("cost_usd", 0.0), len(decision.domains))
        return [
            Send("specialist", SpecialistTask(domain=domain, query=state["query"], history=format_history(state.get("history", [])),
                                              employee_email=state["employee_email"], started_at=state["started_at"], budget=share))
            for domain in decision.domains
        ]

    async def specialist(task: SpecialistTask, config: RunnableConfig) -> dict:
        domain = task["domain"]
        tools = DeskTools(knowledge, tickets, task["employee_email"], embedding_model, allowed_domains=(domain,))
        result = await specialists[domain].run(task["query"], tools, task["budget"], task["started_at"], config, task["history"])
        return {"results": [result], "steps": result.steps, "cost_usd": result.cost_usd,
                "tools_used": [f"{domain.value}.{name}" for name in result.tools_used]}

    def merge(state: DeskState) -> dict:
        order = {domain: n for n, domain in enumerate(state["route"].domains)}
        results = sorted(state.get("results", []), key=lambda result: order.get(result.domain, 99))
        pending = [result.ticket_request for result in results if result.ticket_request]
        return {"answer": merge_answers(results), "stop_reason": overall_stop(results), "pending_tickets": pending}

    def confirm_ticket(state: DeskState) -> dict:
        requests = state["pending_tickets"]
        if not hitl:
            return {"ticket_approved": True}
        listing = "; ".join(f"{request.domain.value}: \"{request.description}\"" for request in requests)
        noun = "un ticket" if len(requests) == 1 else f"{len(requests)} tickets"
        # El grafo se pausa acá (checkpoint). Se retoma con Command(resume="si" | "no").
        decision = interrupt({
            "action": "create_ticket",
            "tickets": [{"category": request.domain.value, "description": request.description} for request in requests],
            "question": f"¿Confirmás crear {noun} ({listing})? (si/no)",
        })
        return {"ticket_approved": str(decision).strip().lower() in APPROVALS}

    async def create_ticket(state: DeskState) -> dict:
        answer = state["answer"]
        if not state.get("ticket_approved"):
            return {"answer": f"{answer}\n\nNo creé el ticket porque no lo confirmaste.", "stop_reason": StopReason.CANCELLED.value}
        created, update = [], {}
        for request in state["pending_tickets"]:
            request_id = str(uuid.uuid4())  # la misma en el reintento: si la respuesta se perdió, no se duplica el ticket
            result, abort = await run_tool(
                lambda req=request, key=request_id: tickets.create_ticket(state["employee_email"], req.domain.value, req.description, key),
                budget.max_tool_retries,
            )
            if abort or not isinstance(result, dict) or "ticket_id" not in result:
                detail = result if isinstance(result, str) else "UNAVAILABLE"
                answer += f"\n\nNo pude crear el ticket de {request.domain.value} ({detail}). Intenta de nuevo más tarde."
                update["stop_reason"] = StopReason.ERROR.value
                continue
            created.append(result["ticket_id"])
            answer += f"\n\nCreé el ticket {result['ticket_id']} ({result['category']}), en estado {result['status']}."
        return {**update, "answer": answer, "ticket_ids": created, "tools_used": ["create_ticket"] * len(created)}

    def out_of_scope(state: DeskState) -> dict:
        return {"answer": OUT_OF_SCOPE_ANSWER, "stop_reason": StopReason.OUT_OF_SCOPE.value}

    def router_error(state: DeskState) -> dict:
        """Ningún especialista llegó a correr: la ruta es inválida o se agotó el presupuesto."""
        if state.get("route") and (limit := exhausted(state)):
            return {"answer": EXHAUSTED_ANSWER.format(limit=EXHAUSTED_LIMITS[limit]), "stop_reason": limit.value}
        return {"answer": ROUTER_ERROR_ANSWER, "stop_reason": StopReason.ERROR.value}

    def needs_escalation(state: DeskState) -> str:
        stop_reason = state.get("stop_reason", "")
        if state.get("ticket_ids") and stop_reason != StopReason.ERROR.value:
            return "finalize"  # ya hay un ticket: una persona lo va a tomar
        return "escalate" if escalation_reason(stop_reason, state.get("results", [])) else "finalize"

    async def escalate(state: DeskState, config: RunnableConfig) -> dict:
        results = state.get("results", [])
        reason = escalation_reason(state.get("stop_reason", ""), results) or "derivación"
        can_spend = limit_reached(state.get("steps", 0), state.get("cost_usd", 0.0), time.monotonic() - state["started_at"], budget) is None
        case, usages = await deps.escalator.summarize(state["query"], reason, results, can_spend, config)
        return {
            "escalation": case,
            "answer": f"{state['answer']}\n\nDerivé tu consulta a una persona de {case['team']} (prioridad {case['priority']}).",
            "steps": len(usages),
            "cost_usd": sum(cost_of(usage) for usage in usages),
        }

    def finalize(state: DeskState) -> dict:
        """Punto único de salida: guarda la consulta en la memoria del hilo."""
        decision = state.get("route")
        turn = {"query": state["query"], "route": [d.value for d in decision.domains] if decision else [],
                "answer": state.get("answer", "")[:MAX_HISTORY_ANSWER_CHARS]}
        return {"history": [*state.get("history", []), turn][-MAX_HISTORY_TURNS:]}

    graph = StateGraph(DeskState)
    graph.add_node("router", route)
    graph.add_node("specialist", specialist)
    graph.add_node("merge", merge)
    graph.add_node("confirm_ticket", confirm_ticket)
    graph.add_node("create_ticket", create_ticket)
    graph.add_node("out_of_scope", out_of_scope)
    graph.add_node("router_error", router_error)
    graph.add_node("escalate", escalate)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", dispatch, ["specialist", "out_of_scope", "router_error"])
    graph.add_edge("specialist", "merge")
    graph.add_conditional_edges("merge", lambda state: "confirm_ticket" if state.get("pending_tickets") else needs_escalation(state),
                                ["confirm_ticket", "escalate", "finalize"])
    graph.add_edge("confirm_ticket", "create_ticket")
    graph.add_conditional_edges("create_ticket", needs_escalation, ["escalate", "finalize"])
    graph.add_edge("out_of_scope", "finalize")
    graph.add_edge("router_error", "escalate")
    graph.add_edge("escalate", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer, name="nubbix_desk")


def initial_state(query: str, employee_email: str) -> dict[str, Any]:
    """Estado de una consulta nueva. `history` no se toca: es la memoria del hilo.

    Los campos con reducer se reinician con Overwrite; si no, en un hilo con memoria se
    sumarían los pasos y el costo de las consultas anteriores.
    """
    return {"query": query, "employee_email": employee_email, "started_at": time.monotonic(),
            "results": Overwrite([]), "steps": Overwrite(0), "cost_usd": Overwrite(0.0), "tools_used": Overwrite([]),
            "ticket_ids": [], "route": None, "answer": "", "stop_reason": "", "pending_tickets": [],
            "ticket_approved": False, "escalation": None}
