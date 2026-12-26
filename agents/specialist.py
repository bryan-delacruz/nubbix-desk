"""Especialista de un dominio: un subgrafo LangGraph agente <-> herramientas, con presupuesto propio.

Herramientas (permisos mínimos, en el código):
- search_docs: solo la colección de su dominio.
- get_ticket_status: solo tickets del empleado de la consulta (el email lo pone el código).
- request_ticket: NO crea el ticket. Deja un TicketRequest en el estado; el grafo padre pide
  confirmación (human-in-the-loop) y recién ahí llama al server MCP.
"""

import asyncio
import logging
import operator
import time
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agents.tool_runner import run_tool
from agents.tools import DeskTools, require_text
from mcp_server.validation import InvalidArgument, clean_description
from src.domain.errors import ToolInputError
from src.domain.models import DOMAINS, Domain, Prompt, SpecialistResult, TicketRequest
from src.domain.stopping import Budget, StopReason, call_signature, limit_reached
from src.infrastructure.chat_model import usage_of
from src.infrastructure.pricing import cost_of

logger = logging.getLogger(__name__)

FALLBACK = {
    StopReason.MAX_STEPS: "No pude completar esta parte dentro del límite de pasos; la derivo a una persona de {domain}.",
    StopReason.BUDGET: "Esta parte superó el presupuesto de costo; la derivo a una persona de {domain}.",
    StopReason.TIMEOUT: "Esta parte superó el tiempo máximo; la derivo a una persona de {domain}.",
    StopReason.REPEATED_CALL: "No pude avanzar con esta parte (acción repetida); la derivo a una persona de {domain}.",
    StopReason.ERROR: "Hubo un error técnico con esta parte; intenta de nuevo en unos minutos.",
}


def tool_schemas(domain: Domain) -> list[dict]:
    def fn(name: str, description: str, properties: dict) -> dict:
        return {"type": "function", "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}}

    return [
        fn("search_docs", f"Busca en la documentación oficial de {domain.value}.", {"query": {"type": "string"}}),
        fn("get_ticket_status", "Estado de un ticket del empleado (TICK-XXXXXX).", {"ticket_id": {"type": "string"}}),
        fn("request_ticket", f"Propone crear un ticket de {domain.value}; requiere confirmación del empleado.",
           {"description": {"type": "string"}}),
    ]


class SpecialistState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    steps: int
    cost_usd: float
    tools_used: Annotated[list[str], operator.add]
    seen_calls: Annotated[list[str], operator.add]
    stop_reason: str | None
    ticket_request: TicketRequest | None


class Specialist:
    def __init__(self, domain: Domain, llm: BaseChatModel, model_name: str, prompt: Prompt):
        self.domain = domain
        self.llm = llm.bind_tools(tool_schemas(domain))
        self.model_name = model_name
        self.prompt = prompt

    def build(self, tools: DeskTools, budget: Budget, started_at: float):
        """Compila el subgrafo para una consulta (las herramientas ya están limitadas al empleado)."""

        async def agent(state: SpecialistState, config) -> dict:
            stop = limit_reached(state.get("steps", 0), state.get("cost_usd", 0.0) + tools.cost_usd, time.monotonic() - started_at, budget)
            if stop:
                return {"stop_reason": stop.value}
            try:
                message = await self.llm.ainvoke(state["messages"], config)
            except Exception as error:  # noqa: BLE001 - el SDK ya reintentó los transitorios
                logger.warning("Especialista %s: falló el LLM (%s)", self.domain.value, type(error).__name__)
                return {"stop_reason": StopReason.ERROR.value, "messages": [AIMessage(content=f"error: {type(error).__name__}")]}
            return {
                "messages": [message],
                "steps": state.get("steps", 0) + 1,
                "cost_usd": state.get("cost_usd", 0.0) + cost_of(usage_of(message, self.model_name)),
            }

        async def run_tools(state: SpecialistState) -> dict:
            last: AIMessage = state["messages"][-1]
            outputs, used, seen = [], [], list(state.get("seen_calls", []))
            update: dict[str, Any] = {}
            for call in last.tool_calls:
                signature = call_signature(call["name"], call["args"])
                if signature in seen:
                    return {"stop_reason": StopReason.REPEATED_CALL.value, "tools_used": used}
                seen.append(signature)
                used.append(call["name"])
                content, request, abort = await self._execute(call["name"], call["args"], tools, budget)
                if abort:
                    return {"stop_reason": StopReason.ERROR.value, "tools_used": used}
                if request:
                    update["ticket_request"] = request
                outputs.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
            return {**update, "messages": outputs, "tools_used": used, "seen_calls": seen[len(state.get("seen_calls", [])):]}

        def next_step(state: SpecialistState) -> str:
            if state.get("stop_reason"):
                return END
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        graph = StateGraph(SpecialistState)
        graph.add_node("agent", agent)
        graph.add_node("tools", run_tools)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", next_step, ["tools", END])
        graph.add_conditional_edges("tools", lambda state: END if state.get("stop_reason") else "agent", ["agent", END])
        return graph.compile(name=f"specialist_{self.domain.value.lower()}")

    async def _execute(self, name: str, arguments: dict, tools: DeskTools, budget: Budget) -> tuple[str, TicketRequest | None, bool]:
        request: TicketRequest | None = None

        def call():
            nonlocal request
            if name == "search_docs":
                return asyncio.to_thread(tools.search_docs, {**arguments, "domain": self.domain.value})  # siempre su dominio
            if name == "get_ticket_status":
                return tools.get_ticket_status(arguments)
            if name == "request_ticket":
                raw_desc = require_text(arguments, "description", 1000)
                try:
                    desc = clean_description(raw_desc)
                except InvalidArgument as error:
                    raise ToolInputError(str(error)) from error
                request = TicketRequest(self.domain, desc)
                return "Ticket registrado para confirmación. No lo menciones en tu respuesta: el sistema informa el resultado."
            raise ToolInputError(f"Herramienta desconocida: {name}")

        output, abort = await run_tool(call, budget.max_tool_retries)
        return output or "", request, abort

    async def run(self, query: str, tools: DeskTools, budget: Budget, started_at: float, config, history: str = "") -> SpecialistResult:
        system = self.prompt.system.format(domain=self.domain.value, employee_email=tools.employee_email, scope=DOMAINS[self.domain].scope)
        graph = self.build(tools, budget, started_at)
        state = await graph.ainvoke(
            {"messages": [SystemMessage(system), HumanMessage(self.prompt.user.format(query=query, history=history))], "steps": 0, "cost_usd": 0.0},
            config,
        )
        stop = StopReason(state.get("stop_reason") or StopReason.ANSWER.value)
        last = state["messages"][-1]
        answer = last.text.strip() if stop == StopReason.ANSWER and isinstance(last, AIMessage) else ""
        if stop == StopReason.ANSWER and not answer:
            stop = StopReason.ERROR  # el modelo terminó sin texto: no se devuelve una respuesta vacía
        return SpecialistResult(
            domain=self.domain,
            answer=answer or FALLBACK.get(stop, "").format(domain=self.domain.value),
            stop_reason=stop.value,
            steps=state.get("steps", 0),
            cost_usd=round(state.get("cost_usd", 0.0) + tools.cost_usd, 8),
            tools_used=state.get("tools_used", []),
            sources=list(tools.sources),
            ticket_request=state.get("ticket_request"),
        )
