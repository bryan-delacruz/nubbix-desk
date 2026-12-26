"""Agente escrito a mano, sin framework (Clase 1): el loop completo a la vista.

Un solo agente con todas las herramientas. Cada vuelta del loop:
1. Revisa las stopping rules (pasos, costo, tiempo): las decide el código, no el modelo.
2. Llama al modelo. Un error transitorio se reintenta una vez; uno permanente corta.
3. Si el modelo no pide herramientas, esa es la respuesta.
4. Ejecuta cada herramienta. Una llamada idéntica a una anterior corta el loop (el modelo
   está dando vueltas). Un error se clasifica (triage): reintentar, devolverlo al modelo
   para que corrija, o abortar.

Uso: python -m agents.handwritten_agent "¿Cuántos días tengo por casamiento?" [--email ana.perez@nubbix.com]
"""

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

from agents.tool_runner import run_tool
from agents.tools import DeskTools
from src.domain.errors import LLMError, ToolInputError
from src.domain.models import DeskResponse, Domain, Prompt, Usage
from src.domain.ports import Tracer
from src.domain.stopping import (
    Budget,
    ErrorAction,
    StopReason,
    call_signature,
    limit_reached,
    triage,
)
from src.infrastructure.pricing import cost_of
from src.infrastructure.tracing import NoopTracer

OUT_OF_SCOPE_ANSWER = "Solo puedo ayudarte con consultas de HR, IT y Finance de Nubbix."
FALLBACK = {
    StopReason.MAX_STEPS: "No pude completar la consulta dentro del límite de pasos. La derivo a una persona de la mesa de ayuda.",
    StopReason.BUDGET: "La consulta superó el presupuesto de costo. La derivo a una persona de la mesa de ayuda.",
    StopReason.TIMEOUT: "La consulta superó el tiempo máximo. La derivo a una persona de la mesa de ayuda.",
    StopReason.REPEATED_CALL: "No pude avanzar con la consulta (acción repetida). La derivo a una persona de la mesa de ayuda.",
    StopReason.ERROR: "Hubo un error técnico al procesar la consulta. Intenta de nuevo en unos minutos.",
}

TOOLS = [
    {"type": "function", "name": "search_docs", "description": "Busca en la documentación oficial de un dominio.",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["domain", "query"],
                    "properties": {"domain": {"type": "string", "enum": [d.value for d in Domain]}, "query": {"type": "string"}}}},
    {"type": "function", "name": "get_ticket_status", "description": "Estado de un ticket del empleado (TICK-XXXXXX).",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["ticket_id"],
                    "properties": {"ticket_id": {"type": "string"}}}},
    {"type": "function", "name": "create_ticket", "description": "Crea un ticket para el empleado.",
     "parameters": {"type": "object", "additionalProperties": False, "required": ["category", "description"],
                    "properties": {"category": {"type": "string", "enum": [d.value for d in Domain]}, "description": {"type": "string"}}}},
]


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str  # JSON tal como lo generó el modelo


@dataclass(frozen=True)
class ModelTurn:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    items: list[Any] = field(default_factory=list)  # salida cruda, se reenvía en la siguiente vuelta


class ToolCallingModel(Protocol):
    async def respond(self, system: str, items: list, tools: list[dict], max_tokens: int) -> ModelTurn: ...


class OpenAIResponsesModel:
    """Adaptador de la Responses API de OpenAI con function calling."""

    def __init__(self, api_key: str | None, model: str, reasoning_effort: str):
        if not api_key:
            raise ValueError("Falta OPENAI_API_KEY en el archivo .env")
        self.model = model
        self.reasoning_effort = reasoning_effort
        # max_retries=0: los reintentos los decide el loop (triage), no el SDK.
        self.client = openai.AsyncOpenAI(api_key=api_key, base_url="https://api.openai.com/v1", timeout=30.0, max_retries=0)

    async def respond(self, system: str, items: list, tools: list[dict], max_tokens: int) -> ModelTurn:
        try:
            response = await self.client.responses.create(
                model=self.model, instructions=system, input=items, tools=tools, max_output_tokens=max_tokens,
                reasoning={"effort": self.reasoning_effort}, store=False,
            )
        except openai.APIStatusError as error:
            raise LLMError(f"OpenAI HTTP {error.status_code}", transient=error.status_code in (408, 409, 429) or error.status_code >= 500) from error
        except openai.APIConnectionError as error:
            raise LLMError("No se pudo conectar con OpenAI", transient=True) from error
        calls = [ToolCall(item.call_id, item.name, item.arguments) for item in response.output if item.type == "function_call"]
        usage = Usage(self.model, response.usage.input_tokens if response.usage else 0, response.usage.output_tokens if response.usage else 0)
        return ModelTurn(response.output_text or "", calls, usage, [item.model_dump(exclude_none=True) for item in response.output])


class HandwrittenAgent:
    def __init__(self, model: ToolCallingModel, tools: DeskTools, prompt: Prompt, budget: Budget,
                 clock: Callable[[], float] = time.monotonic, tracer: Tracer | None = None):
        self.model = model
        self.tracer = tracer or NoopTracer()
        self.tools = tools
        self.prompt = prompt
        self.budget = budget
        self.clock = clock
        self.handlers = {
            "search_docs": lambda arguments: asyncio.to_thread(self.tools.search_docs, arguments),
            "get_ticket_status": self.tools.get_ticket_status,
            "create_ticket": self.tools.create_ticket,
        }

    async def run(self, query: str) -> DeskResponse:
        trace_id = self.tracer.new_trace_id()
        with self.tracer.observation(trace_id, "handwritten_agent", "agent", input={"query": query}) as span:
            response = await self._run(query)
            span.update(output=response.model_dump(exclude={"query"}))
        await asyncio.to_thread(self.tracer.flush)
        return response.model_copy(update={"trace_id": trace_id})

    async def _run(self, query: str) -> DeskResponse:
        started = self.clock()
        system = self.prompt.system.format(employee_email=self.tools.employee_email)
        items: list = [{"role": "user", "content": self.prompt.user.format(query=query)}]
        steps, llm_cost, seen = 0, 0.0, set()
        tools_used: list[str] = []
        route: list[str] = []
        ticket_id = None
        answer, stop = "", None

        while stop is None:
            stop = limit_reached(steps, llm_cost + self.tools.cost_usd, self.clock() - started, self.budget)
            if stop:
                break
            try:
                with self.tracer.observation(None, "llm", "generation", input=items[-1]) as generation:
                    turn = await self._call_model(system, items)
                    generation.update(model=turn.usage.model, output={"text": turn.text, "tool_calls": [c.name for c in turn.tool_calls]},
                                      usage_details={"input": turn.usage.input_tokens, "output": turn.usage.output_tokens})
            except LLMError:
                stop = StopReason.ERROR
                break
            steps += 1
            llm_cost += cost_of(turn.usage)
            if not turn.tool_calls:
                answer = turn.text.strip()
                if not answer:
                    stop = StopReason.ERROR  # terminó sin texto: no se devuelve una respuesta vacía
                else:
                    stop = StopReason.OUT_OF_SCOPE if answer == OUT_OF_SCOPE_ANSWER else StopReason.ANSWER
                break
            items.extend(turn.items)
            for call in turn.tool_calls:
                arguments = self._parse(call.arguments)
                signature = call_signature(call.name, arguments)
                if signature in seen:
                    stop = StopReason.REPEATED_CALL
                    break
                seen.add(signature)
                tools_used.append(call.name)
                self._track_route(call.name, arguments, route)
                with self.tracer.observation(None, call.name, "tool", input=arguments) as tool_span:
                    output, abort = await self._execute(call.name, arguments)
                    tool_span.update(output=output, level="ERROR" if abort else "DEFAULT")
                if abort:
                    stop = StopReason.ERROR
                    break
                if call.name == "create_ticket" and output.startswith("{"):
                    ticket_id = json.loads(output).get("ticket_id")
                items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})

        return DeskResponse(
            query=query, route=route, intent="handwritten", answer=answer or FALLBACK[stop], tools_used=tools_used,
            steps=steps, stop_reason=stop.value, cost_usd=round(llm_cost + self.tools.cost_usd, 6),
            latency_s=round(self.clock() - started, 2), sources=self.tools.sources, ticket_id=ticket_id,
        )

    async def _call_model(self, system: str, items: list) -> ModelTurn:
        for attempt in range(self.budget.max_tool_retries + 1):
            try:
                return await self.model.respond(system, items, TOOLS, self.prompt.max_tokens)
            except LLMError as error:
                if triage(error) != ErrorAction.RETRY or attempt == self.budget.max_tool_retries:
                    raise
        raise AssertionError("inalcanzable")

    async def _execute(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Ejecuta una herramienta. Devuelve (salida para el modelo, abortar)."""
        handler = self.handlers.get(name)

        def call():
            if handler is None:
                raise ToolInputError(f"Herramienta desconocida: {name}")
            return handler(arguments)

        output, abort = await run_tool(call, self.budget.max_tool_retries)
        return output or "", abort

    @staticmethod
    def _parse(raw: str) -> dict:
        try:
            value = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _track_route(name: str, arguments: dict, route: list[str]) -> None:
        domain = arguments.get("domain") or arguments.get("category")
        if name == "get_ticket_status":
            domain = domain or Domain.IT.value
        if isinstance(domain, str):
            for known in Domain:
                if domain.lower() == known.value.lower() and known.value not in route:
                    route.append(known.value)


async def _demo(query: str, email: str) -> None:
    from src.interfaces.container import Container

    container = Container()
    async with container.tickets() as tickets:
        agent = container.handwritten_agent(tickets, email)
        print((await agent.run(query)).model_dump_json(indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agente escrito a mano (sin framework)")
    parser.add_argument("query")
    parser.add_argument("--email", default="ana.perez@nubbix.com")
    args = parser.parse_args()
    asyncio.run(_demo(args.query, args.email))
