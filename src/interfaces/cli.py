"""CLI de Nubbix Desk.

Uso:
    python -m src.main "¿Cuántos días tengo por casamiento?"
    python -m src.main "Necesito un ticket: no me anda la VPN" --email ana.perez@nubbix.com
    python -m src.main "..." --no-hitl          # crea tickets sin pedir confirmación
    python -m src.main --chat                    # conversación con memoria (mismo hilo)
    python -m src.main --graph                   # imprime el diagrama del grafo (Mermaid)
"""

import argparse
import asyncio
import sys
import uuid

from mcp_server.validation import InvalidArgument, clean_email
from src.domain.errors import DeskError
from src.interfaces.container import Container

EXPECTED_ERRORS = (InvalidArgument, DeskError, ValueError)  # se informan con un mensaje, sin traceback


def expected_error(error: BaseException) -> BaseException | None:
    """El error esperado que hay adentro, o None. El cliente MCP envuelve los errores en ExceptionGroup."""
    while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    return error if isinstance(error, EXPECTED_ERRORS) else None


async def ask_in_terminal(payload: dict) -> str:
    print(f"\n{payload['question']}", file=sys.stderr)
    try:
        return await asyncio.to_thread(input, "> ")
    except EOFError:  # sin terminal o Ctrl-D: sin una confirmación explícita no se crea el ticket
        return "no"


async def run(args) -> int:
    container = Container()
    async with container.tickets() as tickets:
        desk = container.desk(tickets, hitl=False if args.no_hitl else None, tags=["cli"])
        if args.graph:
            print(desk.graph.get_graph(xray=True).draw_mermaid())
            return 0
        if args.chat:
            return await chat(desk, args.email)
        response = await desk.ask(args.query, args.email, approver=ask_in_terminal)
    print(response.model_dump_json(indent=2))
    return 0


async def chat(desk, email: str) -> int:
    """Conversación: todas las consultas usan el mismo hilo, así el grafo recuerda las anteriores."""
    thread_id = f"chat-{uuid.uuid4()}"
    print("Nubbix Desk. Escribe tu consulta (línea vacía para salir).", file=sys.stderr)
    while True:
        try:
            query = (await asyncio.to_thread(input, "\ntú> ")).strip()
        except EOFError:
            return 0
        if not query:
            return 0
        try:
            response = await desk.ask(query, email, approver=ask_in_terminal, thread_id=thread_id)
        except EXPECTED_ERRORS as error:  # una consulta inválida no termina la conversación
            print(f"Error: {error}", file=sys.stderr)
            continue
        route = ", ".join(response.route) or "sin ruta"
        print(f"desk [{route} · {response.stop_reason} · {response.steps} pasos · ${response.cost_usd:.6f}]> {response.answer}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nubbix Desk: mesa de ayuda multi-agente")
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--email", default="ana.perez@nubbix.com", help="email corporativo del empleado")
    parser.add_argument("--no-hitl", action="store_true", help="no pedir confirmación antes de crear tickets")
    parser.add_argument("--chat", action="store_true", help="conversación con memoria entre consultas")
    parser.add_argument("--graph", action="store_true", help="imprime el grafo en Mermaid y sale")
    args = parser.parse_args(argv)
    try:
        args.email = clean_email(args.email)
        if not (args.graph or args.chat) and not args.query.strip():
            parser.error("falta la consulta")
        return asyncio.run(run(args))
    except (*EXPECTED_ERRORS, BaseExceptionGroup) as error:
        known = expected_error(error)
        if known is None:
            raise
        print(f"Error: {known}", file=sys.stderr)
        return 1
