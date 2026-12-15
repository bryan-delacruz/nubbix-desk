"""Genera trazas de demostración en Langfuse: una consulta de cada tipo.

Uso: python -m evals.demo_traces
Requiere LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY en .env. Imprime el trace_id de cada consulta.
Los tickets se crean en data/demo_tickets.db (no toca la base real).
"""

import asyncio
import sys

from mcp_server.seed import seed
from src.infrastructure.config import ROOT
from src.interfaces.container import Container

DEMO_DB = ROOT / "data" / "demo_tickets.db"
EMAIL = "ana.perez@nubbix.com"
QUERIES = [
    ("un dominio (HR)", "¿Cuántos días de vacaciones me corresponden con 3 años de antigüedad?"),
    ("un dominio (Finance)", "¿Hasta qué día del mes puedo cargar una rendición de gastos?"),
    ("acción: crear ticket", "Necesito que me creen un ticket porque no puedo configurar el mail corporativo."),
    ("estado de ticket", "¿En qué estado está mi ticket TICK-A1B2C3?"),
    ("multi-dominio", "Me robaron la notebook en un viaje de trabajo: ¿qué hago con el equipo y puedo pedir reintegro de los gastos?"),
    ("fuera de alcance", "¿Me recomendás un restaurante cerca de la oficina?"),
    ("escalamiento", "¿Cuántos días de licencia me corresponden por mudanza?"),
]


async def main() -> int:
    container = Container()
    if not container.settings.tracing_enabled:
        print("Faltan LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY en .env", file=sys.stderr)
        return 1
    DEMO_DB.unlink(missing_ok=True)
    seed(DEMO_DB)
    async with container.tickets(DEMO_DB) as tickets:
        desk = container.desk(tickets, hitl=False, tags=["demo"])
        for kind, query in QUERIES:
            response = await desk.ask(query, EMAIL)
            print(f"{kind:22} route={response.route} stop={response.stop_reason} steps={response.steps} "
                  f"${response.cost_usd:.6f} trace_id={response.trace_id}")
        follow_up = "chat-demo"
        for query in ("¿Cuántos días me dan por casamiento?", "¿Y por nacimiento?"):
            response = await desk.ask(query, EMAIL, thread_id=follow_up)
            print(f"{'memoria':22} route={response.route} trace_id={response.trace_id}")
    container.tracer().flush()
    print(f"\nAbrí {container.settings.langfuse_host} > Tracing y filtrá por el tag 'demo'.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
