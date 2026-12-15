"""Carga tickets de demostración (IDs fijos) para la demo y los evals.

Uso: python -m mcp_server.seed [--db data/tickets.db]
"""

import argparse
import os
from pathlib import Path

from mcp_server.repository import TicketRepository
from mcp_server.server import DEFAULT_DB

DEMO_TICKETS = [
    ("TICK-A1B2C3", "ana.perez@nubbix.com", "IT", "No puedo configurar el mail corporativo en el celular", "OPEN"),
    ("TICK-B4C5D6", "ana.perez@nubbix.com", "Finance", "Reintegro de gastos del viaje a Lima pendiente", "IN_PROGRESS"),
    ("TICK-C7D8E9", "ana.perez@nubbix.com", "HR", "Consulta por certificado de trabajo", "CLOSED"),
    ("TICK-D0E1F2", "luis.gomez@nubbix.com", "IT", "Notebook no enciende", "OPEN"),
]


def seed(path: Path) -> int:
    repository = TicketRepository(path)
    created = 0
    for ticket_id, email, category, description, status in DEMO_TICKETS:
        if repository.get(ticket_id) is None:
            repository.create(email, category, description, status=status, ticket_id=ticket_id)
            created += 1
    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Carga tickets de demostración")
    parser.add_argument("--db", type=Path, default=Path(os.getenv("TICKETS_DB_PATH") or DEFAULT_DB))
    args = parser.parse_args()
    print(f"{seed(args.db)} tickets creados en {args.db}")
