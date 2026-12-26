"""Base de tickets en SQLite. Consultas parametrizadas: nunca se arma SQL con texto del cliente.

Esquema = el de referencia de la consigna + created_at y updated_at, y la tabla ticket_requests
(claves de idempotencia). Los cambios están documentados en el README.
"""

import secrets
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    employee_email TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tickets_email ON tickets(employee_email);
CREATE TABLE IF NOT EXISTS ticket_requests (
    employee_email TEXT NOT NULL,
    request_id TEXT NOT NULL,
    ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id),
    PRIMARY KEY (employee_email, request_id)
);
"""
MAX_ID_ATTEMPTS = 5


def new_ticket_id() -> str:
    return f"TICK-{secrets.token_hex(3).upper()}"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class TicketRepository:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def create(self, employee_email: str, category: str, description: str, status: str = "OPEN", ticket_id: str | None = None,
               request_id: str | None = None) -> dict:
        """Inserta un ticket. Reintenta si el ID aleatorio choca con uno existente.

        Con request_id es idempotente: si ese empleado ya creó un ticket con esa clave, devuelve el mismo.
        """
        for _ in range(MAX_ID_ATTEMPTS):
            if request_id and (existing := self._by_request(employee_email, request_id)):
                return existing
            candidate = ticket_id or new_ticket_id()
            stamp = now()
            try:
                with closing(self._connect()) as db, db:
                    db.execute(
                        "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (candidate, employee_email, category, description, status, stamp, stamp),
                    )
                    if request_id:  # misma transacción: el ticket y su clave se guardan juntos o no se guardan
                        db.execute("INSERT INTO ticket_requests VALUES (?, ?, ?)", (employee_email, request_id, candidate))
                return self.get(candidate)
            except sqlite3.IntegrityError:
                if ticket_id:
                    raise
        raise RuntimeError("No se pudo generar un ID de ticket único")

    def _by_request(self, employee_email: str, request_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT t.* FROM tickets t JOIN ticket_requests r ON r.ticket_id = t.ticket_id "
                "WHERE r.employee_email = ? AND r.request_id = ?",
                (employee_email, request_id),
            ).fetchone()
        return dict(row) if row else None

    def get(self, ticket_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return dict(row) if row else None
