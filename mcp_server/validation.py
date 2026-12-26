"""Validación de entradas del server MCP. No supone que el cliente es nuestro agente."""

import re

EMAIL = re.compile(r"^[a-z0-9._%+-]{1,64}@nubbix\.com$")  # solo empleados de Nubbix
TICKET_ID = re.compile(r"^TICK-[A-F0-9]{6}$")
REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
CATEGORIES = ("IT", "HR", "Finance")
STATUSES = ("OPEN", "IN_PROGRESS", "CLOSED")
MIN_DESCRIPTION, MAX_DESCRIPTION = 10, 1000
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InvalidArgument(ValueError):
    """Argumento inválido. El mensaje se devuelve tal cual al cliente: no debe filtrar datos."""


def clean_email(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidArgument("employee_email debe ser texto")
    email = value.strip().lower()
    if not EMAIL.fullmatch(email):
        raise InvalidArgument("employee_email debe ser un correo corporativo válido (@nubbix.com)")
    return email


def clean_ticket_id(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidArgument("ticket_id debe ser texto")
    ticket_id = value.strip().upper()
    if not TICKET_ID.fullmatch(ticket_id):
        raise InvalidArgument("ticket_id debe tener el formato TICK-XXXXXX (6 caracteres hexadecimales)")
    return ticket_id


def clean_request_id(value: object) -> str | None:
    """Clave de idempotencia opcional: vacía o ausente significa sin clave."""
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not REQUEST_ID.fullmatch(value):
        raise InvalidArgument("request_id debe tener entre 8 y 64 letras, números o guiones")
    return value


def clean_category(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidArgument("category debe ser texto")
    for category in CATEGORIES:
        if value.strip().lower() == category.lower():
            return category
    raise InvalidArgument(f"category debe ser una de: {', '.join(CATEGORIES)}")


def clean_description(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidArgument("description debe ser texto")
    text = " ".join(CONTROL_CHARS.sub("", value).split())
    if not MIN_DESCRIPTION <= len(text) <= MAX_DESCRIPTION:
        raise InvalidArgument(f"description debe tener entre {MIN_DESCRIPTION} y {MAX_DESCRIPTION} caracteres")
    return text
