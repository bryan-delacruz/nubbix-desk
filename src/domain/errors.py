"""Errores del dominio. Los adaptadores traducen los errores de cada SDK a estos tipos."""


class DeskError(Exception):
    """Base de los errores de Nubbix Desk."""


class LLMError(DeskError):
    """Falla al llamar a un modelo. `transient` indica si tiene sentido reintentar."""

    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class ToolInputError(DeskError):
    """El modelo pidió una herramienta con argumentos inválidos: se le devuelve el error para que corrija."""


class TicketServiceError(DeskError):
    """El server MCP de tickets respondió con un error tipado (code) o no respondió."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class IndexNotFoundError(DeskError):
    """Todavía no se corrió la ingesta del índice de un dominio."""
