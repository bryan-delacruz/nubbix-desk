"""La CLI sin entrada disponible (EOF): no crea tickets ni termina con un traceback."""

from src.interfaces import cli


def _no_input(_prompt=""):
    raise EOFError


async def test_confirmation_without_input_is_a_rejection(monkeypatch):
    monkeypatch.setattr("builtins.input", _no_input)
    assert await cli.ask_in_terminal({"question": "¿Confirmás?"}) == "no"


async def test_chat_ends_cleanly_on_eof(monkeypatch):
    monkeypatch.setattr("builtins.input", _no_input)
    assert await cli.chat(desk=None, email="ana.perez@nubbix.com") == 0


def test_missing_api_key_is_a_clear_message(monkeypatch, tmp_path, capsys):
    # Lanza el server MCP real: el error sale envuelto en ExceptionGroup y la CLI lo tiene que desenvolver.
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("TICKETS_DB_PATH", str(tmp_path / "t.db"))
    assert cli.main(["hola"]) == 1
    error = capsys.readouterr().err
    assert "Error: Falta OPENAI_API_KEY" in error and "Traceback" not in error


def test_unexpected_errors_are_not_hidden():
    assert cli.expected_error(ExceptionGroup("g", [RuntimeError("bug")])) is None
    assert cli.expected_error(ExceptionGroup("g", [ValueError("a"), RuntimeError("bug")])) is None


async def test_chat_survives_an_invalid_query(monkeypatch, capsys):
    class Desk:
        async def ask(self, *args, **kwargs):
            raise ValueError("La consulta está vacía")

    lines = iter(["<consulta>", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(lines))
    assert await cli.chat(Desk(), "ana.perez@nubbix.com") == 0
    assert "La consulta está vacía" in capsys.readouterr().err
