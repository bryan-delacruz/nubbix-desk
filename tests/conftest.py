import pytest

from src.domain.models import Prompt


@pytest.fixture
def prompt():
    return Prompt(version="t", description="t", max_tokens=100,
                  system="especialista de {domain} {employee_email} {scope}", user="{history}{query}")
