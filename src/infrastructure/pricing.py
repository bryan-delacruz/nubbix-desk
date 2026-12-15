"""Precios por modelo (USD por 1M de tokens) y cálculo del costo de cada llamada."""

from src.domain.models import Usage

OPENAI_PRICING_URL = "https://developers.openai.com/api/docs/pricing"

# modelo: (entrada, salida). Verificados el 2026-11-29 (mismos valores que en M2).
PRICES: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-luna": (0.20, 1.20),
    "text-embedding-3-small": (0.02, 0.0),
}


def cost_of(usage: Usage) -> float:
    """Costo en USD. Un modelo sin precio conocido cuesta 0 y se avisa en el README."""
    price_in, price_out = PRICES.get(usage.model, (0.0, 0.0))
    return round((usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000, 8)
