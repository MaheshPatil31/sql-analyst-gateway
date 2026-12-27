"""Per-model token pricing table (USD per 1M tokens) and cost estimator."""

# (input_usd_per_1m, output_usd_per_1m)
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3-flash": (0.30, 2.50),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}

DEFAULT_PRICING: tuple[float, float] = (0.50, 1.50)


def _lookup(model: str) -> tuple[float, float]:
    key = (model or "").lower()
    if key in PRICING:
        return PRICING[key]
    for name, rates in PRICING.items():
        if key.startswith(name):
            return rates
    return DEFAULT_PRICING


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """Return estimated USD cost for a completion call."""
    in_rate, out_rate = _lookup(model)
    return (max(tokens_in, 0) * in_rate + max(tokens_out, 0) * out_rate) / 1_000_000.0
