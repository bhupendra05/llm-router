"""Model registry — tiers, pricing, and capability thresholds."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelSpec:
    id: str                     # API model ID
    provider: str               # openai | anthropic | google | groq | ollama
    tier: str                   # fast | balanced | powerful | expert
    min_complexity: float       # minimum prompt score to use this model
    max_complexity: float       # maximum prompt score (above → escalate)
    context_window: int         # max tokens
    cost_input_per_1m: float    # USD per 1M input tokens
    cost_output_per_1m: float   # USD per 1M output tokens
    tags: List[str] = field(default_factory=list)

    @property
    def cost_ratio(self) -> float:
        """Relative cost vs cheapest model (higher = more expensive)."""
        return (self.cost_input_per_1m + self.cost_output_per_1m) / 2


# Default model registry — update costs as pricing changes
DEFAULT_MODELS: List[ModelSpec] = [
    # ── Fast / Cheap ──────────────────────────────────────────────────────
    ModelSpec(
        id="gpt-3.5-turbo",
        provider="openai",
        tier="fast",
        min_complexity=0, max_complexity=40,
        context_window=16_385,
        cost_input_per_1m=0.50, cost_output_per_1m=1.50,
        tags=["chat", "fast"],
    ),
    ModelSpec(
        id="claude-haiku-3-5",
        provider="anthropic",
        tier="fast",
        min_complexity=0, max_complexity=40,
        context_window=200_000,
        cost_input_per_1m=0.80, cost_output_per_1m=4.00,
        tags=["chat", "fast", "long-context"],
    ),
    ModelSpec(
        id="gemini-1.5-flash",
        provider="google",
        tier="fast",
        min_complexity=0, max_complexity=45,
        context_window=1_000_000,
        cost_input_per_1m=0.075, cost_output_per_1m=0.30,
        tags=["chat", "fast", "long-context", "multimodal"],
    ),
    ModelSpec(
        id="llama-3.1-8b-instant",
        provider="groq",
        tier="fast",
        min_complexity=0, max_complexity=35,
        context_window=131_072,
        cost_input_per_1m=0.05, cost_output_per_1m=0.08,
        tags=["chat", "fast", "free"],
    ),
    # ── Balanced ──────────────────────────────────────────────────────────
    ModelSpec(
        id="gpt-4o-mini",
        provider="openai",
        tier="balanced",
        min_complexity=30, max_complexity=65,
        context_window=128_000,
        cost_input_per_1m=0.15, cost_output_per_1m=0.60,
        tags=["chat", "balanced", "vision"],
    ),
    ModelSpec(
        id="claude-sonnet-3-5",
        provider="anthropic",
        tier="balanced",
        min_complexity=30, max_complexity=65,
        context_window=200_000,
        cost_input_per_1m=3.00, cost_output_per_1m=15.00,
        tags=["chat", "balanced", "coding"],
    ),
    ModelSpec(
        id="gemini-1.5-pro",
        provider="google",
        tier="balanced",
        min_complexity=35, max_complexity=70,
        context_window=2_000_000,
        cost_input_per_1m=3.50, cost_output_per_1m=10.50,
        tags=["balanced", "long-context", "multimodal"],
    ),
    # ── Powerful ─────────────────────────────────────────────────────────
    ModelSpec(
        id="gpt-4o",
        provider="openai",
        tier="powerful",
        min_complexity=55, max_complexity=82,
        context_window=128_000,
        cost_input_per_1m=2.50, cost_output_per_1m=10.00,
        tags=["powerful", "vision", "coding"],
    ),
    ModelSpec(
        id="claude-sonnet-4-5",
        provider="anthropic",
        tier="powerful",
        min_complexity=55, max_complexity=82,
        context_window=200_000,
        cost_input_per_1m=3.00, cost_output_per_1m=15.00,
        tags=["powerful", "coding", "agentic"],
    ),
    # ── Expert ───────────────────────────────────────────────────────────
    ModelSpec(
        id="gpt-4-turbo",
        provider="openai",
        tier="expert",
        min_complexity=75, max_complexity=100,
        context_window=128_000,
        cost_input_per_1m=10.00, cost_output_per_1m=30.00,
        tags=["expert", "reasoning"],
    ),
    ModelSpec(
        id="claude-opus-4",
        provider="anthropic",
        tier="expert",
        min_complexity=75, max_complexity=100,
        context_window=200_000,
        cost_input_per_1m=15.00, cost_output_per_1m=75.00,
        tags=["expert", "reasoning", "agentic"],
    ),
    ModelSpec(
        id="o1",
        provider="openai",
        tier="expert",
        min_complexity=80, max_complexity=100,
        context_window=128_000,
        cost_input_per_1m=15.00, cost_output_per_1m=60.00,
        tags=["expert", "reasoning", "math"],
    ),
]

_BY_ID: Dict[str, ModelSpec] = {m.id: m for m in DEFAULT_MODELS}


def get_model(model_id: str) -> Optional[ModelSpec]:
    return _BY_ID.get(model_id)


def models_for_provider(provider: str) -> List[ModelSpec]:
    return [m for m in DEFAULT_MODELS if m.provider == provider]


def cheapest_model(provider: Optional[str] = None) -> ModelSpec:
    pool = DEFAULT_MODELS if provider is None else models_for_provider(provider)
    return min(pool, key=lambda m: m.cost_input_per_1m)
