"""
Core routing engine.

Selects the cheapest model capable of handling a prompt at a given
complexity score, with optional provider and tag constraints.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .scorer import score as _score, ScoreBreakdown
from .models import ModelSpec, DEFAULT_MODELS, _BY_ID


@dataclass
class RoutingDecision:
    model: ModelSpec
    complexity: ScoreBreakdown
    candidates_considered: int
    reason: str
    elapsed_ms: float


@dataclass
class UsageRecord:
    model_id: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    complexity_score: float
    cost_usd: float
    timestamp: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class RouterStats:
    total_calls: int = 0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    calls_by_tier: Dict[str, int] = field(default_factory=dict)
    cost_by_model: Dict[str, float] = field(default_factory=dict)
    _baseline_cost_usd: float = 0.0   # cost if always using expensive model

    @property
    def savings_usd(self) -> float:
        return max(0.0, self._baseline_cost_usd - self.total_cost_usd)

    @property
    def savings_pct(self) -> float:
        if self._baseline_cost_usd == 0:
            return 0.0
        return self.savings_usd / self._baseline_cost_usd * 100


class LLMRouter:
    """
    Routes prompts to the cheapest capable model.

    Args:
        models: list of ModelSpec to consider (default: all built-in models)
        provider: restrict routing to a single provider (e.g. "openai")
        min_tier: minimum tier to ever use ("fast"|"balanced"|"powerful"|"expert")
        max_tier: maximum tier to ever use
        complexity_boost: add N points to every score (make routing more conservative)
        fallback_model: model_id to use if no match found
        baseline_model: model_id used for savings calculation (default: most expensive match)
    """

    _TIER_ORDER = ["fast", "balanced", "powerful", "expert"]

    def __init__(
        self,
        models: Optional[List[ModelSpec]] = None,
        provider: Optional[str] = None,
        min_tier: str = "fast",
        max_tier: str = "expert",
        complexity_boost: float = 0.0,
        fallback_model: Optional[str] = None,
        baseline_model: Optional[str] = None,
    ) -> None:
        pool = models or DEFAULT_MODELS
        if provider:
            pool = [m for m in pool if m.provider == provider]

        min_idx = self._TIER_ORDER.index(min_tier)
        max_idx = self._TIER_ORDER.index(max_tier)
        self._pool = [
            m for m in pool
            if self._TIER_ORDER.index(m.tier) >= min_idx
            and self._TIER_ORDER.index(m.tier) <= max_idx
        ]
        self._pool.sort(key=lambda m: m.cost_input_per_1m)

        self._boost = complexity_boost
        self._fallback = fallback_model or (self._pool[-1].id if self._pool else None)
        self._baseline = baseline_model
        self.stats = RouterStats()

    def route(self, prompt: str) -> RoutingDecision:
        """Score *prompt* and return the cheapest capable model."""
        t0 = time.perf_counter()
        breakdown = _score(prompt)
        adjusted = min(100.0, breakdown.total + self._boost)

        candidates = [
            m for m in self._pool
            if m.min_complexity <= adjusted <= m.max_complexity
        ]

        if not candidates:
            # No exact match — use cheapest model that can handle >= score
            candidates = [m for m in self._pool if m.max_complexity >= adjusted]
            if not candidates and self._pool:
                candidates = [self._pool[-1]]  # fallback to most powerful

        if not candidates:
            raise RuntimeError("No models configured. Add models to the router.")

        # Pick cheapest candidate
        chosen = min(candidates, key=lambda m: m.cost_input_per_1m)

        tier_label = chosen.tier
        self.stats.calls_by_tier[tier_label] = self.stats.calls_by_tier.get(tier_label, 0) + 1
        self.stats.total_calls += 1

        reason = (
            f"complexity={adjusted:.0f} → tier={chosen.tier} "
            f"(cheapest of {len(candidates)} candidate(s))"
        )
        elapsed = (time.perf_counter() - t0) * 1000

        # Override breakdown.total with adjusted for display
        breakdown.total = adjusted
        return RoutingDecision(
            model=chosen,
            complexity=breakdown,
            candidates_considered=len(candidates),
            reason=reason,
            elapsed_ms=elapsed,
        )

    def record_usage(
        self,
        decision: RoutingDecision,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> UsageRecord:
        """Call after getting a response to track costs and savings."""
        m = decision.model
        cost = (
            prompt_tokens / 1_000_000 * m.cost_input_per_1m
            + completion_tokens / 1_000_000 * m.cost_output_per_1m
        )

        # Baseline: what would most expensive model have cost?
        if self._baseline and self._baseline in _BY_ID:
            bm = _BY_ID[self._baseline]
        else:
            bm = max(self._pool, key=lambda m: m.cost_input_per_1m)

        baseline_cost = (
            prompt_tokens / 1_000_000 * bm.cost_input_per_1m
            + completion_tokens / 1_000_000 * bm.cost_output_per_1m
        )

        rec = UsageRecord(
            model_id=m.id,
            provider=m.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            complexity_score=decision.complexity.total,
            cost_usd=cost,
        )

        self.stats.total_calls  # already incremented in route()
        self.stats.total_cost_usd += cost
        self.stats.total_tokens += prompt_tokens + completion_tokens
        self.stats._baseline_cost_usd += baseline_cost
        self.stats.cost_by_model[m.id] = self.stats.cost_by_model.get(m.id, 0.0) + cost

        return rec

    def route_batch(self, prompts: List[str]) -> List[RoutingDecision]:
        return [self.route(p) for p in prompts]

    def explain(self, prompt: str) -> str:
        """Human-readable explanation of routing decision."""
        d = self.route(prompt)
        lines = [
            f"Prompt complexity: {d.complexity.total:.0f}/100 ({d.complexity.tier})",
            f"Routed to: {d.model.id} [{d.model.tier}] @ ${d.model.cost_input_per_1m}/1M tokens",
            f"Reason: {d.reason}",
            "",
            "Signal breakdown:",
        ]
        for sig, val in sorted(d.complexity.signals.items(), key=lambda x: -abs(x[1])):
            bar = "+" * int(abs(val)) if val >= 0 else "-" * int(abs(val))
            lines.append(f"  {sig:<20} {val:+.1f}  {bar}")
        return "\n".join(lines)
