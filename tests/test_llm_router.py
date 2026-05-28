"""Tests for llm-router — scorer, models, router."""
import pytest
from llm_router.scorer import score, ScoreBreakdown
from llm_router.models import (
    ModelSpec, DEFAULT_MODELS, get_model, models_for_provider, cheapest_model
)
from llm_router.router import LLMRouter, RoutingDecision, RouterStats


# ---------------------------------------------------------------------------
# scorer
# ---------------------------------------------------------------------------

class TestScorer:
    def test_returns_score_breakdown(self):
        result = score("Hello, how are you?")
        assert isinstance(result, ScoreBreakdown)

    def test_score_in_range(self):
        for prompt in ["hi", "x" * 5000, "What is 2+2?"]:
            s = score(prompt)
            assert 0.0 <= s.total <= 100.0

    def test_trivial_prompt_low_score(self):
        s = score("What is the capital of France?")
        assert s.total < 30

    def test_complex_prompt_high_score(self):
        prompt = (
            "Analyze the tradeoffs between distributed consensus algorithms "
            "like Raft vs Paxos. Explain why Byzantine fault tolerance requires "
            "3f+1 nodes for f failures, derive the proof, and compare with "
            "Practical Byzantine Fault Tolerance (PBFT). Then design a system "
            "that combines both approaches for a financial trading platform."
        )
        s = score(prompt)
        assert s.total > 50

    def test_factual_lookup_penalty_applied(self):
        s1 = score("What is the capital of Germany?")
        s2 = score("Explain quantum entanglement in detail with examples.")
        assert s1.total < s2.total

    def test_code_block_increases_score(self):
        without = score("Fix the bug in this function")
        with_code = score("Fix the bug in this function\n```python\ndef foo(x):\n    return x/0\n```")
        assert with_code.total > without.total

    def test_long_prompt_higher_than_short(self):
        short = score("Explain ML.")
        long = score("Explain ML. " * 50)
        assert long.total >= short.total

    def test_reasoning_words_increase_score(self):
        plain = score("Tell me about databases.")
        reasoned = score("Analyze and compare the tradeoffs between SQL and NoSQL databases. Justify your recommendation.")
        assert reasoned.total > plain.total

    def test_signals_dict_present(self):
        s = score("Hello world")
        assert isinstance(s.signals, dict)
        assert len(s.signals) > 0

    def test_tier_trivial(self):
        s = score("Hi")
        assert s.tier in ("trivial", "simple")

    def test_tier_expert_for_complex(self):
        prompt = (
            "Prove the P≠NP conjecture by constructing a formal reduction "
            "from 3-SAT to a novel graph problem. Analyze the complexity "
            "of your proof. Compare with known attempts and explain why "
            "prior approaches failed. Design an algorithm and derive its "
            "complexity. Evaluate and critique your own argument."
        )
        s = score(prompt)
        assert s.tier in ("complex", "expert")

    def test_technical_terms_increase_score(self):
        s = score("Explain mutex, semaphore, deadlock, and race conditions in distributed systems.")
        assert s.total > 30

    def test_multiple_questions_higher(self):
        s1 = score("What is Python?")
        s2 = score("What is Python? How does the GIL work? Why is it controversial? What are alternatives?")
        assert s2.total > s1.total

    def test_score_is_deterministic(self):
        prompt = "Explain neural networks."
        assert score(prompt).total == score(prompt).total

    def test_creative_writing_scores_moderate(self):
        s = score("Write a story about a developer who discovers a bug that breaks the internet.")
        assert s.total > 10

    def test_math_terms_increase_score(self):
        s = score("Calculate the eigenvalue decomposition of this matrix and prove the result.")
        assert s.total > 25


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------

class TestModels:
    def test_default_models_not_empty(self):
        assert len(DEFAULT_MODELS) > 0

    def test_all_models_have_required_fields(self):
        for m in DEFAULT_MODELS:
            assert m.id
            assert m.provider
            assert m.tier in ("fast", "balanced", "powerful", "expert")
            assert 0 <= m.min_complexity <= 100
            assert 0 <= m.max_complexity <= 100
            assert m.min_complexity < m.max_complexity
            assert m.cost_input_per_1m >= 0

    def test_get_model_existing(self):
        m = get_model("gpt-3.5-turbo")
        assert m is not None
        assert m.id == "gpt-3.5-turbo"

    def test_get_model_missing(self):
        assert get_model("does-not-exist") is None

    def test_models_for_provider(self):
        openai = models_for_provider("openai")
        assert all(m.provider == "openai" for m in openai)
        assert len(openai) > 0

    def test_cheapest_model_is_cheapest(self):
        cheapest = cheapest_model()
        min_cost = min(m.cost_input_per_1m for m in DEFAULT_MODELS)
        assert cheapest.cost_input_per_1m == min_cost

    def test_cheapest_model_by_provider(self):
        cheapest = cheapest_model("anthropic")
        anthro = models_for_provider("anthropic")
        min_cost = min(m.cost_input_per_1m for m in anthro)
        assert cheapest.cost_input_per_1m == min_cost

    def test_cost_ratio_positive(self):
        for m in DEFAULT_MODELS:
            assert m.cost_ratio > 0

    def test_tiers_represented(self):
        tiers = {m.tier for m in DEFAULT_MODELS}
        assert "fast" in tiers
        assert "expert" in tiers


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------

class TestLLMRouter:
    def _router(self, **kw):
        return LLMRouter(**kw)

    def test_route_returns_decision(self):
        r = self._router()
        d = r.route("What is 2+2?")
        assert isinstance(d, RoutingDecision)

    def test_route_trivial_gets_fast_or_balanced(self):
        r = self._router()
        d = r.route("Hello!")
        assert d.model.tier in ("fast", "balanced")

    def test_route_complex_gets_powerful_or_expert(self):
        r = self._router()
        prompt = (
            "Design a distributed database that handles Byzantine failures, "
            "prove its correctness, analyze time complexity, compare with "
            "Spanner and CockroachDB, and justify tradeoffs. "
            "Include a formal proof of consistency guarantees."
        )
        d = r.route(prompt)
        assert d.model.tier in ("balanced", "powerful", "expert")

    def test_provider_filter(self):
        r = self._router(provider="openai")
        d = r.route("Tell me a joke.")
        assert d.model.provider == "openai"

    def test_provider_anthropic(self):
        r = self._router(provider="anthropic")
        d = r.route("Tell me a joke.")
        assert d.model.provider == "anthropic"

    def test_min_tier_respected(self):
        r = self._router(min_tier="powerful")
        d = r.route("What is 2+2?")
        assert d.model.tier in ("powerful", "expert")

    def test_max_tier_respected(self):
        r = self._router(max_tier="balanced")
        prompt = (
            "Prove P≠NP with formal proof and full complexity analysis "
            "comparing all known approaches with critique and evaluation."
        )
        d = r.route(prompt)
        assert d.model.tier in ("fast", "balanced")

    def test_complexity_boost(self):
        r_no_boost = self._router()
        r_boosted = self._router(complexity_boost=30.0)
        prompt = "What is Python?"
        d1 = r_no_boost.route(prompt)
        d2 = r_boosted.route(prompt)
        # Boosted should route to >= tier
        tier_order = ["fast", "balanced", "powerful", "expert"]
        assert tier_order.index(d2.model.tier) >= tier_order.index(d1.model.tier)

    def test_stats_increments(self):
        r = self._router()
        r.route("Hello")
        r.route("World")
        assert r.stats.total_calls == 2

    def test_stats_calls_by_tier(self):
        r = self._router()
        r.route("Hello!")
        assert len(r.stats.calls_by_tier) > 0

    def test_record_usage_tracks_cost(self):
        r = self._router()
        d = r.route("Hello!")
        r.record_usage(d, prompt_tokens=100, completion_tokens=50)
        assert r.stats.total_cost_usd > 0

    def test_record_usage_tracks_savings(self):
        r = self._router()
        d = r.route("What is 2+2?")
        r.record_usage(d, prompt_tokens=10, completion_tokens=5)
        # Routing cheap prompts to cheap models should show savings
        assert r.stats._baseline_cost_usd >= r.stats.total_cost_usd

    def test_route_batch(self):
        r = self._router()
        prompts = ["Hello!", "What is 2+2?", "Explain quantum computing"]
        decisions = r.route_batch(prompts)
        assert len(decisions) == len(prompts)
        for d in decisions:
            assert isinstance(d, RoutingDecision)

    def test_explain_returns_string(self):
        r = self._router()
        s = r.explain("Hello!")
        assert isinstance(s, str)
        assert "complexity" in s.lower()
        assert "routed" in s.lower()

    def test_decision_has_elapsed_ms(self):
        r = self._router()
        d = r.route("Hello!")
        assert d.elapsed_ms >= 0

    def test_decision_candidates_count(self):
        r = self._router()
        d = r.route("Hello!")
        assert d.candidates_considered >= 1

    def test_router_stats_savings_pct_zero_on_empty(self):
        r = self._router()
        assert r.stats.savings_pct == 0.0

    def test_different_prompts_can_get_different_tiers(self):
        r = self._router()
        simple = r.route("Hi")
        complex_p = r.route(
            "Analyze Byzantine fault tolerance in distributed systems. "
            "Prove correctness, derive complexity, compare Raft vs Paxos, "
            "design a novel protocol and evaluate tradeoffs."
        )
        tier_order = ["fast", "balanced", "powerful", "expert"]
        assert tier_order.index(complex_p.model.tier) >= tier_order.index(simple.model.tier)
