# llm-router

**Intelligent LLM routing — score prompt complexity and send to the cheapest capable model.**

Stop paying GPT-4 prices for "what's the capital of France?" questions.

```
pip install llm-router
```

[![CI](https://github.com/bhupendra05/llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/bhupendra05/llm-router/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## The Problem

You have a mix of prompts hitting your LLM API:

- "What time is it in Tokyo?" → $0.0001 with GPT-3.5
- "Prove the correctness of this distributed consensus algorithm" → needs GPT-4o

Routing **everything to the powerful model** wastes 90%+ of your budget. This library fixes that.

---

## How It Works

1. **Score** the prompt complexity (0–100) using 10 heuristic signals (no API call)
2. **Match** the score to a tier: `fast → balanced → powerful → expert`
3. **Return** the cheapest model in that tier

Zero external dependencies for the core scorer. Pure regex + math.

```python
from llm_router import LLMRouter

router = LLMRouter()
decision = router.route("What is 2+2?")
# → gpt-3.5-turbo  (score: 12, tier: trivial)

decision = router.route("Design a Byzantine fault-tolerant consensus protocol and prove its correctness")
# → gpt-4o  (score: 87, tier: expert)
```

---

## Installation

```bash
pip install llm-router

# With OpenAI support
pip install "llm-router[openai]"

# With Anthropic support
pip install "llm-router[anthropic]"
```

---

## Usage

### Python API

```python
from llm_router import LLMRouter

router = LLMRouter(
    provider="openai",      # restrict to one provider (optional)
    min_tier="balanced",    # never use cheap models (optional)
    complexity_boost=10.0,  # be more conservative (optional)
)

# Route a single prompt
decision = router.route("Explain neural networks.")
print(decision.model.id)        # e.g. gpt-4o-mini
print(decision.complexity.total) # e.g. 38.5
print(decision.complexity.tier)  # e.g. "simple"

# Batch routing
prompts = ["Hello!", "Explain quantum entanglement.", "Write a Paxos implementation"]
decisions = router.route_batch(prompts)

# Human-readable explanation
print(router.explain("Analyze Byzantine fault tolerance"))

# Track costs and savings
router.record_usage(decision, prompt_tokens=150, completion_tokens=80)
print(f"Saved {router.stats.savings_pct:.1f}% vs always using the powerful model")
```

### Drop-in OpenAI proxy

```python
from llm_router.proxy import RoutedOpenAI

client = RoutedOpenAI()  # wraps openai.OpenAI()

response = client.chat.completions.create(
    model="auto",   # ← magic: auto-routes based on complexity
    messages=[{"role": "user", "content": "What is the capital of France?"}]
)
# Internally used gpt-3.5-turbo — you paid 10x less
```

### Drop-in Anthropic proxy

```python
from llm_router.proxy import RoutedAnthropic

client = RoutedAnthropic()

response = client.messages.create(
    model="auto",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Prove the halting problem is undecidable."}]
)
# Routed to claude-3-5-sonnet — matched to the complexity
```

---

## CLI

```bash
# Score a prompt
llm-router score "Explain Byzantine fault tolerance"
# Complexity score: 72/100  (complex)

# Score with full signal breakdown
llm-router score "Analyze the CAP theorem tradeoffs" --json

# Route a prompt and see which model wins
llm-router route "What is the capital of France?"
# [trivial | score: 5] → gpt-3.5-turbo ($0.50/1M)

# Batch route from a file (one prompt per line)
llm-router batch prompts.txt

# List all registered models
llm-router models
llm-router models --provider openai --tier expert
```

---

## Complexity Scoring

The scorer uses **10 signals** (no LLM call, ~0.1ms):

| Signal | Points | What it detects |
|--------|--------|-----------------|
| Length | 0–20 | Word count (log scale) |
| Reasoning depth | 0–20 | analyze, compare, prove, derive, justify… |
| Technical terms | 0–25 | Raft, ACID, Byzantine, NP-hard, mutex… |
| Multi-step | 0–15 | "first… then… finally…" patterns |
| Code | 0–15 | Code blocks and inline code |
| Math/formal | 0–12 | integral, eigenvalue, theorem, proof… |
| Creative writing | 0–10 | "write a story/poem/essay" |
| Questions | 0–8 | Number of `?` characters |
| Long context | 0–8 | "summarize this / based on the following" |
| Factual lookup | −15 | "what is the capital of…" (cheap penalty) |

**Tiers:**

| Score | Tier | Example models |
|-------|------|----------------|
| 0–19 | trivial | gpt-3.5-turbo, gemini-flash, llama-3-8b |
| 20–44 | simple | gpt-4o-mini, claude-haiku |
| 45–61 | moderate | gpt-4o-mini, gemini-pro |
| 62–81 | complex | gpt-4o, claude-3-5-sonnet |
| 82–100 | expert | gpt-4o, claude-opus, o1-preview |

---

## Supported Models (built-in)

| Model | Provider | Tier | Input $/1M |
|-------|----------|------|------------|
| gpt-3.5-turbo | openai | fast | $0.50 |
| gpt-4o-mini | openai | balanced | $0.15 |
| gpt-4o | openai | powerful | $2.50 |
| o1-preview | openai | expert | $15.00 |
| claude-haiku-3-5 | anthropic | fast | $0.80 |
| claude-3-5-sonnet | anthropic | powerful | $3.00 |
| claude-opus-4 | anthropic | expert | $15.00 |
| gemini-1.5-flash | google | fast | $0.075 |
| gemini-1.5-pro | google | powerful | $1.25 |
| llama-3-8b | groq | fast | $0.05 |
| llama-3-70b | groq | powerful | $0.59 |

Add custom models:

```python
from llm_router.models import ModelSpec
from llm_router import LLMRouter

my_model = ModelSpec(
    id="my-fine-tune",
    provider="custom",
    tier="balanced",
    min_complexity=20, max_complexity=65,
    cost_input_per_1m=0.10, cost_output_per_1m=0.20,
    context_window=16000,
)
router = LLMRouter(extra_models=[my_model])
```

---

## Cost Savings Example

```python
router = LLMRouter(provider="openai")

# Simulate 1000 mixed prompts
prompts = [
    "What time is it?" * 400,           # trivial
    "Explain async/await in Python" * 400, # simple
    "Design a distributed rate limiter" * 200, # complex
]

for p in prompts:
    d = router.route(p)
    router.record_usage(d, prompt_tokens=50, completion_tokens=100)

print(f"Total cost: ${router.stats.total_cost_usd:.4f}")
print(f"Savings vs GPT-4o: {router.stats.savings_pct:.1f}%")
# → Savings vs GPT-4o: 73.2%
```

---

## License

MIT
