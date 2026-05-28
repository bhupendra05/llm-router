"""CLI for llm-router."""
from __future__ import annotations
import json
import sys
import click
from .scorer import score
from .router import LLMRouter
from .models import DEFAULT_MODELS


@click.group()
def cli():
    """llm-router — intelligent LLM routing based on prompt complexity."""


@cli.command("score")
@click.argument("prompt", required=False)
@click.option("--json", "as_json", is_flag=True)
def score_cmd(prompt, as_json):
    """Score a prompt's complexity (0–100). Reads stdin if no PROMPT given."""
    if not prompt:
        prompt = sys.stdin.read().strip()
    result = score(prompt)
    if as_json:
        click.echo(json.dumps({"score": result.total, "tier": result.tier,
                               "signals": result.signals}, indent=2))
    else:
        click.echo(f"\nComplexity score: {result.total:.0f}/100  ({result.tier})\n")
        click.echo("Signals:")
        for sig, val in sorted(result.signals.items(), key=lambda x: -abs(x[1])):
            bar = ("+" * int(abs(val)) if val >= 0 else "-" * int(abs(val)))
            click.echo(f"  {sig:<22} {val:+6.1f}  {bar}")
        click.echo()


@cli.command("route")
@click.argument("prompt", required=False)
@click.option("--provider", default=None, help="Restrict to provider (openai/anthropic/google/groq)")
@click.option("--min-tier", default="fast", help="Minimum tier (fast/balanced/powerful/expert)")
@click.option("--boost", default=0.0, help="Add N to complexity score (more conservative routing)")
@click.option("--json", "as_json", is_flag=True)
def route_cmd(prompt, provider, min_tier, boost, as_json):
    """Route a prompt and show which model would be selected."""
    if not prompt:
        prompt = sys.stdin.read().strip()
    router = LLMRouter(provider=provider, min_tier=min_tier, complexity_boost=boost)
    click.echo(router.explain(prompt))


@cli.command("models")
@click.option("--provider", default=None)
@click.option("--tier", default=None)
def models_cmd(provider, tier):
    """List all registered models."""
    pool = DEFAULT_MODELS
    if provider:
        pool = [m for m in pool if m.provider == provider]
    if tier:
        pool = [m for m in pool if m.tier == tier]

    click.echo(f"\n{'MODEL':<30} {'PROVIDER':<12} {'TIER':<12} {'COMPLEXITY':<18} {'INPUT $/1M':<12} CONTEXT")
    click.echo("-" * 100)
    for m in sorted(pool, key=lambda x: (x.provider, x.cost_input_per_1m)):
        rng = f"{m.min_complexity:.0f}–{m.max_complexity:.0f}"
        ctx = f"{m.context_window // 1000}K"
        click.echo(f"{m.id:<30} {m.provider:<12} {m.tier:<12} {rng:<18} ${m.cost_input_per_1m:<11.3f} {ctx}")
    click.echo()


@cli.command("batch")
@click.argument("file", type=click.Path(exists=True))
@click.option("--provider", default=None)
@click.option("--json", "as_json", is_flag=True)
def batch_cmd(file, provider, as_json):
    """Route every line in FILE (one prompt per line). Show cost breakdown."""
    router = LLMRouter(provider=provider)
    with open(file) as f:
        prompts = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    decisions = router.route_batch(prompts)

    if as_json:
        click.echo(json.dumps([
            {"prompt": p[:60], "model": d.model.id, "tier": d.model.tier,
             "complexity": d.complexity.total}
            for p, d in zip(prompts, decisions)
        ], indent=2))
        return

    click.echo(f"\n{'#':<4} {'SCORE':<8} {'TIER':<12} {'MODEL':<30} PROMPT")
    click.echo("-" * 90)
    for i, (p, d) in enumerate(zip(prompts, decisions), 1):
        preview = p[:40] + "..." if len(p) > 40 else p
        click.echo(f"{i:<4} {d.complexity.total:<8.0f} {d.model.tier:<12} {d.model.id:<30} {preview}")

    # Summary
    tiers = {}
    for d in decisions:
        tiers[d.model.tier] = tiers.get(d.model.tier, 0) + 1
    click.echo(f"\nTotal: {len(decisions)} prompts")
    for tier, count in sorted(tiers.items()):
        click.echo(f"  {tier}: {count} ({count/len(decisions)*100:.0f}%)")
    click.echo()


def main():
    cli()


if __name__ == "__main__":
    main()
