"""
Drop-in proxy clients for OpenAI and Anthropic SDKs.

Usage (OpenAI):
    from llm_router.proxy import RoutedOpenAI
    client = RoutedOpenAI(api_key="...", provider="openai")
    resp = client.chat.completions.create(messages=[...], model="auto")
    # model="auto" → router picks; model="gpt-4o" → used as-is

Usage (Anthropic):
    from llm_router.proxy import RoutedAnthropic
    client = RoutedAnthropic(api_key="...", provider="anthropic")
    resp = client.messages.create(messages=[...], model="auto", max_tokens=1024)
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

from .router import LLMRouter


class _RoutedCompletions:
    def __init__(self, router: LLMRouter, openai_client) -> None:
        self._router = router
        self._client = openai_client

    def create(self, messages: List[Dict], model: str = "auto", **kwargs) -> Any:
        if model == "auto":
            # Extract text from messages for scoring
            text = " ".join(
                m.get("content", "") if isinstance(m.get("content"), str)
                else " ".join(c.get("text", "") for c in m.get("content", []) if isinstance(c, dict))
                for m in messages
            )
            decision = self._router.route(text)
            model = decision.model.id
            kwargs["_routing_decision"] = decision

        decision = kwargs.pop("_routing_decision", None)
        resp = self._client.chat.completions.create(
            messages=messages, model=model, **kwargs
        )

        if decision and hasattr(resp, "usage") and resp.usage:
            self._router.record_usage(
                decision,
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
            )
        return resp


class _RoutedChat:
    def __init__(self, router: LLMRouter, client) -> None:
        self.completions = _RoutedCompletions(router, client)


class RoutedOpenAI:
    """
    Wraps openai.OpenAI and auto-routes when model='auto'.

    Requires: pip install openai
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: str = "openai",
        router: Optional[LLMRouter] = None,
        **openai_kwargs,
    ) -> None:
        try:
            import openai
            self._client = openai.OpenAI(api_key=api_key, **openai_kwargs)
        except ImportError:
            raise ImportError("pip install openai")

        self._router = router or LLMRouter(provider=provider)
        self.chat = _RoutedChat(self._router, self._client)

    @property
    def stats(self):
        return self._router.stats


class _RoutedAnthropicMessages:
    def __init__(self, router: LLMRouter, client) -> None:
        self._router = router
        self._client = client

    def create(self, messages: List[Dict], model: str = "auto",
                max_tokens: int = 1024, **kwargs) -> Any:
        if model == "auto":
            text = " ".join(
                m.get("content", "") if isinstance(m.get("content"), str)
                else " ".join(c.get("text", "") for c in m.get("content", []) if isinstance(c, dict))
                for m in messages
            )
            decision = self._router.route(text)
            model = decision.model.id
        else:
            decision = None

        resp = self._client.messages.create(
            messages=messages, model=model, max_tokens=max_tokens, **kwargs
        )

        if decision and hasattr(resp, "usage") and resp.usage:
            self._router.record_usage(
                decision,
                prompt_tokens=resp.usage.input_tokens,
                completion_tokens=resp.usage.output_tokens,
            )
        return resp


class RoutedAnthropic:
    """
    Wraps anthropic.Anthropic and auto-routes when model='auto'.

    Requires: pip install anthropic
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        provider: str = "anthropic",
        router: Optional[LLMRouter] = None,
        **anthropic_kwargs,
    ) -> None:
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key, **anthropic_kwargs)
        except ImportError:
            raise ImportError("pip install anthropic")

        self._router = router or LLMRouter(provider=provider)
        self.messages = _RoutedAnthropicMessages(self._router, self._client)

    @property
    def stats(self):
        return self._router.stats
