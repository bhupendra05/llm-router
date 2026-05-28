"""llm-router — intelligent LLM routing based on prompt complexity."""
from .scorer import score, ScoreBreakdown
from .models import ModelSpec, DEFAULT_MODELS, get_model
from .router import LLMRouter, RoutingDecision, RouterStats, UsageRecord
from .proxy import RoutedOpenAI, RoutedAnthropic

__all__ = [
    "score", "ScoreBreakdown",
    "ModelSpec", "DEFAULT_MODELS", "get_model",
    "LLMRouter", "RoutingDecision", "RouterStats", "UsageRecord",
    "RoutedOpenAI", "RoutedAnthropic",
]
__version__ = "0.1.0"
