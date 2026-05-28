"""
Prompt complexity scorer — returns 0.0 (trivial) to 100.0 (expert).

Uses 12 heuristic signals. Zero external dependencies.
"""
from __future__ import annotations
import math
import re
from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Signal definitions
# ---------------------------------------------------------------------------

_CODE_BLOCK = re.compile(r"```[\w]*\n.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]+`")
_URL = re.compile(r"https?://\S+")
_NUMBER_EXPR = re.compile(r"\b\d+[\+\-\*\/\^]\d+|\b\d+\s*=\s*\d+")
_MULTI_STEP = re.compile(
    r"\b(step\s*\d|first[\s,]|second[\s,]|third[\s,]|finally[\s,]|"
    r"then\s+|next\s+|after\s+that|additionally|furthermore|"
    r"analyze\s+and|compare\s+and|explain\s+and)\b",
    re.IGNORECASE,
)
_REASONING = re.compile(
    r"\b(why|explain|analyze|analyse|reason|justify|evaluate|critique|"
    r"compare|contrast|tradeoff|trade-off|pros\s+and\s+cons|"
    r"what\s+if|hypothetical|debate|argument|implications?|"
    r"cause\s+and\s+effect|root\s+cause|design|architect|"
    r"prove|proof|derive|formal|correctness|rigorous|demonstrate|"
    r"verify|validate|theorem|lemma|corollary|axiom)\b",
    re.IGNORECASE,
)
_TECHNICAL_DEPTH = re.compile(
    r"\b(algorithm|complexity|O\(|runtime|asymptotic|recursive|dynamic\s+programming|"
    r"neural\s+network|transformer|gradient|backprop|embedding|fine.?tun|"
    r"distributed|concurren|parallelism|race\s+condition|deadlock|"
    r"mutex|semaphore|memory\s+leak|pointer|heap|stack\s+overflow|"
    r"sql\s+injection|xss|csrf|oauth|jwt|cryptograph|hash\s+collision|"
    r"microservice|kubernetes|docker|terraform|ci/cd|"
    r"regex|parser|lexer|AST|compiler|interpreter|"
    r"consensus|Byzantine|fault\s+tolerance|Raft|Paxos|PBFT|Spanner|CockroachDB|"
    r"NP.hard|NP.complete|reduction|3.SAT|P\s*[=≠!]=\s*NP|invariant|"
    r"eigenvalu|decomposition|backpropagation|autograd|sharding|replication|"
    r"linearizability|serializability|ACID|CAP\s+theorem|eventual\s+consistency)\b",
    re.IGNORECASE,
)
_CREATIVE = re.compile(
    r"\b(write\s+(a\s+)?(story|poem|essay|blog|script|novel|song|lyrics)|"
    r"create\s+(a\s+)?narrative|imagine|fiction|creative|brainstorm)\b",
    re.IGNORECASE,
)
_FACTUAL_LOOKUP = re.compile(
    r"^(what\s+is\s+the\s+(capital|population|president|currency)|"
    r"who\s+(is|was)\s+the\s+(president|ceo|founder)|"
    r"when\s+(was|did)|translate\s+.{1,50}\s+to\s+\w+|"
    r"spell\s+|define\s+\w+\s*$|synonym\s+for|antonym\s+of|"
    r"convert\s+\d+)",
    re.IGNORECASE,
)
_MATH = re.compile(
    r"\b(calculate|compute|solve|integral|derivative|matrix|vector|"
    r"eigenvalue|fourier|probability|statistics|proof|theorem|lemma|"
    r"equation|formula)\b",
    re.IGNORECASE,
)
_LONG_CONTEXT = re.compile(r"\b(summarize|summarise|review\s+this|read\s+this|based\s+on\s+the\s+(following|above|text|document))\b", re.IGNORECASE)


@dataclass
class ScoreBreakdown:
    total: float
    signals: dict[str, float] = field(default_factory=dict)

    @property
    def tier(self) -> str:
        if self.total < 20:
            return "trivial"
        if self.total < 45:
            return "simple"
        if self.total < 62:
            return "moderate"
        if self.total < 82:
            return "complex"
        return "expert"


def score(prompt: str) -> ScoreBreakdown:
    """
    Score a prompt's complexity from 0 to 100.

    Signals (additive, capped at 100):
      - Length           : 0–20 pts  (log scale)
      - Multi-step       : 0–15 pts
      - Reasoning depth  : 0–20 pts
      - Technical terms  : 0–20 pts
      - Code present     : 0–15 pts
      - Math/formal      : 0–12 pts
      - Creative writing : 0–10 pts
      - Factual lookup   : -15 pts  (penalty — these are cheap)
      - Question count   : 0–8 pts
      - Long context cue : 0–8 pts
    """
    signals: dict[str, float] = {}

    # 1. Length signal (log scale)
    words = prompt.split()
    length_score = min(20.0, math.log1p(len(words)) * 3.5)
    signals["length"] = round(length_score, 1)

    # 2. Multi-step
    ms_count = len(_MULTI_STEP.findall(prompt))
    signals["multi_step"] = min(15.0, ms_count * 5.0)

    # 3. Reasoning
    r_count = len(set(_REASONING.findall(prompt.lower())))
    signals["reasoning"] = min(20.0, r_count * 6.0)

    # 4. Technical depth
    t_count = len(_TECHNICAL_DEPTH.findall(prompt))
    signals["technical"] = min(25.0, t_count * 5.0)

    # 5. Code presence
    has_code_block = bool(_CODE_BLOCK.search(prompt))
    has_inline = len(_INLINE_CODE.findall(prompt))
    code_score = (12.0 if has_code_block else 0.0) + min(3.0, has_inline * 1.5)
    signals["code"] = min(15.0, code_score)

    # 6. Math/formal
    math_count = len(_MATH.findall(prompt))
    signals["math"] = min(12.0, math_count * 4.0)

    # 7. Creative writing
    signals["creative"] = 10.0 if _CREATIVE.search(prompt) else 0.0

    # 8. Factual lookup penalty
    signals["factual_penalty"] = -15.0 if _FACTUAL_LOOKUP.search(prompt.strip()) else 0.0

    # 9. Question count
    q_count = prompt.count("?")
    signals["questions"] = min(8.0, q_count * 2.0)

    # 10. Long context cue
    signals["long_context"] = 8.0 if _LONG_CONTEXT.search(prompt) else 0.0

    total = max(0.0, min(100.0, sum(signals.values())))
    return ScoreBreakdown(total=round(total, 1), signals=signals)
