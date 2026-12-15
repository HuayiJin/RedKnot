"""Workload-aware 4-way production routing guardrails and Amdahl E2E modeling.

Implements the sealed routing boundaries from RedKnot-P blueprint v5.0:
  1. Prefix-First: route to native Prefix Caching when leading prefix hit >= 35%.
  2. Exhaustive global aggregation or low-prefill-share tool loops: route to Full.
  3. Long-Thinking / >=3-hop CoT: route to Full + Early-Close (never stack sparse P2).
  4. Non-prefix Direct QA / localized RAG / code localization: route to RedKnot-P2.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from .selector import DEFAULT_SPAN_WINDOW, HEAD128_THRESHOLD, SPAN_THRESHOLD

PREFIX_HIT_THRESHOLD = 0.35
LOW_PREFILL_SHARE_THRESHOLD = 0.25
TIER_KEEP_PCT = {
    "fast": "9+3",
    "balanced": "12+4",
    "high": "12+4+4",
}
EXHAUSTIVE_TASKS = frozenset({"exhaustive_aggregation", "passage_count", "low_prefill_tool_loop"})


@dataclass(frozen=True)
class RouteDecision:
    route: str
    keep_pct: str | None
    span_window: tuple | None
    online_head: int | None
    reason: str


def decide_route(
    prompt_tokens,
    *,
    prefix_hit_ratio=0.0,
    task_kind="direct_qa",
    thinking_enabled=False,
    expected_hops=1,
    prefill_share=None,
    quality_tier="fast",
    preset=None,
):
    """Select the production execution path for one request."""
    if prompt_tokens < 1:
        raise ValueError("prompt_tokens must be positive.")
    if not 0.0 <= prefix_hit_ratio <= 1.0:
        raise ValueError("prefix_hit_ratio must be in [0, 1].")
    if quality_tier not in TIER_KEEP_PCT:
        raise ValueError(f"Unsupported quality_tier {quality_tier!r}; expected one of {sorted(TIER_KEEP_PCT)}.")

    if prefix_hit_ratio >= PREFIX_HIT_THRESHOLD:
        return RouteDecision("prefix_cache", None, None, None, "leading_prefix_hit_ge_35pct")
    if task_kind in EXHAUSTIVE_TASKS:
        return RouteDecision("full", None, None, None, f"prohibited_task:{task_kind}")
    if prefill_share is not None and prefill_share < LOW_PREFILL_SHARE_THRESHOLD:
        return RouteDecision("full", None, None, None, "low_prefill_share")
    if thinking_enabled or expected_hops >= 3:
        return RouteDecision("full_early_close", None, None, None, "thinking_or_multi_hop_cot")

    if preset == "code":
        window = (2, 6)
    else:
        window = DEFAULT_SPAN_WINDOW if prompt_tokens >= SPAN_THRESHOLD else (0, 0)
    head = 128 if prompt_tokens >= HEAD128_THRESHOLD else 64
    return RouteDecision(
        "redknot_p2",
        TIER_KEEP_PCT[quality_tier],
        window,
        head,
        f"non_prefix_high_prefill:{quality_tier}",
    )


def amdahl_e2e_speedup(prefill_share, ttft_speedup):
    """Return theoretical end-to-end speedup S_E2E(f, s) = 1 / ((1 - f) + f / s)."""
    if not (0.0 <= prefill_share <= 1.0) or not math.isfinite(prefill_share):
        raise ValueError("prefill_share must be finite and in [0, 1].")
    if not (ttft_speedup > 0.0) or not math.isfinite(ttft_speedup):
        raise ValueError("ttft_speedup must be finite and positive.")
    return 1.0 / ((1.0 - prefill_share) + prefill_share / ttft_speedup)
