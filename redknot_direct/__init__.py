"""Zero-shell direct-stage non-prefix KV reuse for DeepSeek-V4.1-Flash (CUDA & Ascend 950DT)."""
from .hardware_profile import HardwareProfile
from .policy_router import RouteDecision, amdahl_e2e_speedup, decide_route
from .selector import (
    DEFAULT_BENCH_KEEP_PCTS,
    DEFAULT_KEEP_PCT,
    FULL_LABEL,
    STAGE_LAYERS,
    VALID_STAGE_LAYERS,
    Document,
    KeepPctSpec,
    Selector,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
    parse_stage_layers,
)

__all__ = [
    "DEFAULT_BENCH_KEEP_PCTS",
    "DEFAULT_KEEP_PCT",
    "FULL_LABEL",
    "STAGE_LAYERS",
    "VALID_STAGE_LAYERS",
    "BankStore",
    "BoundBank",
    "DirectPrefill",
    "Document",
    "HOST_POOL",
    "HardwareProfile",
    "HostTransferPool",
    "KeepPctSpec",
    "PinnedHostPool",
    "RouteDecision",
    "Selector",
    "amdahl_e2e_speedup",
    "decide_route",
    "document_capture",
    "keep_pct_tag",
    "parse_keep_pct",
    "parse_keep_pct_list",
    "parse_stage_layers",
]


def __getattr__(name):
    if name in ("BankStore", "BoundBank", "document_capture"):
        from . import bank_store

        return getattr(bank_store, name)
    if name in ("DirectPrefill", "HOST_POOL", "HostTransferPool", "PinnedHostPool"):
        from . import direct_prefill

        return getattr(direct_prefill, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
