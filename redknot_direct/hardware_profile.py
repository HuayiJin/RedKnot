"""Hardware defaults for single-host EP4/EP8 and dual-host Ascend EP16 execution."""
from dataclasses import dataclass
from .device_backend import is_npu


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    architecture: tuple
    memory_gib: float
    expert_parallel_size: int
    front_chunk_tokens: int
    offload_l2_residuals: bool
    backend: str = "cuda"
    default_memory_fraction: float = 0.60
    default_stage_capacity: int = 65536
    bank_residency: str = "device"

    @classmethod
    def detect(cls, expert_parallel_size=None, front_chunk_tokens=None, offload=None, *, residency=None):
        import torch

        npu_mode = is_npu(torch)
        if not npu_mode and not torch.cuda.is_available():
            raise RuntimeError("The native execution path requires a CUDA or Ascend NPU device.")
        if npu_mode and hasattr(torch, "npu"):
            dev = torch.npu.current_device()
            props = torch.npu.get_device_properties(dev)
            dev_count = torch.npu.device_count()
        else:
            dev = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev)
            dev_count = torch.cuda.device_count()
        if expert_parallel_size is None:
            if torch.distributed.is_initialized():
                from deepinfer.model_executor.parallel_utils.parallel_state import PG

                expert_parallel_size = PG.expert_parallel_group().size()
            else:
                expert_parallel_size = dev_count
        if npu_mode or "ascend" in str(getattr(props, "name", "")).lower():
            arch = ("ascend", 950)
            backend = "ascend"
        else:
            arch = (props.major, props.minor)
            backend = "cuda"
        return cls.for_device(
            props.name,
            arch,
            props.total_memory,
            expert_parallel_size,
            front_chunk_tokens,
            offload,
            backend=backend,
            residency=residency,
        )

    @classmethod
    def for_device(
        cls,
        name,
        architecture,
        memory_bytes,
        ep,
        chunk=None,
        offload=None,
        *,
        backend=None,
        residency=None,
    ):
        is_ascend = (
            backend == "ascend"
            or (isinstance(architecture, tuple) and len(architecture) >= 1 and architecture[0] == "ascend")
            or (isinstance(name, str) and "ascend" in name.lower())
        )
        if residency is not None and residency not in ("host", "device"):
            raise ValueError(f"Unsupported bank residency {residency!r}; expected 'host' or 'device'.")
        if is_ascend:
            if ep not in (8, 16):
                raise ValueError("Ascend 950DT requires an EP8 (single-host) or EP16 (dual-host) allocation.")
            arch = architecture if (isinstance(architecture, tuple) and architecture[:1] == ("ascend",)) else ("ascend", 950)
            default_chunk = 8192 if ep == 8 else 16384
            size = default_chunk if chunk is None else chunk
            if size < 128 or size > 65536 or size % 128:
                raise ValueError("The front chunk must be page aligned and at most 65536 tokens.")
            default_offload = ep == 8
            default_mem_frac = 0.93 if ep == 8 else 0.85
            default_stage_cap = 16384 if ep == 8 else 65536
            default_residency = "host" if ep == 8 else "device"
            return cls(
                name=name,
                architecture=arch,
                memory_gib=memory_bytes / 2**30,
                expert_parallel_size=ep,
                front_chunk_tokens=size,
                offload_l2_residuals=default_offload if offload is None else offload,
                backend="ascend",
                default_memory_fraction=default_mem_frac,
                default_stage_capacity=max(default_stage_cap, size),
                bank_residency=default_residency if residency is None else residency,
            )

        if ep not in (4, 8):
            raise ValueError("Use an EP4 or EP8 allocation.")
        if architecture not in ((9, 0), (10, 3)):
            raise ValueError(f"Unsupported CUDA architecture {architecture}.")
        default = 65536 if architecture == (10, 3) else 32768
        size = default if chunk is None else chunk
        if size < 128 or size > 65536 or size % 128:
            raise ValueError("The front chunk must be page aligned and at most 65536 tokens.")
        return cls(
            name=name,
            architecture=architecture,
            memory_gib=memory_bytes / 2**30,
            expert_parallel_size=ep,
            front_chunk_tokens=size,
            offload_l2_residuals=architecture == (9, 0) if offload is None else offload,
            backend="cuda",
            default_memory_fraction=0.60,
            default_stage_capacity=max(65536, size),
            bank_residency="device" if residency is None else residency,
        )
