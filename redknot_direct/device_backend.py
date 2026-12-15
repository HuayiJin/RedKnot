"""Accelerator backend abstraction across NVIDIA CUDA (SM90/SM10.3) and Huawei Ascend 950DT."""
import os
import sys


def _loaded_platform():
    deepinfer = sys.modules.get("deepinfer")
    return getattr(deepinfer, "PLATFORM", None) if deepinfer is not None else None


def is_npu(torch_module=None):
    """Detect Huawei Ascend NPU without eagerly importing torch when env already declares it."""
    if os.environ.get("DEEPINFER_ACCELERATOR", "").strip().lower() in ("ascend", "npu"):
        return True
    platform = _loaded_platform()
    if platform is not None:
        return bool(getattr(platform, "is_npu", False))
    if torch_module is None:
        torch_module = sys.modules.get("torch")
    if torch_module is None:
        return False
    npu_mod = getattr(torch_module, "npu", None)
    if npu_mod is not None:
        try:
            if npu_mod.is_available():
                return True
        except Exception:
            pass
    try:
        if torch_module.cuda.is_available():
            props = torch_module.cuda.get_device_properties(torch_module.cuda.current_device())
            if "ascend" in str(getattr(props, "name", "")).lower():
                return True
    except Exception:
        pass
    return False


def device_kind(torch_module=None):
    return "ascend" if is_npu(torch_module) else "cuda"


def is_device_tensor(value):
    return bool(getattr(value, "is_npu", False) or getattr(value, "is_cuda", False))


def device_capability(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module):
        return None
    if not torch_module.cuda.is_available():
        return None
    return torch_module.cuda.get_device_capability()


def fp8_sf_dtype(torch_module=None):
    """Return packed UE8M0 scale-factor dtype (int32 on CUDA, int16 on Ascend)."""
    if torch_module is None:
        import torch as torch_module
    platform = _loaded_platform()
    if platform is not None and getattr(platform, "fp8_sf_type", None) is not None:
        return platform.fp8_sf_type
    try:
        from deepinfer import PLATFORM

        if getattr(PLATFORM, "fp8_sf_type", None) is not None:
            return PLATFORM.fp8_sf_type
    except Exception:
        pass
    return torch_module.int16 if is_npu(torch_module) else torch_module.int32


def sf_column_stride(num_tokens, sf_dtype, *, is_gpu=None, align_bytes=None):
    """Compute column stride (in sf_dtype elements) for logical [tokens, packed_channels] SF tensor."""
    elem_size = sf_dtype.itemsize
    if is_gpu is None:
        is_gpu = not is_npu()
    if align_bytes is None:
        if is_gpu:
            align_bytes = 16
        else:
            raw = os.environ.get("REDKNOT_NPU_SF_ALIGN_BYTES", "8").strip()
            align_bytes = int(raw) if raw else 0
    if num_tokens == 0:
        min_bytes = align_bytes if align_bytes > 0 else 16
        return max(1, (min_bytes + elem_size - 1) // elem_size)
    if align_bytes <= 0:
        return num_tokens
    align_elems = max(1, (align_bytes + elem_size - 1) // elem_size)
    return ((num_tokens + align_elems - 1) // align_elems) * align_elems


def set_visible_devices(local_rank, cp_size, device_count, *, accelerator=None):
    """Set device visibility env vars BEFORE importing torch/deepinfer (required by Ascend ACL)."""
    device_offset = int(os.environ.get("DEVICE_OFFSET", "0"))
    local_engine_rank = (local_rank * cp_size) % device_count // cp_size
    devices = ",".join(
        str(device_offset + i) for i in range(local_engine_rank * cp_size, (local_engine_rank + 1) * cp_size)
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = devices
    kind = (accelerator or os.environ.get("DEEPINFER_ACCELERATOR", "")).strip().lower()
    if kind in ("ascend", "npu") or os.path.exists("/dev/davinci_manager"):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices
        os.environ.setdefault("TASK_QUEUE_ENABLE", "0")
        alloc_conf = os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        if "pinned_mem_register:True" not in alloc_conf:
            os.environ["PYTORCH_NPU_ALLOC_CONF"] = f"{alloc_conf},pinned_mem_register:True".lstrip(",")
    return devices


def resolve_fused_transform(module=None):
    """Resolve fused norm/RoPE/cast/store op across DeepInfer revisions.

    DeepInfer@38da790616 (950DT P256 image) exports `fused_norm_rope_cast_store_kvcache`,
    while newer branches export `fused_norm_rope_hadamard_cast_store_kvcache` with
    compatible leading arguments. Setting `REDKNOT_FUSED_TRANSFORM_REF=1` forces the
    reference implementation for functional diagnostics.
    """
    if module is None:
        from deepinfer.model_executor.layers.tilelang_ops import fused_transform as module
    if os.environ.get("REDKNOT_FUSED_TRANSFORM_REF", "0") == "1":
        for name in ("fused_norm_rope_hadamard_cast_store_kvcache_ref", "fused_norm_rope_cast_store_kvcache_ref"):
            fn = getattr(module, name, None)
            if fn is not None:
                return fn
    for name in ("fused_norm_rope_hadamard_cast_store_kvcache", "fused_norm_rope_cast_store_kvcache"):
        fn = getattr(module, name, None)
        if fn is not None:
            return fn
    raise ImportError(
        "Installed deepinfer.model_executor.layers.tilelang_ops.fused_transform exports neither "
        "fused_norm_rope_hadamard_cast_store_kvcache nor fused_norm_rope_cast_store_kvcache."
    )


def debug_device_asserts_enabled(torch_module=None):
    """Control device-side assertions (disabled by default on NPU to avoid CPU-fallback syncs)."""
    raw = os.environ.get("REDKNOT_DEBUG_DEVICE_ASSERTS")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return not is_npu(torch_module)


def assert_device_true(condition, message, *, torch_module=None, enabled=None):
    """Verify a boolean device tensor is all-true without unintended NPU CPU-fallback syncs."""
    if torch_module is None:
        import torch as torch_module
    on_device = is_device_tensor(condition)
    if enabled is None:
        enabled = debug_device_asserts_enabled(torch_module) if on_device else True
    if not enabled:
        return
    if is_npu(torch_module) or not on_device:
        if not bool(condition.all().item()):
            raise RuntimeError(message)
        return
    torch_module._assert_async(condition.all(), message)


def new_event(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    return torch_module.cuda.Event()


def current_stream(device=None, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    return torch_module.cuda.current_stream(device)


def synchronize(torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        torch_module.npu.synchronize()
    elif torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def mem_get_info(device=None, torch_module=None):
    if torch_module is None:
        import torch as torch_module
    if is_npu(torch_module) and hasattr(torch_module, "npu"):
        idx = torch_module.npu.current_device() if device is None else device
        return torch_module.npu.mem_get_info(idx)
    idx = torch_module.cuda.current_device() if device is None else device
    return torch_module.cuda.mem_get_info(idx)


_UNIT_WEIGHT_CACHE = {}


def norm_weight_or_ones(weight, dim, dtype, device, *, torch_module=None):
    """Return `weight` or a cached unit vector when `weight is None` (DeepInfer@38da790616 compat)."""
    if weight is not None:
        return weight
    if torch_module is None:
        import torch as torch_module
    key = (str(device), dtype, int(dim))
    cached = _UNIT_WEIGHT_CACHE.get(key)
    if cached is None:
        cached = torch_module.ones(dim, dtype=dtype, device=device)
        _UNIT_WEIGHT_CACHE[key] = cached
    return cached
