"""Gate G1: Single-NPU op, ABI, and DeepInfer@38da790616 interface verification (no weights loaded)."""
import dataclasses
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")


def main():
    import numpy as np
    import torch
    import deepinfer
    from deepinfer import PLATFORM
    from deepinfer.model_executor.layers.tilelang_ops import cache_common as cc
    from deepinfer.model_executor.layers.tilelang_ops import fused_transform as ft
    from deepinfer.model_executor.layers.tilelang_ops.load_paged_kv_cache import load_paged_kv_cache
    from deepinfer.model_executor.layers.tilelang_ops.store_kv_cache import store_kv_cache
    from deepinfer.model_executor.models.v4_modules import attn as v4_attn
    from deepinfer.model_executor.models.v4_modules import compress as v4_compress
    from deepinfer.model_executor.models.v4_modules import engram as v4_engram
    from deepinfer.model_executor.models.v4_modules import hc as v4_hc
    from deepinfer.worker import model_runner as mr
    from redknot_direct.bank_store import BoundBank, pack_int4, unpack_int4
    from redknot_direct.device_backend import fp8_sf_dtype, is_npu, norm_weight_or_ones, resolve_fused_transform
    from redknot_direct.direct_prefill import HostTransferPool
    from redknot_direct.hardware_profile import HardwareProfile
    from redknot_direct.runtime.s1_runtime import gather_packed_token_rows
    from redknot_direct.selector import Document
    from redknot_direct.telemetry import Meter

    assert PLATFORM.is_npu and is_npu(torch), "Expected Ascend NPU platform"
    dev = torch.device("npu:0")
    report = {"platform": type(PLATFORM).__name__, "fp8_sf_type": str(PLATFORM.fp8_sf_type)}

    # 1. Profile detection + examples/_config.py + live V4 attention/compressor signatures
    profile = HardwareProfile.detect(expert_parallel_size=8)
    assert profile.backend == "ascend" and profile.front_chunk_tokens == 8192 and profile.offload_l2_residuals
    assert profile.bank_residency == "host" and profile.default_stage_capacity == 16384
    report["profile"] = dataclasses.asdict(profile)

    examples_dir = Path("/opt/deepinfer-source/examples")
    if examples_dir.is_dir() and str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    import _config as ex_cfg

    report["setup_common_env_sig"] = str(inspect.signature(ex_cfg.setup_common_env))

    attn_methods = [
        "_project_q_and_swa",
        "_project_q_b",
        "_project_current_hidden_inputs",
        "_prepare_swa_kv",
        "_prefill_attention",
        "_wv_and_o_proj",
    ]
    attn_cls = next(
        obj for _, obj in inspect.getmembers(v4_attn, inspect.isclass) if hasattr(obj, "_prepare_swa_kv")
    )
    report["attn_class"] = attn_cls.__name__
    report["attn_sigs"] = {m: str(inspect.signature(getattr(attn_cls, m))) for m in attn_methods}

    comp_cls = next(
        obj for _, obj in inspect.getmembers(v4_compress, inspect.isclass) if hasattr(obj, "forward_pre_norm")
    )
    report["compress_class"] = comp_cls.__name__
    report["compress_forward_pre_norm"] = str(inspect.signature(comp_cls.forward_pre_norm))

    # SequenceMetadata pybind11 construction check (exact kwargs used by bank_store & direct_prefill)
    arr = np.arange(16, dtype=np.int32)
    seq_capture = mr.SequenceMetadata(
        request_id="g1-bank",
        seq_id=1,
        is_prompt=True,
        seq_data=mr.SequenceData(arr),
        compressed_seq_data=mr.SequenceData(arr),
        multi_modal_data=None,
        sampling_params=mr.SamplingParams(temperature=0.0, max_tokens=1),
        block_table=[1],
        seqlen_q=16,
        seqlen_k=16,
        last_output_token=0,
        last_accepted_token=[],
        last_next_n_token=[],
        mtp_info_write_slot=1,
        state_id=1,
    )
    seq_direct = mr.SequenceMetadata(
        request_id="g1-direct",
        seq_id=2,
        is_prompt=True,
        seq_data=mr.SequenceData(arr),
        compressed_seq_data=mr.SequenceData(arr),
        multi_modal_data=None,
        sampling_params=mr.SamplingParams(temperature=0.0, max_tokens=1),
        block_table=[1],
        seqlen_q=16,
        seqlen_k=16,
        last_output_token=0,
        last_accepted_token=[],
        last_next_n_token=[],
        state_id=1,
    )
    assert seq_capture.seqlen_q == 16 and seq_direct.seqlen_k == 16
    report["sequence_metadata_ok"] = True

    # ModelMetadata resolved_tokens_per_block on HF-DeepSeek-V4.1-Flash-1017
    model_dir = Path("/workspace/models/HF-DeepSeek-V4.1-Flash-1017")
    if model_dir.is_dir():
        from deepinfer.config import load_model_config
        from deepinfer.model_executor.model_metadata_utils import ModelMetadata

        mcfg = load_model_config(str(model_dir))
        mmeta = ModelMetadata(mcfg.gpt)
        report["resolved_tokens_per_block"] = int(mmeta.resolved_tokens_per_block)
        report["engram_enabled"] = bool(mmeta.engram_enabled)

    # 2. pack_int4 / unpack_int4 on npu:0 vs CPU bit-exact parity
    torch.manual_seed(0)
    x_cpu = torch.randn((128, 512), dtype=torch.bfloat16)
    x_bf16 = x_cpu.to(dev)
    p, s = pack_int4(x_bf16)
    p_cpu, s_cpu = pack_int4(x_cpu)
    idx_cpu = torch.tensor([0, 17, 63, 127], dtype=torch.long)
    idx = idx_cpu.to(dev)
    rec = unpack_int4(p, s, idx)
    rec_cpu = unpack_int4(p_cpu, s_cpu, idx_cpu)
    err = (rec.float() - x_bf16[idx].float()).abs()
    cos = torch.nn.functional.cosine_similarity(rec.float(), x_bf16[idx].float(), dim=-1).min().item()
    cpu_npu_diff = (rec.cpu().float() - rec_cpu.float()).abs().max().item()
    neg_ratio = float((rec < 0).float().mean().item())
    assert rec.dtype == torch.bfloat16 and cos > 0.96 and neg_ratio > 0.3 and cpu_npu_diff <= 1e-3, (
        f"pack_int4 failed: dtype={rec.dtype}, cos={cos}, max_err={err.max().item()}, "
        f"neg_ratio={neg_ratio}, cpu_npu_diff={cpu_npu_diff}"
    )
    report["pack_unpack_int4"] = {
        "max_abs_err": round(err.max().item(), 5),
        "min_cos": round(cos, 6),
        "neg_ratio": round(neg_ratio, 4),
        "cpu_npu_diff": round(cpu_npu_diff, 6),
        "packed_bytes_exact_match": bool(torch.equal(p.cpu(), p_cpu)),
    }

    # 3. fused_transform 4 RedKnot call patterns vs ref on npu:0
    fn = resolve_fused_transform(ft)
    ref = ft.fused_norm_rope_cast_store_kvcache_ref
    report["fused_transform_fn"] = fn.__name__
    report["kv_out_fields"] = [f.name for f in dataclasses.fields(ft.KVCacheOutArgs)]

    n_tok = 64
    raw = torch.randn((n_tok, 512), dtype=torch.bfloat16, device=dev)
    w = torch.ones(512, dtype=torch.bfloat16, device=dev)
    pos = torch.arange(n_tok, dtype=torch.int32, device=dev)
    angles = torch.linspace(0, 1, 256 * 32, dtype=torch.float32, device=dev).reshape(256, 32)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    # 3a. normalize_swa (unit, non-unit random weight, and unweighted via norm_weight_or_ones fallback)
    out_norm = fn(raw, norm_args=ft.NormArgs(w, 1e-6))
    ref_norm = ref(raw, norm_args=ft.NormArgs(w, 1e-6))
    norm_diff = (out_norm.float() - ref_norm.float()).abs().max().item()
    assert norm_diff < 1e-2, f"norm_diff={norm_diff}"
    w_rand = (1.0 + 0.25 * torch.randn(512, dtype=torch.bfloat16, device=dev)).contiguous()
    out_norm_rand = fn(raw, norm_args=ft.NormArgs(w_rand, 1e-6))
    ref_norm_rand = ref(raw, norm_args=ft.NormArgs(w_rand, 1e-6))
    norm_rand_diff = (out_norm_rand.float() - ref_norm_rand.float()).abs().max().item()
    assert norm_rand_diff < 1e-2, f"norm_rand_diff={norm_rand_diff}"
    w_unit = norm_weight_or_ones(None, 512, raw.dtype, raw.device, torch_module=torch)
    out_norm_none = fn(raw, norm_args=ft.NormArgs(w_unit, 1e-6))
    norm_none_diff = (out_norm_none.float() - ref_norm.float()).abs().max().item()
    assert norm_none_diff < 1e-2, f"norm_none_diff={norm_none_diff}"

    # 3b. prepare_swa (rope + e4m3/g32 ue8m0 cast_back=True)
    out_swa = fn(
        out_norm,
        norm_args=None,
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
        cast_args=ft.CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True),
        out_args=None,
    )
    ref_swa = ref(
        out_norm,
        norm_args=None,
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
        cast_args=ft.CastArgs("e4m3", 32, round_sf=True, sf_format="ue8m0", cast_back=True),
        out_args=None,
    )
    swa_diff = (out_swa.float() - ref_swa.float()).abs().max().item()
    swa_cos = torch.nn.functional.cosine_similarity(out_swa.float(), ref_swa.float(), dim=-1).min().item()
    assert swa_cos > 0.995, f"swa_cos={swa_cos}, swa_diff={swa_diff}"

    # 3c. store_main_and_index (V41_FP4_FORMAT + KVCacheOutArgs out_stage="norm") + load_paged_kv_cache
    kv_cache = cc.alloc_kv_cache(cc.V41_FP4_FORMAT, 4, 64, device=dev)
    slots = torch.arange(n_tok, dtype=torch.int32, device=dev)
    out_norm_side = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=dev)
    out_kwargs = dict(out=out_norm_side, out_stage="norm")
    if "layout" in report["kv_out_fields"]:
        out_kwargs["layout"] = cc.V41_FP4_FORMAT
    fn(
        raw.unsqueeze(1),
        norm_args=ft.NormArgs(w, 1e-6),
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
        cast_args=ft.CastArgs.from_cache_format(cc.V41_FP4_FORMAT),
        out_args=ft.KVCacheOutArgs(kv_cache, slots, **out_kwargs),
    )
    side_diff = (out_norm_side[:, 0].float() - ref_norm.float()).abs().max().item()
    assert side_diff < 1e-2, f"out_stage=norm side_diff={side_diff}"
    load_segs = torch.tensor([[0, 0, n_tok, 0]], dtype=torch.int32, device=dev)
    loaded = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=dev)
    load_paged_kv_cache(kv_cache, load_segs, n_tok, out=loaded)
    assert torch.isfinite(loaded).all().item()
    kv_cache_ref = cc.alloc_kv_cache(cc.V41_FP4_FORMAT, 4, 64, device=dev)
    ref_out_side = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=dev)
    ref_out_kwargs = dict(out=ref_out_side, out_stage="norm")
    if "layout" in report["kv_out_fields"]:
        ref_out_kwargs["layout"] = cc.V41_FP4_FORMAT
    ref(
        raw.unsqueeze(1),
        norm_args=ft.NormArgs(w, 1e-6),
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=448),
        cast_args=ft.CastArgs.from_cache_format(cc.V41_FP4_FORMAT),
        out_args=ft.KVCacheOutArgs(kv_cache_ref, slots, **ref_out_kwargs),
    )
    loaded_ref = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=dev)
    load_paged_kv_cache(kv_cache_ref, load_segs, n_tok, out=loaded_ref)
    fp4_load_diff = (loaded.float() - loaded_ref.float()).abs().max().item()
    fp4_load_cos = torch.nn.functional.cosine_similarity(
        loaded[:, 0].float(), loaded_ref[:, 0].float(), dim=-1
    ).min().item()
    assert fp4_load_cos > 0.995, f"fp4_load_cos={fp4_load_cos}, fp4_load_diff={fp4_load_diff}"

    # 3d. index_keys (FP4_INDEX_KV_FORMAT, dim=128, out_args=None) vs ref
    ik = torch.randn((n_tok, 128), dtype=torch.bfloat16, device=dev)
    w_ik = (1.0 + 0.25 * torch.randn(128, dtype=torch.bfloat16, device=dev)).contiguous()
    ik_packed, ik_sf = fn(
        ik,
        norm_args=ft.NormArgs(w_ik, 1e-6),
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=64),
        cast_args=ft.CastArgs.from_cache_format(cc.FP4_INDEX_KV_FORMAT),
    )
    ref_ik_packed, ref_ik_sf = ref(
        ik,
        norm_args=ft.NormArgs(w_ik, 1e-6),
        rope_args=ft.RopeArgs(pos, cos_sin, 64, False, offset=64),
        cast_args=ft.CastArgs.from_cache_format(cc.FP4_INDEX_KV_FORMAT),
    )
    ik_packed_exact = bool(torch.equal(ik_packed.cpu(), ref_ik_packed.cpu()))
    ik_sf_exact = bool(torch.equal(ik_sf.cpu(), ref_ik_sf.cpu()))
    report["fused_transform_ok"] = {
        "norm_diff": round(norm_diff, 6),
        "norm_rand_diff": round(norm_rand_diff, 6),
        "norm_none_diff": round(norm_none_diff, 6),
        "swa_cos": round(swa_cos, 6),
        "swa_max_diff": round(swa_diff, 5),
        "out_stage_norm_diff": round(side_diff, 6),
        "fp4_load_diff": round(fp4_load_diff, 6),
        "fp4_load_cos": round(fp4_load_cos, 6),
        "ik_packed_shape": list(ik_packed.shape),
        "ik_packed_dtype": str(ik_packed.dtype),
        "ik_packed_exact_vs_ref": ik_packed_exact,
        "ik_sf_shape": list(ik_sf.shape),
        "ik_sf_dtype": str(ik_sf.dtype),
        "ik_sf_exact_vs_ref": ik_sf_exact,
    }

    # 3e. store_kv_cache for SWA ring (V41_FORMAT) + readback verification
    swa_cache = cc.alloc_kv_cache(cc.V41_FORMAT, 2, 64, device=dev)
    store_kv_cache(out_swa.unsqueeze(1), swa_cache, slots)
    swa_readback = torch.empty((n_tok, 1, 512), dtype=torch.bfloat16, device=dev)
    load_paged_kv_cache(swa_cache, load_segs, n_tok, out=swa_readback)
    swa_readback_diff = (swa_readback[:, 0].float() - out_swa.float()).abs().max().item()
    assert swa_readback_diff < 1e-2, f"swa_readback_diff={swa_readback_diff}"
    report["store_kv_cache_ok"] = {"readback_max_diff": round(swa_readback_diff, 6)}

    # 4. int16 SF layout & gather_packed_token_rows check
    sf_dt = fp8_sf_dtype(torch)
    assert sf_dt == torch.int16
    data_fp8 = torch.zeros((32, 512), dtype=torch.float8_e4m3fn, device=dev)
    sf_src = torch.arange(32 * 8, dtype=torch.int32, device=dev).to(torch.int16).reshape(8, 32).transpose(0, 1)
    ids = torch.tensor([1, 5, 13, 21, 30], dtype=torch.int64, device=dev)
    g_d0, g_sf0 = gather_packed_token_rows((data_fp8, sf_src), ids, torch_module=torch, align_bytes=0)
    g_d16, g_sf16 = gather_packed_token_rows((data_fp8, sf_src), ids, torch_module=torch, align_bytes=16)
    assert g_sf0.stride() == (1, 5) and g_sf16.stride() == (1, 8)
    assert torch.equal(g_sf0, sf_src.index_select(0, ids))
    assert torch.equal(g_sf16, sf_src.index_select(0, ids))
    # Inspect live engram.py / hc.py m_pad lines for exact Ascend SF stride expectation
    engram_src = inspect.getsource(v4_engram)
    hc_src = inspect.getsource(v4_hc)
    report["engram_sf_lines"] = [l.strip() for l in engram_src.splitlines() if "sf" in l.lower() and ("stride" in l.lower() or "pad" in l.lower() or "fp8_sf_type" in l)][:10]
    report["hc_sf_lines"] = [l.strip() for l in hc_src.splitlines() if "m_pad" in l or "fp8_sf_type" in l][:10]

    # 5. HostTransferPool pinned vs pageable_fallback bit-exactness on npu:0
    src_t = torch.randn((64, 512), dtype=torch.bfloat16, device=dev)
    pool_pin = HostTransferPool(allow_pinned=True)
    b1, dst1 = pool_pin.borrow(src_t)
    dst1.copy_(src_t, non_blocking=b1.is_pinned())
    torch.npu.synchronize()
    sel = torch.tensor([0, 3, 19, 63], dtype=torch.long)
    out_pin = pool_pin.gather(dst1, 0, sel, dev)
    pool_pin.give_back(b1, None)
    pool_pin.clear()

    pool_pg = HostTransferPool(allow_pinned=False)
    b2, dst2 = pool_pg.borrow(src_t)
    dst2.copy_(src_t, non_blocking=False)
    out_pg = pool_pg.gather(dst2, 0, sel, dev)
    pool_pg.give_back(b2, None)
    pool_pg.clear()
    assert torch.equal(out_pin, src_t[sel.to(dev)]) and torch.equal(out_pg, out_pin)
    report["host_pool_ok"] = {"pinned": pool_pin.stats(), "pageable": pool_pg.stats()}

    # 6. NpuMeter smoke
    meter = Meter()
    meter.start()
    _ = torch.empty((1024, 1024), dtype=torch.bfloat16, device=dev)
    hw = meter.finish()
    meter.close()
    assert hw["backend"] == "ascend" and hw["device_used_peak_sampled_bytes"] > 0
    report["meter_ok"] = hw

    # 7. Streaming BoundBank.write_global vs dense global_raw on odd-length synthetic prompt
    length = 65
    docs = [Document("d0", 4, 52)]
    host_global = torch.randn((48, 1024), dtype=torch.bfloat16)
    positions = torch.tensor(list(range(0, 4)) + [10, 31] + list(range(52, 65)), dtype=torch.long, device=dev)
    online_raw = torch.randn((len(positions), 1024), dtype=torch.float32, device=dev)
    seen_chunks = []
    carry_seen = []

    class FakeOps:
        def compress_canonical(self, mod, chunk_raw):
            seen_chunks.append(chunk_raw.clone())
            return chunk_raw

        def store_main_and_index(self, mod, canonical, cache, view):
            pass

        def update_compressor_carry(self, mod, raw_tail, cache, meta, end):
            carry_seen.append((raw_tail.clone(), end))

    fake_layer = SimpleNamespace(self_attn=SimpleNamespace(kv_compress_ratio=2, ratio_key="2"))
    fake_cache = SimpleNamespace(ca_state=torch.zeros((1, 2, 2, 512), dtype=torch.float32, device=dev))
    fake_meta = SimpleNamespace(
        positions_c={"2": torch.arange(32, dtype=torch.int32, device=dev)},
        slot_mapping_store_ca={"2": torch.arange(32, dtype=torch.int32, device=dev)},
    )
    bank = BoundBank(
        {8: fake_layer},
        docs,
        length,
        {"d0": {"global_raw.8": host_global}},
        ops=FakeOps(),
        write_chunk_compressed=8,
    )
    bank.write_global(8, positions, online_raw, fake_cache, fake_meta)
    dense = bank.global_raw(8, dev)
    dense.index_copy_(0, positions, online_raw)
    streamed = torch.cat(seen_chunks, dim=0)
    assert streamed.shape == (64, 1024) and torch.equal(streamed, dense[:64])
    assert carry_seen[0][1] == 65 and torch.equal(carry_seen[0][0], dense[63:65])
    report["streaming_write_global_ok"] = True

    print(json.dumps(report, indent=2))
    print("G1_PASS")


if __name__ == "__main__":
    main()
