"""Paired EP4/EP8/EP16 benchmark runner with one live request on every expert rank."""
import argparse
from collections import defaultdict
from contextlib import closing, nullcontext
from dataclasses import asdict
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
from statistics import mean, median
import sys
import time
from .bank_store import CAPTURE_SCHEMA_VERSION, token_digest
from .device_backend import is_npu, set_visible_devices, synchronize
from .policy_router import amdahl_e2e_speedup
from .prepare_public_cases import resolve_model_checkpoint_id
from .selector import (
    DEFAULT_KEEP_PCT,
    FULL_LABEL,
    STAGE_LAYERS,
    Document,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
    parse_stage_layers,
)


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def load_case(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def parse_span_window(raw):
    if raw is None:
        return None
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Invalid --span-window {raw!r}; expected 'LEFT,RIGHT' (e.g. '8,24', '2,6', '0,0').")
    try:
        left, right = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid --span-window {raw!r}; values must be integers.") from exc
    if left < 0 or right < 0:
        raise ValueError(f"Invalid --span-window {raw!r}; values must be >= 0.")
    return (left, right)


def resolve_group_arms(group, *, keep_pct_override=None, skip_full=False, has_documents=True, stage_layers=None):
    """Return ordered normalized execution labels ('full' plus deduplicated keep-pct specs)."""
    if keep_pct_override is not None:
        specs = parse_keep_pct_list(keep_pct_override, allow_empty=not skip_full, stage_layers=stage_layers)
        if specs and not has_documents:
            raise ValueError(
                f"Group {group['name']!r} contains a case with no cacheable documents; cannot apply --keep-pct."
            )
    else:
        if "keep_pcts" in group:
            raw = group["keep_pcts"]
            specs = parse_keep_pct_list(raw, allow_empty=True, stage_layers=stage_layers)
        else:
            specs = parse_keep_pct_list((DEFAULT_KEEP_PCT,), stage_layers=stage_layers) if has_documents else ()
        if specs and not has_documents:
            raise ValueError(
                f"Group {group['name']!r} specifies keep_pcts {group.get('keep_pcts')!r} without cacheable documents."
            )
    include_full = (not skip_full) and bool(group.get("include_full", True))
    arms = ([FULL_LABEL] if include_full else []) + [spec.normalized for spec in specs]
    if not arms:
        raise ValueError(f"Group {group['name']!r} has nothing to run; provide --keep-pct or omit --skip-full.")
    return arms


def resolve_checkpoint_id(spec, model_path):
    checkpoint_id = spec.get("checkpoint_id") or spec.get("checkpoint_sha256")
    if checkpoint_id:
        return checkpoint_id
    return resolve_model_checkpoint_id(model_path)


def package_code_digests():
    base = Path(__file__).resolve().parent
    files = sorted(
        p for p in base.rglob("*.py") if p.is_file() and not p.name.startswith("._") and "__pycache__" not in p.parts
    )
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def compute_run_fingerprint(
    *,
    checkpoint_id,
    profile,
    decode,
    actual_nextn,
    batch_invariant,
    stage_capacity,
    memory_fraction,
    stage_layers,
    swa_precision,
    left_overlap,
    span_window,
    online_head,
    complete_consumer,
    release_layer_temporaries,
    release_after_final_selection,
    code_digests,
    fixed=False,
    max_model_len=None,
    group_windows=None,
    record_logprobs=False,
    debug_device_assert=False,
    live_model_checkpoint_id=None,
    documents_digest=None,
):
    payload = dict(
        checkpoint_id=checkpoint_id,
        live_model_checkpoint_id=live_model_checkpoint_id,
        capture_version=CAPTURE_SCHEMA_VERSION,
        backend=profile.backend,
        ep_size=profile.expert_parallel_size,
        front_chunk=profile.front_chunk_tokens,
        offload=profile.offload_l2_residuals,
        bank_residency=profile.bank_residency,
        decode_profile=decode.name,
        actual_nextn=actual_nextn,
        batch_invariant=batch_invariant,
        stage_capacity=stage_capacity,
        memory_fraction=memory_fraction,
        stage_layers=list(stage_layers),
        swa_precision=swa_precision,
        left_overlap=left_overlap,
        span_window=list(span_window) if span_window is not None else None,
        group_windows={k: list(v) for k, v in sorted((group_windows or {}).items())},
        online_head=online_head,
        fixed=bool(fixed),
        max_model_len=max_model_len,
        record_logprobs=bool(record_logprobs),
        debug_device_assert=bool(debug_device_assert),
        documents_digest=documents_digest,
        complete_consumer=bool(complete_consumer),
        release_layer_temporaries=bool(release_layer_temporaries),
        release_after_final_selection=bool(release_after_final_selection),
        code_digests=code_digests,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stage_buffer_context(front_chunk, capacity):
    """Size native expert and embedding buffers for a complete selected-row stage."""
    if capacity < front_chunk or capacity % 128:
        raise ValueError("Stage capacity must be page aligned and cover the front chunk.")
    if capacity == front_chunk:
        return nullcontext()
    from unittest.mock import patch
    from deepinfer.model_executor.models import deepseek

    finalize_native = deepseek.finalize_model_config

    def reserve_for_stages(model_config):
        result = finalize_native(model_config)
        result.gpt.max_num_prefilling_tokens = max(result.gpt.max_num_prefilling_tokens, capacity)
        return result

    return patch.object(deepseek, "finalize_model_config", reserve_for_stages)


def _locate_examples_dir():
    candidates = [
        Path(os.environ["DEEPINFER_EXAMPLES_DIR"]) if os.environ.get("DEEPINFER_EXAMPLES_DIR") else None,
        Path(__file__).resolve().parent.parent / "examples",
        Path("/opt/deepinfer/examples"),
        Path("/opt/deepinfer-source/examples"),
    ]
    for candidate in candidates:
        if candidate is not None and (candidate / "_config.py").is_file():
            return candidate
    return candidates[1]


def _call_setup_common_env(fn, **kwargs):
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**filtered)


def init(args, lanes=1):
    examples_dir = _locate_examples_dir()
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    if getattr(args, "debug_device_assert", False):
        os.environ["REDKNOT_DEBUG_DEVICE_ASSERTS"] = "1"
    if os.path.exists("/dev/davinci_manager"):
        os.environ.setdefault("DEEPINFER_ACCELERATOR", "ascend")
    os.environ.setdefault("DEEPINFER_OWN_RENDEZVOUS", "1")
    if os.environ["DEEPINFER_OWN_RENDEZVOUS"] == "1":
        # Override TORCHELASTIC_USE_AGENT_STORE=True injected by torch.distributed.run --standalone.
        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = "False"
    from _config import create_llm, get_actual_num_gpus, setup_common_env
    # _config.py inserts its own REPO_ROOT at sys.path[0]; if that points to an unbuilt
    # /opt/deepinfer-source checkout while /opt/deepinfer has the compiled _C extension,
    # keep /opt/deepinfer ahead of it so `import deepinfer._C` never gets shadowed.
    if Path("/opt/deepinfer/deepinfer").is_dir():
        sys.path = [p for p in sys.path if p != "/opt/deepinfer-source"]
        if "/opt/deepinfer" in sys.path:
            sys.path.remove("/opt/deepinfer")
        sys.path.insert(0, "/opt/deepinfer")
    from .hardware_profile import HardwareProfile
    from .runtime.decode_profile import DecodeProfile

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ.get("RANK", str(local_rank)))
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    if world not in (4, 8, 16) or world % local_world != 0:
        raise ValueError(f"Unsupported distributed topology: world={world}, local_world={local_world}.")
    if world != local_world and not is_npu():
        raise ValueError("Multi-node EP execution is currently enabled for Ascend 950DT (EP16) only.")

    # Must configure device visibility and env vars BEFORE importing torch on Ascend ACL.
    set_visible_devices(local_rank, 1, get_actual_num_gpus())
    decode = DecodeProfile(
        getattr(args, "decode_profile", "dspark"),
        mtp_tokens_override=getattr(args, "nextn", None),
        batch_invariant=getattr(args, "batch_invariant", 1),
    )
    env = decode.environment()
    env.update(DEEPINFER_NUM_STATE_SLOTS_RATIO="2", DEEPINFER_LOGGING_INTERVAL_STEP="0")
    _call_setup_common_env(
        setup_common_env,
        model_name=args.model,
        sampler_force_topk=1024,
        set_override_experts=False,
        enable_eplb=False,
    )
    os.environ.update(env)
    # Import deepinfer BEFORE HardwareProfile.detect() imports torch so PlatformNPU
    # configures PYTORCH_NPU_ALLOC_CONF (pinned_mem_register:True) and torch_npu hooks first.
    import deepinfer  # noqa: F401

    residency = None if getattr(args, "bank_residency", "auto") == "auto" else args.bank_residency
    profile = HardwareProfile.detect(world, args.front_chunk, args.offload, residency=residency)
    stage_capacity = (
        args.stage_capacity
        if args.stage_capacity is not None
        else max(profile.default_stage_capacity, profile.front_chunk_tokens)
    )
    memory_fraction = (
        args.memory_fraction if args.memory_fraction is not None else profile.default_memory_fraction
    )
    if stage_capacity < profile.front_chunk_tokens or stage_capacity % 128:
        raise ValueError(
            f"Resolved stage_capacity={stage_capacity} must be a multiple of 128 and >= front_chunk={profile.front_chunk_tokens}."
        )
    if profile.backend == "cuda" and profile.architecture == (9, 0) and world == 8 and stage_capacity > 8192:
        from .h200_dispatch import install_sm90_prefill_dispatch

        install_sm90_prefill_dispatch()

    with stage_buffer_context(profile.front_chunk_tokens, stage_capacity):
        llm = create_llm(
            args.model,
            rank,
            ep_size=world,
            cp_size=1,
            data_parallel_size=world,
            env=env,
            max_num_batched_tokens=profile.front_chunk_tokens,
            max_model_len=args.max_model_len,
            max_num_seqs=lanes,
            gpu_memory_utilization=memory_fraction,
            **decode.llm_kwargs(),
        )
    engine = llm.llm_engine
    runner = engine.driver_worker.model_runner
    if decode.cuda_graphs:
        if not runner.cuda_graph_runner or not runner.cuda_graph_runner.graphs:
            raise RuntimeError("Main model graphs are required for decode profile 'dspark'.")
        if decode.mtp_tokens > 0:
            if not runner.dflash_cuda_graph_runner or not runner.dflash_cuda_graph_runner.graphs:
                raise RuntimeError("DFlash graphs are required when MTP decode is enabled.")
            actual_nextn = getattr(engine.driver_worker, "nextn", 0)
            if actual_nextn <= 0:
                raise RuntimeError(f"Expected active MTP draft tokens, got nextn={actual_nextn}.")
            if getattr(args, "nextn", None) is not None and actual_nextn != args.nextn:
                raise RuntimeError(f"Requested --nextn {args.nextn}, but engine initialized nextn={actual_nextn}.")
    return llm, engine, runner, profile, rank, world, stage_capacity, memory_fraction, decode, str(examples_dir)


def bind_cases(rows, store, *, left_overlap=None):
    result, unique = [], {}
    for row in rows:
        ids = row["input_ids"]
        expected_sha = row.get("input_ids_sha256")
        if expected_sha is not None and token_digest(ids) != expected_sha:
            raise ValueError(f"Prompt digest mismatch for {row['index']}.")
        docs = []
        source_start = 0
        prev_raw = None
        for d in row["documents"]:
            a, z = d["input_start"], d["input_end"]
            trim = d.get("left_trim", 0)
            if not isinstance(trim, int) or trim < 0:
                raise ValueError(f"Invalid left_trim={trim!r}; expected non-negative integer.")
            cur_src = d.get("source_id")
            cur_off = d.get("source_offset")
            if cur_src is not None and cur_off is None:
                raise ValueError(f"Document with source_id={cur_src!r} requires integer source_offset to verify continuity.")
            if cur_off is not None and (not isinstance(cur_off, int) or cur_off < 0):
                raise ValueError(f"Invalid source_offset={cur_off!r}; expected non-negative integer.")
            explicit_same = d.get("same_source") is True
            contiguous_prompt = prev_raw is not None and docs[-1].end == a
            same_source = False
            if explicit_same:
                if not contiguous_prompt:
                    raise ValueError("Conflicting document metadata: same_source=True requires a contiguous preceding document.")
                prev_src = prev_raw.get("source_id")
                prev_off = prev_raw.get("source_offset")
                if cur_src is not None and prev_src is not None and cur_src != prev_src:
                    raise ValueError(
                        f"Conflicting document metadata: same_source=True with distinct source_id ({prev_src!r} vs {cur_src!r})."
                    )
                if cur_off is not None and prev_off is not None:
                    if prev_off + (prev_raw["input_end"] - prev_raw["input_start"]) != cur_off:
                        raise ValueError("Conflicting document metadata: same_source=True with non-contiguous source_offset.")
                same_source = True
            elif contiguous_prompt:
                prev_src = prev_raw.get("source_id")
                prev_off = prev_raw.get("source_offset")
                if cur_src is not None and prev_src is not None and cur_src == prev_src and cur_off is not None and prev_off is not None:
                    same_source = prev_off + (prev_raw["input_end"] - prev_raw["input_start"]) == cur_off
            if left_overlap is not None:
                if left_overlap not in (0, 256, 512):
                    raise ValueError("Unsupported capture overlap.")
                # Only borrow left overlap within the same logical source document.
                trim = min(left_overlap, a - source_start) if same_source else 0
            elif trim > 0 and (not same_source or a - trim < source_start):
                raise ValueError("Non-zero left_trim cannot cross into an unrelated or non-contiguous preceding document.")
            if not same_source:
                source_start = a
            if not 0 <= a - trim <= a < z <= len(ids):
                raise ValueError("Invalid document coordinates.")
            tokens = ids[a - trim : z]
            if "document_id" in d and token_digest(ids[a:z]) != d["document_id"]:
                raise ValueError("Document digest mismatch.")
            key = store.key(tokens, trim)
            docs.append(Document(key, a, z))
            unique.setdefault(key, (tokens, trim))
            prev_raw = d
        result.append(docs)
    return result, unique


def one_wave(engine, runner, profile, bank, docs, row, arm, limit, fixed, meter, window, *, stage_layers=None, record_logprobs=False):
    from deepinfer.sampling_params import SamplingParams
    from deepinfer.utils import allow_cuda_sync
    import numpy as np
    import torch
    from .direct_prefill import HOST_POOL, DirectPrefill
    from .runtime.decode_profile import GraphReplayMeter
    from .runtime.engine_bridge import NativeEnginePort

    port = NativeEnginePort(engine)
    ids = np.asarray(row["input_ids"], dtype=np.int32)
    input_sha = row.get("input_ids_sha256") or token_digest(row["input_ids"])
    params = SamplingParams(
        temperature=0.0, top_p=1.0, top_k=-1, max_tokens=limit, ignore_eos=fixed, logprobs=record_logprobs, seq_seed=0
    )
    rid = str(row["index"]) + "-" + str(time.monotonic_ns())
    mm = dict(image_bytes=[], image_sizes=[]) if engine.multi_modal_processor is not None else None
    first = finish = reason = None
    output = []
    first_32_logprobs = []
    runner_obj = None
    with allow_cuda_sync(), torch.inference_mode():
        synchronize(torch)
        torch.distributed.barrier()
        meter.start()
        start = time.perf_counter()
        if arm != FULL_LABEL:
            runner_obj = DirectPrefill(
                runner,
                profile,
                bank,
                docs,
                len(ids),
                arm,
                tokens=ids,
                window=window,
                head=row.get("online_head"),
                score_start=row.get("score_start"),
                stage_layers=stage_layers,
                complete_consumer=row.get("complete_consumer", True),
                release_after_final_selection=row.get("release_after_final_selection", True),
                release_layer_temporaries=row.get("release_layer_temporaries", True),
            )
            runner_obj.prepare_keys()
        with closing(GraphReplayMeter(runner)) as graphs, (runner_obj.installed() if runner_obj else nullcontext()):
            seq = engine.add_request(
                user_id="redknot-direct",
                request_id=rid,
                sampling_params=params,
                prompt_token_ids=ids,
                multi_modal_data=mm,
            )
            if seq is None or seq.num_cached_tokens:
                raise RuntimeError("Paired controls require newly admitted prompts.")
            input_adapter = engine.multi_modal_processor
            if input_adapter is not None:
                while input_adapter.has_pending():
                    input_adapter.fetch()
                    if input_adapter.has_pending():
                        time.sleep(0.001)
            while True:
                active = port.has_unfinished()
                events = port.advance(active)
                now = time.perf_counter()
                for event in events:
                    if event["request_id"] != rid or finish is not None:
                        raise RuntimeError("Unexpected scheduler output.")
                    output.append(event["token_id"])
                    if len(first_32_logprobs) < 32:
                        lp = event.get("logprob")
                        first_32_logprobs.append(float(lp) if lp is not None else None)
                    if first is None:
                        first = now
                    if event["finished"]:
                        reason, finish = event["finish_reason"], now
                if not active:
                    break
            graph_evidence = graphs.snapshot()
        synchronize(torch)
        end = time.perf_counter()
        hw = meter.finish()
        if finish is None or fixed and (len(output) != limit or reason != "length"):
            raise RuntimeError("Incomplete generation.")
        masks = [m.tolist() for m in runner_obj.masks] if runner_obj else []
        supplement = (
            runner_obj.consumer_receipt(masks[-1])
            if runner_obj is not None and runner_obj.complete_consumer
            else None
        )
        return dict(
            consumer_supplement=supplement,
            index=row["index"],
            input_sha256=input_sha,
            input_tokens=len(ids),
            keep_pct=runner_obj.selector.keep_pct if runner_obj else FULL_LABEL,
            anchor_layers=list(runner_obj.selector.spec.anchor_layers) if runner_obj else None,
            output_ids=output,
            first_32_logprobs=first_32_logprobs,
            stage_work=runner_obj.stage_work if runner_obj else None,
            stop=reason,
            ttft_s=first - start,
            completion_s=finish - start,
            drained_s=end - start,
            hardware=hw,
            host_pool=HOST_POOL.stats(),
            masks=[dict(rows=len(m), sha256=token_digest(m)) for m in masks],
            output_sha256=token_digest(output),
            graphs=graph_evidence,
            before_head_sha256=token_digest(runner_obj.selector.before_head.tolist()) if runner_obj else None,
        )


def _percentile(values, pct):
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def aggregate_hardware(waves):
    """Report device peak HBM and (when NVML GPM is present) SM/NVLink bandwidth."""
    samples = [rank["hardware"] for wave in waves for rank in wave["ranks"]]
    out = {
        "device_hbm_peak_gib": max(s["device_used_peak_sampled_bytes"] for s in samples) / 2**30,
        "torch_allocated_peak_gib": max(s["torch_peak_allocated_bytes"] for s in samples) / 2**30,
    }
    for key in ("sm_active", "graphics_busy", "dram"):
        values = [(s.get("gpm") or {}).get(key, {}).get("value") for s in samples]
        available = [v for v in values if v is not None]
        out[key + "_mean_percent"] = mean(available) if available else None
        out[key + "_valid_samples"] = len(available)
    busy = out["graphics_busy_mean_percent"]
    out["graphics_idle_mean_percent"] = 100 - busy if busy is not None else None
    scales = {"MiB/s": 2**20 / 1e9, "MB/s": 1e-3, "GiB/s": 2**30 / 1e9, "GB/s": 1.0}
    for key in ("nvlink_rx", "nvlink_tx"):
        totals = []
        for wave in waves:
            metrics = [(r["hardware"].get("gpm") or {}).get(key, {}) for r in wave["ranks"]]
            if all(m.get("unit") in scales and m.get("value") is not None for m in metrics):
                totals.append(sum(m["value"] * scales[m["unit"]] for m in metrics))
        out[key + "_node_mean_gb_per_s"] = mean(totals) if totals else None
        out[key + "_valid_waves"] = len(totals)
    return out


def _target_ranks(wave):
    targets = wave.get("targets")
    if not targets:
        return wave["ranks"]
    wanted = set(targets)
    picked = []
    seen = set()
    for rank in wave["ranks"]:
        idx = rank["index"]
        if idx in wanted and idx not in seen:
            seen.add(idx)
            picked.append(rank)
    return picked


def summarize(waves):
    groups = defaultdict(list)
    for wave in waves:
        if wave["rep"] >= 0:
            groups[wave["group"], wave["limit"], wave["keep_pct"]].append(wave)
    result = []
    for (name, n, arm), measured in groups.items():
        reqs = [r for w in measured for r in w["ranks"]]
        walls = [max(r["drained_s"] for r in w["ranks"]) for w in measured]
        ttfts = [r["ttft_s"] for r in reqs]
        full = groups.get((name, n, FULL_LABEL), [])
        full_reqs = [r for wave in full for r in wave["ranks"]]
        full_walls = [max(r["drained_s"] for r in w["ranks"]) for w in full]
        cold = measured[0].get("cold_all_s") if arm != FULL_LABEL else None
        delta = median(full_walls) - median(walls) if full else None
        qps = len(reqs) / sum(walls)
        scored = [r for w in measured for r in _target_ranks(w)]
        ruler_recalls = [
            r["quality"]["ruler"]["part_recall"]
            for r in scored
            if isinstance(r.get("quality"), dict) and "ruler" in r["quality"]
        ]
        qa_scores = [
            r["quality"]["qa_score"]
            for r in scored
            if isinstance(r.get("quality"), dict) and "qa_score" in r["quality"]
        ]
        ttft_speedup = median(r["ttft_s"] for r in full_reqs) / median(ttfts) if full else None
        wall_speedup = median(full_walls) / median(walls) if full else None
        full_prefill_share = (
            min(1.0, max(0.0, median(r["ttft_s"] for r in full_reqs) / median(full_walls)))
            if full and median(full_walls) > 0
            else None
        )
        amdahl_pred = (
            amdahl_e2e_speedup(full_prefill_share, ttft_speedup)
            if full_prefill_share is not None and ttft_speedup is not None
            else None
        )
        entry = dict(
            group=name,
            n=n,
            keep_pct=arm,
            waves=len(measured),
            requests=len(reqs),
            ttft_p50_s=median(ttfts),
            ttft_p95_s=_percentile(ttfts, 95),
            wall_p50_s=median(walls),
            wall_p95_s=_percentile(walls, 95),
            qps=qps,
            ttft_speedup=ttft_speedup,
            wall_speedup=wall_speedup,
            qps_speedup=qps / (len(full_reqs) / sum(full_walls)) if full else None,
            full_prefill_share_f=full_prefill_share,
            amdahl_wall_speedup_pred=amdahl_pred,
            cold_build_and_bind_s=cold,
            break_even_waves=math.ceil(cold / delta) if cold and delta and delta > 0 else None,
            hardware=aggregate_hardware(measured),
        )
        if ruler_recalls:
            entry["ruler_string_match_all"] = round(mean(ruler_recalls) * 100.0, 2)
        if qa_scores:
            entry["qa_score_mean"] = round(mean(qa_scores), 2)
        result.append(entry)
    return result


def format_summary_table(rows):
    if not rows:
        return "No measured waves."
    lines = ["group | n | keep_pct | ttft_p50_s | ttft_x | wall_p50_s | wall_x | hbm_gib | score"]
    lines.append("--- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---")
    for r in rows:
        ttft_x = f"{r['ttft_speedup']:.2f}x" if r["ttft_speedup"] is not None else "-"
        wall_x = f"{r['wall_speedup']:.2f}x" if r["wall_speedup"] is not None else "-"
        score = "-"
        if "ruler_string_match_all" in r:
            score = f"RULER {r['ruler_string_match_all']:.2f}"
        elif "qa_score_mean" in r:
            score = f"QA {r['qa_score_mean']:.2f}"
        lines.append(
            f"{r['group']} | {r['n']} | {r['keep_pct']} | {r['ttft_p50_s']:.3f} | {ttft_x} | "
            f"{r['wall_p50_s']:.3f} | {wall_x} | {r['hardware']['device_hbm_peak_gib']:.2f} | {score}"
        )
    return "\n".join(lines)


def main(args):
    stage_layers = parse_stage_layers(args.stage_layers)
    keep_pct_override = (
        parse_keep_pct_list(args.keep_pct, allow_empty=not args.skip_full, stage_layers=stage_layers)
        if args.keep_pct is not None
        else None
    )
    window_override = parse_span_window(args.span_window)
    if args.online_head is not None and args.online_head < 0:
        raise ValueError("--online-head must be >= 0.")
    if args.stage_capacity is not None and (args.stage_capacity < 128 or args.stage_capacity % 128):
        raise ValueError("--stage-capacity must be a positive multiple of 128.")
    spec = json.loads(args.cases.read_text())
    selected_groups = [g for g in spec["groups"] if not args.group or g["name"] in args.group]
    if not selected_groups:
        raise ValueError("No matching groups in --cases.")
    group_arms = {}
    for group in selected_groups:
        rows_preview = [load_case(args.cases.parent / f) for f in group["records"]]
        has_docs = all(bool(r.get("documents")) for r in rows_preview)
        group_arms[group["name"]] = resolve_group_arms(
            group,
            keep_pct_override=keep_pct_override,
            skip_full=args.skip_full,
            has_documents=has_docs,
            stage_layers=stage_layers,
        )
    evaluator = None
    if args.evaluator_cache:
        from .quality import load_longbench_evaluator

        evaluator = load_longbench_evaluator(args.evaluator_cache)
    llm, engine, runner, profile, rank, world, stage_capacity, memory_fraction, decode, examples_dir = init(args)
    from tokenizers import Tokenizer
    import torch
    from .bank_store import BankStore, BoundBank, converge_rank_errors, document_capture
    from .quality import evaluate
    from .telemetry import Meter

    args.output.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    live_model_ckpt = resolve_model_checkpoint_id(args.model)
    if spec.get("model_checkpoint_id") and spec["model_checkpoint_id"] != live_model_ckpt:
        raise ValueError(
            "Cases manifest model_checkpoint_id does not match --model weights; re-prepare cases or pass the matching checkpoint."
        )
    checkpoint_id = resolve_checkpoint_id(spec, args.model)
    bank_model_id = checkpoint_id if checkpoint_id == live_model_ckpt else f"{checkpoint_id}|{live_model_ckpt}"
    actual_nextn = getattr(engine.driver_worker, "nextn", None)
    code_digests = package_code_digests()
    capture_version = f"{CAPTURE_SCHEMA_VERSION}-{code_digests['bank_store.py'][:12]}"
    seen = []
    try:
        for group in selected_groups:
            rows = [load_case(args.cases.parent / f) for f in group["records"]]
            if len(rows) != world or len({math.ceil(len(r["input_ids"]) / profile.front_chunk_tokens) for r in rows}) != 1:
                raise ValueError("Each wave needs one owner per rank, with equal front chunk counts.")
            arms = group_arms[group["name"]]
            hashes = [r.get("input_ids_sha256") or token_digest(r["input_ids"]) for r in rows]
            precision = args.swa_precision or group.get("swa_precision", "int4")
            overlap = args.left_overlap if args.left_overlap is not None else group.get("left_overlap")
            head_value = args.online_head if args.online_head is not None else group.get("head")
            warmup = args.warmup if args.warmup is not None else int(group.get("warmup", 1))
            repeats = args.repeats if args.repeats is not None else int(group.get("repeats", 3))
            fixed = args.fixed if args.fixed is not None else bool(group.get("fixed", False))
            group_windows = {
                parse_keep_pct(k, stage_layers=stage_layers).normalized: tuple(v)
                for k, v in group.get("windows", {}).items()
            }
            docs_digest = hashlib.sha256(
                json.dumps(
                    [
                        {
                            "index": r.get("index"),
                            "score_start": r.get("score_start"),
                            "online_head": r.get("online_head"),
                            "documents": r.get("documents", []),
                        }
                        for r in rows
                    ],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            group_fp = compute_run_fingerprint(
                checkpoint_id=checkpoint_id,
                live_model_checkpoint_id=live_model_ckpt,
                profile=profile,
                decode=decode,
                actual_nextn=actual_nextn,
                batch_invariant=args.batch_invariant,
                stage_capacity=stage_capacity,
                memory_fraction=memory_fraction,
                stage_layers=stage_layers,
                swa_precision=precision,
                left_overlap=overlap,
                span_window=window_override,
                group_windows=group_windows,
                online_head=head_value,
                fixed=fixed,
                max_model_len=args.max_model_len,
                record_logprobs=args.logprobs,
                debug_device_assert=args.debug_device_assert,
                documents_digest=docs_digest,
                complete_consumer=args.complete_consumer,
                release_layer_temporaries=args.release_layer_temporaries,
                release_after_final_selection=args.release_after_final_selection,
                code_digests=code_digests,
            )
            previous = [
                args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json"
                for n in group["limits"]
                for rep in range(-warmup, repeats)
                for arm in arms
            ]
            # Broadcast skip/mismatch decision from rank 0 so multi-node ranks never diverge on collectives.
            group_decision = [False, None]
            if rank == 0 and all(path.is_file() for path in previous):
                try:
                    loaded = []
                    for path in previous:
                        receipt = json.loads(path.read_bytes())
                        if [r["input_sha256"] for r in receipt["ranks"]] != hashes:
                            raise ValueError(f"Resume input mismatch in {path.name}")
                        if receipt.get("run_fingerprint") != group_fp:
                            raise ValueError(
                                f"Refusing cross-config resume on {path.name}: receipt run_fingerprint differs from current run."
                            )
                        loaded.append(receipt)
                    seen.extend(loaded)
                    group_decision[0] = True
                except Exception as exc:
                    group_decision[1] = f"{type(exc).__name__}: {exc}"
            torch.distributed.broadcast_object_list(group_decision, src=0)
            if group_decision[1] is not None:
                raise ValueError(group_decision[1])
            if group_decision[0]:
                continue
            for row in rows:
                row["complete_consumer"] = args.complete_consumer
                row["release_after_final_selection"] = args.release_after_final_selection
                row["release_layer_temporaries"] = args.release_layer_temporaries
                if head_value is not None:
                    row["online_head"] = head_value
            bank_dir = args.bank / group["name"] if args.bank_per_group else args.bank
            store = BankStore(bank_dir, bank_model_id, precision, capture_version=capture_version)
            layout, unique = bind_cases(rows, store, left_overlap=overlap)
            bank = None
            cold = None
            if any(arm != FULL_LABEL for arm in arms):
                torch.distributed.barrier()
                unique_new = sum(not (store.directory / (k + ".safetensors")).exists() for k in unique)
                start = time.perf_counter()
                stream_capture = profile.backend == "ascend"
                for tokens, trim in unique.values():
                    store.build(
                        tokens,
                        trim,
                        lambda v, _prec=precision, _stream=stream_capture: document_capture(
                            engine,
                            v,
                            profile.front_chunk_tokens,
                            swa_precision=_prec,
                            stream_to_cpu=_stream,
                        ),
                    )
                synchronize(torch)
                torch.distributed.barrier()
                built = time.perf_counter()
                load_err = None
                payload = None
                try:
                    payload = store.load(
                        layout[rank],
                        runner.model.model.embed_tokens.weight.device,
                        residency=profile.bank_residency,
                    )
                except Exception as exc:
                    load_err = (type(exc).__name__, str(exc))
                converge_rank_errors(torch.distributed, True, rank, load_err, f"Bank load failed for group {group['name']}")
                bank = BoundBank(runner.model.model.layers, layout[rank], len(rows[rank]["input_ids"]), payload)
                synchronize(torch)
                torch.distributed.barrier()
                cost = time.perf_counter() - start
                cold = cost if unique_new == len(unique) else None
                bank_receipt = args.output / (group["name"] + "-bank.json")
                save_err = None
                if rank == 0:
                    try:
                        save(
                            bank_receipt,
                            dict(
                                unique=len(unique),
                                new=unique_new,
                                build_and_bind_s=cost,
                                build_s=built - start,
                                bind_s=cost - (built - start),
                                all_cold=cold is not None,
                                swa_precision=precision,
                                bank_residency=profile.bank_residency,
                                capture_version=store.capture_version,
                                run_fingerprint=group_fp,
                                file_bytes=sum((store.directory / (k + ".safetensors")).stat().st_size for k in unique),
                            ),
                        )
                    except Exception as exc:
                        save_err = (type(exc).__name__, str(exc))
                converge_rank_errors(torch.distributed, True, rank, save_err, f"Bank receipt write failed for {group['name']}")
            meter = Meter()
            try:
                for n in group["limits"]:
                    for rep in range(-warmup, repeats):
                        offset = (rep + 1) % len(arms)
                        for arm in arms[offset:] + arms[:offset]:
                            receipt_path = args.output / f"{group['name']}_{keep_pct_tag(arm)}_{n}_{rep}.json"
                            wave_decision = [False, None]
                            if rank == 0 and receipt_path.is_file():
                                try:
                                    receipt = json.loads(receipt_path.read_bytes())
                                    if [r["input_sha256"] for r in receipt["ranks"]] != hashes:
                                        raise ValueError(f"Resume receipt {receipt_path.name} has different inputs")
                                    if receipt.get("run_fingerprint") != group_fp:
                                        raise ValueError(
                                            f"Refusing cross-config resume on {receipt_path.name}: run_fingerprint mismatch."
                                        )
                                    seen.append(receipt)
                                    wave_decision[0] = True
                                except Exception as exc:
                                    wave_decision[1] = f"{type(exc).__name__}: {exc}"
                            torch.distributed.broadcast_object_list(wave_decision, src=0)
                            if wave_decision[1] is not None:
                                raise ValueError(wave_decision[1])
                            if wave_decision[0]:
                                continue
                            win = window_override if window_override is not None else group_windows.get(arm)
                            if win is None and group.get("preset") == "code":
                                win = (2, 6)
                            limit = n or args.max_model_len - len(rows[rank]["input_ids"]) - 16
                            r = one_wave(
                                engine,
                                runner,
                                profile,
                                bank,
                                layout[rank],
                                rows[rank],
                                arm,
                                limit,
                                fixed,
                                meter,
                                win,
                                stage_layers=stage_layers,
                                record_logprobs=args.logprobs,
                            )
                            if not fixed:
                                r.update(evaluate(rows[rank], r, arm, tok, evaluator))
                            gathered = [None] * world
                            torch.distributed.all_gather_object(gathered, r)
                            save_err = None
                            if rank == 0:
                                try:
                                    wave = dict(
                                        group=group["name"],
                                        targets=group.get("targets"),
                                        rep=rep,
                                        keep_pct=arm,
                                        limit=n,
                                        fixed=fixed,
                                        run_fingerprint=group_fp,
                                        code_digests=code_digests,
                                        ranks=gathered,
                                        cold_all_s=cold,
                                    )
                                    save(receipt_path, wave)
                                    seen.append(wave)
                                except Exception as exc:
                                    save_err = (type(exc).__name__, str(exc))
                            converge_rank_errors(torch.distributed, True, rank, save_err, f"Wave receipt write failed for {receipt_path.name}")
            finally:
                meter.close()
                if bank is not None:
                    del bank, payload
        if rank == 0:
            measurements = summarize(seen)
            save(
                args.output / "summary.json",
                dict(
                    profile=asdict(profile),
                    stage_capacity=stage_capacity,
                    memory_fraction=memory_fraction,
                    stage_layers=list(stage_layers),
                    decode_profile=decode.name,
                    actual_nextn=actual_nextn,
                    batch_invariant=args.batch_invariant,
                    checkpoint_id=checkpoint_id,
                    capture_version=CAPTURE_SCHEMA_VERSION,
                    topology=dict(
                        world=world,
                        hostname=socket.gethostname(),
                        examples_dir=examples_dir,
                        rank0_visible_device=os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
                        or os.environ.get("CUDA_VISIBLE_DEVICES"),
                    ),
                    measurements=measurements,
                    code_digests=code_digests,
                    direct_prefill_sha256=code_digests["direct_prefill.py"],
                ),
            )
            print(format_summary_table(measurements), flush=True)
    finally:
        llm.shutdown() if hasattr(llm, "shutdown") else llm.llm_engine.close()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--keep-pct",
        help="Comma-separated incremental stage keep percentages (e.g. '9+3', '12+4+4', '20'); overrides cases.json.",
    )
    p.add_argument(
        "--stage-layers",
        help=f"Comma-separated global anchor layers starting with 2 (default: {','.join(map(str, STAGE_LAYERS))}).",
    )
    p.add_argument("--skip-full", action="store_true", help="Skip the dense full-prefill baseline.")
    p.add_argument(
        "--span-window",
        help="Override C2 smoothing window as 'LEFT,RIGHT' (e.g. '2,6' for dense code, '0,0' to disable).",
    )
    p.add_argument(
        "--online-head",
        type=int,
        help="Override per-document online chunk-head refresh width (default: 64 <96K, 128 >=96K).",
    )
    p.add_argument(
        "--left-overlap",
        type=int,
        choices=(0, 256, 512),
        help="Capture overlap trimmed after offline encoding for contiguous single-document chunks.",
    )
    p.add_argument("--swa-precision", choices=("int4", "bf16"), help="Offline SWA bank storage precision (default: int4).")
    p.add_argument(
        "--bank-residency",
        choices=("auto", "host", "device"),
        default="auto",
        help="Offline bank residency during online prefill (auto -> host on Ascend EP8, device otherwise).",
    )
    p.add_argument("--front-chunk", type=int)
    p.add_argument(
        "--stage-capacity",
        type=int,
        default=None,
        help="Native per-rank token capacity for a complete sparse stage (default: profile-derived).",
    )
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--memory-fraction",
        type=float,
        default=None,
        help="Device HBM utilization target (default: 0.93 Ascend EP8, 0.85 Ascend EP16, 0.60 CUDA).",
    )
    p.add_argument("--max-model-len", type=int, default=270336)
    p.add_argument(
        "--decode-profile",
        choices=("base", "dspark"),
        default="dspark",
        help="Decode profile ('base'=eager nextn=0 for fast parity brings-up; 'dspark'=graphs+MTP).",
    )
    p.add_argument("--nextn", type=int, default=None, help="Optional override for DEEPINFER_USE_NEXTN_DECODE.")
    p.add_argument("--batch-invariant", type=int, choices=(0, 1), default=1)
    p.add_argument("--warmup", type=int, default=None, help="Optional override for warmup waves per group.")
    p.add_argument("--repeats", type=int, default=None, help="Optional override for measured waves per group.")
    p.add_argument(
        "--fixed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for fixed-length decoding (ignore_eos=True).",
    )
    p.add_argument(
        "--logprobs",
        action="store_true",
        help="Request top-1 token logprobs from sampler and record first_32_logprobs in receipts (use for G2 parity).",
    )
    p.add_argument(
        "--debug-device-assert",
        action="store_true",
        help="Enable synchronous device-side invariant assertions on Ascend NPU (use for G2 debug, off for G4 timing).",
    )
    p.add_argument(
        "--complete-consumer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ensure YoCo's trailing 140 consumer rows are included after final ranking (default: enabled).",
    )
    p.add_argument(
        "--release-layer-temporaries",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Release consumed per-layer attention scratch before MoE and unused promotion history (default: enabled).",
    )
    p.add_argument(
        "--release-after-final-selection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Discard dense L2 frames and index keys after final sparse selection (default: enabled).",
    )
    p.add_argument("--bank-per-group", action="store_true", help="Build a separate cold bank for each group.")
    p.add_argument("--group", action="append")
    p.add_argument(
        "--evaluator-cache",
        type=Path,
        help="Optional cache directory for LongBench QA scoring via test/longbench21/scoring.py.",
    )
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
