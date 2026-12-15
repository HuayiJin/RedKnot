# `redknot_direct` — Direct-Stage Non-Prefix KV Reuse for DeepSeek-V4.1-Flash

`redknot_direct` is a self-contained, training-free, zero-shell prefill engine for DeepInfer (`DeepSeek-V4.1-Flash`), leaving `deepinfer/` and the earlier harness in `test/longbench300/` untouched.

Each expert rank serves one independent request (`EP8` or `EP4` on CUDA; `EP8` verified and `EP16` static multi-node protocol on Ascend 950DT; `CP1`):

- Layers `L0–L2` run densely over the prompt (auto-chunked to `32K` with double-buffered pinned host `L2` offload on H200 SM90, `64K` GPU-resident on B300 SM10.3, and `8K` with pinned/fallback host `L2` offload on Ascend 950DT `EP8`).
- Offline immutable documents are stored as one atomic `.safetensors` file per unique `(checkpoint_id, left_trim, tokens)` key at **`9.80 KB/token`** (`BF16` Pre-RoPE global KV for `L8/L14/L20` + per-row two's-complement `INT4` SWA for `L3–L20`, `6.47×` smaller than legacy `63.41 KB/token`; pass `--swa-precision bf16` for lossless SWA). Supports both `--bank-residency device` and `--bank-residency host`.
- Sparse layers `L3–L20` run progressive suffix-query selection controlled exclusively by `--keep-pct` (with optional `--stage-layers`, e.g. `2,14,20` or `2,8`), followed by pre-MoE `L20` YoCo compaction onto the native `140` consumer rows (with `L20` compact SWA boundary alignment), untouched native `L21–L39`, and DFlash (`nextn=5`) graph decoding (`--decode-profile dspark` or eager `--decode-profile base`).
- Bit-exact runtime guards (`--complete-consumer`, `--release-layer-temporaries`, `--release-after-final-selection`), unconditional global-KV gap coverage checks, strict `source_id`/`source_offset` overlap isolation, and cross-config resume fingerprinting are enabled by default.

## Unified `--keep-pct` Syntax

Specify 1-, 2-, or 3-stage **incremental** percentages of document body tokens joined by `+` (dense full prefill runs alongside as the baseline unless `--skip-full` is passed; duplicate normalized entries such as `20,20+0` are rejected):

| `--keep-pct` | Stages (anchor layers) | Total nominal body % | Typical role |
| --- | --- | ---: | --- |
| **`9+3`** (default) | 2-stage (`L2` 9% → `L14` +3%) | `12%` | Best default speed/accuracy balance; scales through `512K` on both H200 and B300 |
| **`12+4+4`** | 3-stage (`L2` 12% → `L14` +4% → `L20` +4%) | `20%` | Highest training-free accuracy (especially multi-hop QA and long code); runs through `256K` on H200 and `512K` (`--offload`) on B300 |
| **`20`** (or `20+0`) | 1-stage (`L2` 20%) | `20%` | Simplest single-pass selection without mid/deep promotion |

Any custom ratio `Stage1[+Stage2[+Stage3]]` with `Stage1 > 0`, trailing zeros optional, no skipped middle stage (e.g. `9+0+3` is rejected), and sum `<= 100` works directly from the CLI (for example `12+3`, `16+4`, `16`). Unlike the legacy harness in `test/longbench300/`, there is **no** forced `<48K` single-stage fallback; default smoothing (`8,24`) and `online_head=128` activate at `>=96K` (`0,0` and `64` below `96K`).

Optional domain flags on `redknot_direct.bench_repro`:

- Dense cross-file code: `--span-window 2,6`
- Disable C2 smoothing: `--span-window 0,0`
- Contiguous single-document chunks: `--left-overlap 512 --online-head 0`
- Lossless offline SWA cache: `--swa-precision bf16`

## Quick Start

Run commands from the repository root using a Python environment with DeepInfer compiled extensions, `safetensors`, `tokenizers`, and `pynvml`.

### 1. Offline CPU tests (no GPU or weights required)

```bash
python3 -m unittest tests/test_redknot_direct.py -v
```

### 2. One-command quick start (auto-prepares offline 128K RULER + launches `torch.distributed.run`)

```bash
# Default two-stage (9% L2 + 3% L14) vs dense full on 8xH200 or 8xB300
python3.12 -m redknot_direct --model-path /path/to/DeepSeek-V4.1-Flash-1017 --keep-pct 9+3

# Compare two-stage and three-stage in one model load (single-stage: --keep-pct 20+0)
python3.12 -m redknot_direct --model-path /path/to/DeepSeek-V4.1-Flash-1017 --keep-pct 9+3,12+4+4

# Half-node 4xB300, or custom local document(s) / JSONL, or 512K offloaded B300
python3.12 -m redknot_direct --model-path /path/to/DeepSeek-V4.1-Flash-1017 --ep-size 4 --keep-pct 9+3 --memory-fraction 0.65
python3.12 -m redknot_direct --model-path /path/to/DeepSeek-V4.1-Flash-1017 --files doc1.txt doc2.md --question "What are the key findings?" --keep-pct 9+3
python3.12 -m redknot_direct --model-path /path/to/DeepSeek-V4.1-Flash-1017 --length 524288 --offload --keep-pct 9+3
```

Pass `--bank /dev/shm/redknot-bank` (or local NVMe) to avoid container `overlayfs`, `--haystack essay` for Paul Graham essays, or `--dry-run` to inspect the resolved launch command. Generated inputs and banks under `benchmark-output/redknot-direct/` are reused automatically across runs. The default one-command profile runs `warmup=0, repeats=1, --haystack noise, fixed=false` for fast offline smoke checks (wave 0 may include first-run JIT/Triton compilation overhead, and `noise` is easier than `essay`); reproducing the hot-wave latencies below requires warmed multi-repeat fixed-length waves (`warmup=1, repeats=3, fixed=true`).

### 3. Advanced two-step invocation (`prepare_public_cases` + `bench_repro`)

If you want to generate a manifest once and launch `torchrun` manually (use `--haystack noise` offline or `--haystack essay` with optional `--essay-archive`):

```bash
# Offline 128K RULER smoke set (1 EP8 wave per task = 16 cases total)
python3 -m redknot_direct.prepare_public_cases \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --mode ruler --haystack noise --length 131072 --per-task 8 --ep-size 8 \
  --keep-pct 9+3,12+4+4 \
  --output /tmp/redknot-cases-128k

# 8xH200 (auto: 32K front chunk + pinned L2 host offload + SM90 guards)
# 8xB300 (auto: 64K front chunk + GPU-resident residuals up to 440K)
DEEPINFER_OWN_RENDEZVOUS=1 \
torchrun --standalone --nproc-per-node=8 --no-python env TORCHELASTIC_USE_AGENT_STORE=False \
  python3.12 -m redknot_direct.bench_repro \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --cases /tmp/redknot-cases-128k/cases.json \
  --bank /tmp/redknot-bank \
  --output /tmp/redknot-out \
  --keep-pct 9+3,12+4+4 \
  --max-model-len 139264 --stage-capacity 65536 --memory-fraction 0.60
```

For mixed-length suites mixing `<=440K` and `>440K` prompts on B300, split waves into `resident.json` and `pooled_offload.json` first:

```bash
python3 -m redknot_direct.production_route \
  --cases cases.json --index index.json --output-dir routed --offload-above-tokens 450560
```

### 4. Ascend 950DT (`EP8`, `CANN 9.3.0.P256`, `DeepInfer@38da790616`)

```bash
export DEEPINFER_CANN_VERSION=9.3.0.P256
source /opt/deepinfer-build/native-env.sh
export DEEPINFER_ACCELERATOR=ascend HCCL_SOCKET_IFNAME=eth0 HCCL_IF_IP=<POD_IP>
export DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS=0 DEEPINFER_OWN_RENDEZVOUS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pinned_mem_register:True TASK_QUEUE_ENABLE=0

# Gate G0: offline/container unit tests (25/25)
python3.12 -m unittest tests/test_redknot_direct.py -v

# Gate G1: single-NPU op, ABI, and INT4 parity probe (no weights loaded)
python3.12 -m redknot_direct.scripts.g1_probe_ops

# Gate G4: 128K production dspark (ACL Graphs + DFlash MTP nextn=5, device bank, warmed 3x fixed)
python3.12 -m redknot_direct \
  --model-path /workspace/models/HF-DeepSeek-V4.1-Flash-1017 \
  --output-dir /tmp/rk_repro_128k \
  --ep-size 8 --length 131072 --keep-pct 9+3 --left-overlap 512 \
  --decode-profile dspark --bank-residency device \
  --front-chunk 8192 --stage-capacity 20480 --memory-fraction 0.90 \
  --warmup 1 --repeats 3 --fixed
```

*Note:* If running on a single-node B300 host without RDMA/NCCL GIN, make sure your DeepInfer runtime provides local NVLink Engram support (not bundled in this package). Offline bank files are created automatically on the first run; store `--bank` on `tmpfs`/RAM or fast local NVMe rather than container `overlayfs`.

## Reference Measurements (`EP8`, `CP1`, `9.80 KB/tok` `int4` SWA bank)

Paired single-load hot-wave medians (`1` warmup + `3` rotated waves = 24 requests per entry, `0%` prefix-cache hit, `n=1` fixed decode, `N*` = cold build+bind waves to break even vs. dense `full`; `8×B300` rows were measured with single-node local NVLink Engram via `DEEPINFER_ENGRAM_LOCAL=1`, which is not bundled in this package):

| Platform | Context | `full` TTFT | `9+3` TTFT (`speedup`, `N*`) | `12+4+4` TTFT (`speedup`) | Peak HBM |
| --- | ---: | ---: | --- | --- | ---: |
| 8×H200 (SM90, 141 GiB) | `128K` | `69.67 s` | `24.32 s` (`2.86×`, `N*=6`) | `38.89 s` (`1.79×`) | `94.1 GiB` |
| 8×H200 (SM90, 141 GiB) | `256K` | `160.59 s` | `53.71 s` (`2.99×`, `N*=3`) | `87.49 s` (`1.84×`) | `112.1 GiB` |
| 8×H200 (SM90, 141 GiB) | `384K` | `270.60 s` | `90.67 s` (`2.98×`, `N*=2`) | *SM90 65,536-row limit* | `111.8 GiB` |
| 8×H200 (SM90, 141 GiB) | `440K` | `316.03 s` | `108.28 s` (`2.92×`, `N*=2`) | *SM90 65,536-row limit* | `113.5 GiB` |
| 8×H200 (SM90, 141 GiB) | `512K` | `379.77 s` | `133.26 s` (`2.85×`, `N*=2`) | *SM90 65,536-row limit* | `122.8 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `64K` | `1.09 s` | `0.46 s` (`2.38×`, `N*=26`) | `1.41×` | `184.7 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `128K` | `2.11 s` | `0.77 s` (`2.73×`, `N*=20`) | `1.77×` | `205.5 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `256K` | `4.23 s` | `1.50 s` (`2.82×`, `N*=6`) | `1.81×` | `248.5 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `384K` | `6.47 s` | `2.26 s` (`2.86×`, `N*=5`) | `1.82×` | `236.3 GiB` |
| 8×B300 (SM10.3, 268 GiB) | `440K` | `7.38 s` | `2.58 s` (`2.85×`, `N*=5`) | `1.80×` | `266.2 GiB` |
| 8×B300 (`--offload`) | `512K` | `8.78 s` | `4.69 s` (`1.87×`, `N*=6`) | `1.16×` | `228.9 GiB` |
| 8×Ascend 950DT (`dspark`, `device` bank, `VT n=64 fixed`) | `128K` | `4.73 s` | `2.06 s` (`2.30×` TTFT / `2.13×` Wall, est. `N*=16`) | — | `87.0 GiB` |
| 8×Ascend 950DT (`dspark`, `device` bank, `NIAH n=128 fixed`) | `128K` | `4.70 s` | `2.02 s` (`2.33×` TTFT / `2.13×` Wall, est. `N*=15`) | — | `87.1 GiB` |

Ascend 950DT verification highlights (`8×Ascend950DT_9582`, `91.75 GiB` HBM/NPU, `EP8, CP1`, `CANN 9.3.0.P256`, `DeepInfer@38da790616`):

- **Golden `G2` output & graph-replay parity (`100% bf16`, cold bank, `fc=4096`):** `4K base`, `8K base`, `8192 dspark (nextn=5)`, and `8193 dspark (nextn=5, odd carry + cross-chunk tail 140)` all reach **`8/8 (1024/1024 = 100.000%)` exact token match** vs. native `full` with identical `31/31` main & DFlash graph replays per rank (after left-packing SWA indices and aligning the `L20` YoCo-compact boundary; `0 / 3,710,512` bytes diff across the 10 inspected `L0–L20` caches in 4K diagnostic and `0.0` `final_h` diff on 8K rank 0 diagnostic).
- **`128K dspark` baseline fairness:** standalone bank-free `full (fc=8192)` differs by only `+0.734 ms` TTFT / `+1.502 ms` Wall vs. bound `full`; against standalone bank-free `full (fc=16384)` (`4.65 s` TTFT), `9+3` still achieves **`2.264×` TTFT / `2.092×` Wall / `2.104×` QPS** (est. `N*=17`), with offline RULER **`24/24 (100%)`** on both VT and NIAH.
- **`32K / 64K` (`base`, `int4 host bank`, `--haystack noise`):** `32K VT (n=64)` reaches `1.604×` TTFT with `L14` and `1.764×` with `--stage-layers 2,8` (all `100%` RULER); `64K VT (n=64)` orders strictly `9+3 (1.287 s) < 12+8 (1.535 s) < 12+4+4 (2.095 s) < full (2.338 s)` (all `100%` RULER).
- **LongBench21 real-task verification & H200 1-to-1 accuracy parity (`160` tasks across 8 datasets at `32K/64K` and 4 datasets at `128K`, `dspark nextn=5`, `int4 host bank`, `cap=20480`):** `Full = 55.88`, `9+3@L8 = 54.99 (-0.89 pp)`, `9+3@L14 = 54.36 (-1.52 pp)`, `12+4+4` (`32K+64K`, `n=128`) `= 55.57` (`+0.22 pp` vs. `Full 55.35`). Direct 1-to-1 per-question overlap against H200 archived runs matches or exceeds H200 across all three arms: **`Full`** `57.57` vs. H200 `57.55` (`n=96`, `+0.03 pp`), **`9+3@L14`** `57.34` vs. H200 `V2.3-12` `56.43` (`n=112`, `+0.91 pp`), and **`12+4+4@L14`** `60.84` vs. H200 `Deep3-12p4p4` `56.35` (`n=48`, `+4.49 pp`).
- **Flattened multi-doc `BoundBank.swa_memory` (`int4 host bank`, `0` extra HBM):** collapsing the per-document SWA loop to one gather/H2D/unpack/`prepare_swa` per layer cuts `swa_memory` by `72–77%` with **`112/112` bit-exact `output_ids` and `masks`** across `hotpotqa_32k/64k` and `2wikimqa/dureader_128k`, raising `host`-bank multi-doc TTFT speedup to **`1.94×` (`32K`), `2.15×` (`64K`), and `2.13–2.27×` (`128K`)** for `9+3@L8` (`1.40–1.65×` for `9+3@L14`).
- **Known Ascend boundaries:** `EP16` (`--nnodes 2`, `256K`) multi-node single-writer/atomic-manifest/error-convergence protocol is statically implemented and unit-tested (`G0 25/25`), but **not yet live-verified on dual nodes**; single-node `EP8` (`91.75 GiB`) caps `stage_capacity <= 20480` (`128K 12+4+4` and `256K` await `EP16`); Ascend `deep_gemm` JIT-compiles new `M` tile heuristics on cold cache misses (`4–6 s`/miss — pre-warm `~/.dj/cache` in production); `N*` on 950DT is estimated from 3 warmed waves under repeated identical-batch bank reuse.

Quality summary (same direct engine):

- **LongBench v2 (`503` tasks, B300 `<=440K` resident / `>440K` offload):** `9+3` scores `51.49%` (`259/503`) vs. `full` `50.70%` (`255/503`, `+0.80 pp`, 95% CI `[-1.79, 3.18]`) at `2.29×` median TTFT speedup.
- **LongBench21 (`2,000` tasks excl. `passage_count`, B300):** `12+4+4` scores `49.48` vs. `full` `48.77` (`+0.71`), `20` scores `48.77`, `9+3` scores `48.70`.
- **RULER `128K / 256K` (4-key MK-NIAH & 4-hop VT):** `9+3` and `12+4+4` both reach `100.0%` on H200 (`128K`) and B300 (`128K / 256K`).

## Known Boundaries & Limitations

- **Workloads to keep on dense `full`:** long chain-of-thought thinking generation (sparse KV increases unclosed thinking loops), full-document summarization, global counting (`passage_count`), and workloads already achieving high exact prefix-cache hits.
- **Compute accounting for multi-stage:** matching the final nominal body percentage (`9+3` = `12%`) processes more cumulative `L3–L20` layer-rows (median `1.282×` on DeepSeek Core 100) than single-stage `12%` because of Stage-1 execution and `L3–L13` promotion replay; judge latency directly by TTFT.
- **H200 SM90 `65,536`-row MoE limit:** upstream SM90 `moe_topk_gate_forward` requires `<=65,536` selected rows per rank (`9+3` stays at `<=63,747` through `512K`; `20` and `12+4+4` exceed `65,536` at `>=384K`).
- **Offline bank amortization:** cold document capture pays off once a shared bank is reused across multiple requests (`N*` above), not for one-shot single-use documents.

## Layout

- `selector.py`: unified `parse_keep_pct` / `parse_keep_pct_list` / `parse_stage_layers`, `Document`, `Selector`, and native `score_suffix`.
- `bank_store.py`: atomic `.safetensors` bank (`int4` two's-complement / `bf16` SWA + `bf16` Pre-RoPE global KV), `BoundBank` (flattened single-gather left-packed SWA + streaming `write_global` + upfront unconditional gap check), `document_capture`, and distributed `converge_rank_errors`.
- `direct_prefill.py`: `DirectPrefill` hook for `runner.execute_main_model`, pre-MoE `L20` YoCo compaction (with `L20` compact SWA window boundary), `PromptEmbedding` (`L14` Engram reuse), `HostTransferPool` (pinned with automatic pageable fallback), and `FrontFrames`.
- `device_backend.py`: CUDA vs. Ascend NPU backend helpers (`is_npu`, `resolve_fused_transform`, `norm_weight_or_ones`, `fp8_sf_dtype`, `sf_column_stride`, device visibility).
- `hardware_profile.py`: SM90, SM10.3, and Ascend 950DT (`EP8`/`EP16`) geometry, bank residency, and offload defaults.
- `h200_dispatch.py`: SM90-only `EPBuffer.dispatch` sync and process-private `tl.int64` row-offset guard.
- `policy_router.py`, `production_route.py`: workload routing heuristics (`decide_route`, `amdahl_e2e_speedup`) and mixed-length manifest splitting.
- `prepare_public_cases.py`: stdlib-only deterministic RULER and custom text/JSONL input builder with atomic publish, `source_id`/`source_offset` metadata, and shard-sampled `resolve_model_checkpoint_id`.
- `bench_repro.py`, `quality.py`, `telemetry.py`: paired runner with cross-config fingerprinting and rank-0 broadcast decisions, out-of-clock scoring, and NVML / `torch.npu` (`NpuMeter`) telemetry.
- `runtime/`: minimal native cache, query-compaction, decode-profile (`base` / `dspark`), and engine-bridge adapters.
- `scripts/`: `g1_probe_ops.py` (Ascend 950DT Gate G1 single-NPU probe) and `bootstrap_hrn5.sh` (safe Ascend 950DT `hrn5` RDMA provider registration).
