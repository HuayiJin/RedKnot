"""Offline CPU unit tests for redknot_direct (no GPU/NPU or checkpoint required)."""
import ast
from dataclasses import dataclass
import gzip
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import redknot_direct
from redknot_direct.__main__ import (
    build_parser as build_launcher_parser,
    build_plan as build_launcher_plan,
    default_max_model_len,
    default_stage_capacity,
    wait_for_shared_cases,
)
from redknot_direct.bank_store import BankStore, BoundBank, chunks, converge_rank_errors, token_digest
from redknot_direct.bench_repro import (
    bind_cases,
    build_parser as build_bench_parser,
    compute_run_fingerprint,
    format_summary_table,
    package_code_digests,
    parse_span_window,
    resolve_checkpoint_id,
    resolve_group_arms,
    stage_buffer_context,
    summarize,
)
from redknot_direct.device_backend import resolve_fused_transform, set_visible_devices, sf_column_stride
from redknot_direct.hardware_profile import HardwareProfile
from redknot_direct.policy_router import amdahl_e2e_speedup, decide_route
from redknot_direct.prepare_public_cases import Tokenizer, build_parser as build_prep_parser, main as prep_main
from redknot_direct.production_route import route_plan
from redknot_direct.quality import evaluate, first_difference, score_ruler_case
from redknot_direct.runtime.decode_profile import DecodeProfile, GraphReplayMeter
from redknot_direct.runtime.engine_bridge import NativeEnginePort
from redknot_direct.selector import (
    DEFAULT_KEEP_PCT,
    Document,
    FULL_LABEL,
    keep_pct_tag,
    parse_keep_pct,
    parse_keep_pct_list,
    parse_stage_layers,
)
from redknot_direct.telemetry import NpuMeter

REPO_ROOT = Path(__file__).resolve().parent.parent
DIRECT_DIR = REPO_ROOT / "redknot_direct"
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _write_byte_level_bpe_tokenizer(path: Path) -> Path:
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [b for b in range(256) if b not in direct]
    byte_map = {**{b: chr(b) for b in direct}, **{b: chr(256 + i) for i, b in enumerate(extra)}}
    vocab = {byte_map[b]: b for b in range(256)}
    space_a = byte_map[ord(" ")] + byte_map[ord("A")]
    vocab[space_a] = 256
    payload = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [[byte_map[ord(" ")], byte_map[ord("A")]]],
        },
        "added_tokens": [{"id": 257, "content": "</think>"}],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "behavior": "Isolated",
                    "invert": False,
                    "pattern": {"Regex": r" A"},
                },
                {
                    "type": "ByteLevel",
                    "use_regex": False,
                    "add_prefix_space": False,
                },
            ],
        },
    }
    tok_path = path / "tokenizer.json"
    tok_path.write_text(json.dumps(payload))
    return tok_path


class KeepPctParsingTests(unittest.TestCase):
    def test_valid_single_two_and_three_stage_specs(self):
        s1 = parse_keep_pct("20")
        self.assertEqual(s1.normalized, "20")
        self.assertEqual(s1.stages, (20.0,))
        self.assertEqual(s1.cumulative_fractions, (0.20,))
        self.assertEqual(s1.anchor_layers, (2,))

        s1_zero = parse_keep_pct("20+0")
        self.assertEqual(s1_zero, s1)
        self.assertEqual(parse_keep_pct("20 + 0 + 0"), s1)

        s2 = parse_keep_pct(DEFAULT_KEEP_PCT)
        self.assertEqual(s2.normalized, "9+3")
        self.assertEqual(s2.stages, (9.0, 3.0))
        self.assertEqual(s2.cumulative_fractions, (0.09, 0.12))
        self.assertEqual(s2.anchor_layers, (2, 14))
        self.assertEqual(parse_keep_pct("9.0+3.0+0"), s2)

        s3 = parse_keep_pct("12+4+4")
        self.assertEqual(s3.normalized, "12+4+4")
        self.assertEqual(s3.stages, (12.0, 4.0, 4.0))
        self.assertEqual(s3.cumulative_fractions, (0.12, 0.16, 0.20))
        self.assertEqual(s3.anchor_layers, (2, 14, 20))
        self.assertEqual(s3.total_pct, 20.0)

        frac = parse_keep_pct("7.5+2.25")
        self.assertEqual(frac.normalized, "7.5+2.25")
        self.assertEqual(frac.cumulative_fractions, (0.075, 0.0975))
        self.assertIs(parse_keep_pct(frac), frac)

    def test_configurable_stage_layers(self):
        self.assertEqual(parse_stage_layers("2,8,20"), (2, 8, 20))
        self.assertEqual(parse_stage_layers("2,8"), (2, 8))
        spec = parse_keep_pct("9+3", stage_layers="2,8,20")
        self.assertEqual(spec.anchor_layers, (2, 8))
        spec3 = parse_keep_pct("12+4+4", stage_layers=(2, 8, 20))
        self.assertEqual(spec3.anchor_layers, (2, 8, 20))
        for bad in ("", "8,14", "2,10,20", "2,14,14", "2,20,14"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_stage_layers(bad)
        with self.assertRaises(ValueError):
            parse_keep_pct("12+4+4", stage_layers="2,8")

    def test_invalid_specs_rejected(self):
        bad_values = [
            "",
            "   ",
            "0",
            "0+12",
            "9+0+3",
            "-5+12",
            "9+-3",
            "9+",
            "+3",
            "5+5+5+5",
            "60+50",
            "33.4+33.4+33.4",
            "nan",
            "inf",
            "full",
            "V2",
            "V2.3-12",
            "Deep3-Turbo",
            "1e-9",
            None,
        ]
        for raw in bad_values:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_keep_pct(raw)

    def test_list_parsing_and_duplicate_rejection(self):
        specs = parse_keep_pct_list("9+3, 12+4+4, 20+0")
        self.assertEqual([s.normalized for s in specs], ["9+3", "12+4+4", "20"])
        self.assertEqual(parse_keep_pct_list("", allow_empty=True), ())
        with self.assertRaises(ValueError):
            parse_keep_pct_list("")
        for dup in ("20,20+0", "9+3,9.0+3+0", "12+4+4, 12+4+4"):
            with self.subTest(dup=dup):
                with self.assertRaises(ValueError):
                    parse_keep_pct_list(dup)

    def test_tags_are_safe_and_distinct(self):
        self.assertEqual(keep_pct_tag(FULL_LABEL), "full")
        self.assertEqual(keep_pct_tag("20+0"), "20")
        self.assertEqual(keep_pct_tag("9+3"), "9p3")
        self.assertEqual(keep_pct_tag("12+4+4"), "12p4p4")
        self.assertEqual(keep_pct_tag("9.5+2.5"), "9_5p2_5")


class HardwareAndRoutingTests(unittest.TestCase):
    def test_hardware_profile_defaults_and_validation(self):
        h200 = HardwareProfile.for_device("H200", (9, 0), 141 * 2**30, 8)
        self.assertEqual(h200.front_chunk_tokens, 32768)
        self.assertTrue(h200.offload_l2_residuals)
        self.assertEqual(h200.backend, "cuda")

        b300 = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 4)
        self.assertEqual(b300.front_chunk_tokens, 65536)
        self.assertFalse(b300.offload_l2_residuals)

        a950_ep8 = HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), int(91.75 * 2**30), 8)
        self.assertEqual(a950_ep8.backend, "ascend")
        self.assertEqual(a950_ep8.front_chunk_tokens, 8192)
        self.assertTrue(a950_ep8.offload_l2_residuals)
        self.assertEqual(a950_ep8.bank_residency, "host")
        self.assertEqual(a950_ep8.default_stage_capacity, 16384)
        self.assertAlmostEqual(a950_ep8.default_memory_fraction, 0.93)

        a950_ep16 = HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), int(91.75 * 2**30), 16)
        self.assertEqual(a950_ep16.front_chunk_tokens, 16384)
        self.assertFalse(a950_ep16.offload_l2_residuals)
        self.assertEqual(a950_ep16.bank_residency, "device")
        self.assertEqual(a950_ep16.default_stage_capacity, 65536)

        override = HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=16384, offload=True)
        self.assertEqual(override.front_chunk_tokens, 16384)
        self.assertTrue(override.offload_l2_residuals)

        with self.assertRaises(ValueError):
            HardwareProfile.for_device("H200", (9, 0), 141 * 2**30, 2)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), int(91.75 * 2**30), 4)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("A100", (8, 0), 80 * 2**30, 8)
        with self.assertRaises(ValueError):
            HardwareProfile.for_device("B300", (10, 3), 268 * 2**30, 8, chunk=1000)

    def test_policy_router_and_amdahl(self):
        self.assertEqual(decide_route(131072, prefix_hit_ratio=0.35).route, "prefix_cache")
        self.assertEqual(decide_route(131072, task_kind="passage_count").route, "full")
        self.assertEqual(decide_route(131072, prefill_share=0.20).route, "full")
        self.assertEqual(decide_route(131072, thinking_enabled=True).route, "full_early_close")
        self.assertEqual(decide_route(131072, expected_hops=3).route, "full_early_close")

        qa = decide_route(131072, quality_tier="fast")
        self.assertEqual((qa.route, qa.keep_pct, qa.span_window, qa.online_head), ("redknot_p2", "9+3", (8, 24), 128))
        code = decide_route(32768, quality_tier="high", preset="code")
        self.assertEqual((code.route, code.keep_pct, code.span_window, code.online_head), ("redknot_p2", "12+4+4", (2, 6), 64))
        self.assertAlmostEqual(amdahl_e2e_speedup(0.8, 4.0), 1.0 / (0.2 + 0.2))

    def test_device_backend_helpers(self):
        fake_old = SimpleNamespace(fused_norm_rope_cast_store_kvcache=lambda *a, **k: "old")
        fake_new = SimpleNamespace(
            fused_norm_rope_hadamard_cast_store_kvcache=lambda *a, **k: "new",
            fused_norm_rope_cast_store_kvcache=lambda *a, **k: "old",
        )
        with patch.dict(os.environ, {"REDKNOT_FUSED_TRANSFORM_REF": "0"}, clear=False):
            self.assertEqual(resolve_fused_transform(fake_old)(), "old")
            self.assertEqual(resolve_fused_transform(fake_new)(), "new")
        with self.assertRaises(ImportError):
            resolve_fused_transform(SimpleNamespace())

        fake_int32 = SimpleNamespace(itemsize=4)
        fake_int16 = SimpleNamespace(itemsize=2)
        self.assertEqual(sf_column_stride(5, fake_int32, is_gpu=True), 8)
        self.assertEqual(sf_column_stride(0, fake_int32, is_gpu=True), 4)
        self.assertEqual(sf_column_stride(5, fake_int16, is_gpu=False, align_bytes=0), 5)
        self.assertEqual(sf_column_stride(5, fake_int16, is_gpu=False, align_bytes=16), 8)
        self.assertEqual(sf_column_stride(0, fake_int16, is_gpu=False, align_bytes=0), 8)

        with patch.dict(os.environ, {}, clear=True):
            dev = set_visible_devices(3, 1, 8, accelerator="ascend")
            self.assertEqual(dev, "3")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "3")

    def test_npu_meter_schema_without_pynvml(self):
        fake_npu = SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            mem_get_info=lambda idx: (20 * 2**30, 92 * 2**30),
            reset_peak_memory_stats=lambda idx: None,
            max_memory_allocated=lambda idx: 50 * 2**30,
            max_memory_reserved=lambda idx: 54 * 2**30,
        )
        fake_torch = SimpleNamespace(npu=fake_npu)
        meter = NpuMeter(torch_module=fake_torch, device=0, interval_s=0.01)
        meter.start()
        hw = meter.finish()
        meter.close()
        self.assertEqual(hw["backend"], "ascend")
        self.assertIsNone(hw["gpm"])
        self.assertEqual(hw["device_used_peak_sampled_bytes"], 72 * 2**30)
        self.assertEqual(hw["torch_peak_allocated_bytes"], 50 * 2**30)
        self.assertEqual(hw["torch_peak_reserved_bytes"], 54 * 2**30)

    def test_route_plan_splits_mixed_wave_preserving_owners(self):
        plan = {
            "checkpoint_id": "ckpt",
            "groups": [
                {
                    "name": "g0",
                    "records": ["a.json.gz", "b.json.gz", "c.json.gz", "d.json.gz"],
                    "targets": [1, 2, 3, 4],
                    "include_full": True,
                    "keep_pcts": ["9+3"],
                }
            ],
        }
        samples = [
            {"owner_file": "a.json.gz", "index": 1, "executed_tokens": 131072},
            {"owner_file": "b.json.gz", "index": 2, "executed_tokens": 500000},
            {"owner_file": "c.json.gz", "index": 3, "executed_tokens": 262144},
            {"owner_file": "d.json.gz", "index": 4, "executed_tokens": 512000},
        ]
        routed = route_plan(plan, samples, 450560)
        self.assertEqual(routed["resident"]["groups"][0]["records"], ["a.json.gz", "a.json.gz", "c.json.gz", "a.json.gz"])
        self.assertEqual(routed["resident"]["groups"][0]["targets"], [1, 3])
        self.assertEqual(routed["resident"]["groups"][0]["keep_pcts"], ["9+3"])
        self.assertEqual(
            routed["pooled_offload"]["groups"][0]["records"], ["b.json.gz", "b.json.gz", "b.json.gz", "d.json.gz"]
        )
        self.assertEqual(routed["pooled_offload"]["groups"][0]["targets"], [2, 4])

    def test_bank_chunks_and_digest(self):
        ids = list(range(600))
        parts = list(chunks(ids, 256, left_overlap=256))
        self.assertEqual([(s, e, trim) for s, e, _, trim in parts], [(0, 256, 0), (256, 512, 256), (512, 600, 256)])
        self.assertEqual(parts[1][2][parts[1][3] :], ids[256:512])
        self.assertEqual(len(token_digest(ids)), 64)
        with self.assertRaises(ValueError):
            list(chunks(ids, 128, left_overlap=0))
        with self.assertRaises(ValueError):
            list(chunks(ids, 256, left_overlap=128))

    def test_bind_cases_overlap_and_optional_prompt_digest(self):
        ids = list(range(800))
        with tempfile.TemporaryDirectory() as tmp:
            store = BankStore(tmp, "ckpt-v41", "int4")
            rows = [
                {
                    "index": 1,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 0, "input_end": 300, "source_id": "srcA", "source_offset": 0},
                        {
                            "input_start": 300,
                            "input_end": 600,
                            "document_id": token_digest(ids[300:600]),
                            "source_id": "srcA",
                            "source_offset": 300,
                        },
                    ],
                }
            ]
            layout, unique = bind_cases(rows, store, left_overlap=256)
            self.assertEqual(len(layout[0]), 2)
            second_tokens, second_trim = unique[layout[0][1].key]
            self.assertEqual(second_trim, 256)
            self.assertEqual(second_tokens[second_trim:], ids[300:600])

            # Adjacent heterogeneous docs (no source_id or distinct source_id) MUST NOT borrow overlap.
            hetero = [
                {
                    "index": 2,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 7, "input_end": 310},
                        {"input_start": 310, "input_end": 701},
                    ],
                }
            ]
            h_layout, h_unique = bind_cases(hetero, store, left_overlap=512)
            self.assertEqual([h_unique[d.key][1] for d in h_layout[0]], [0, 0])

            diff_src = [
                {
                    "index": 3,
                    "input_ids": ids,
                    "documents": [
                        {"input_start": 7, "input_end": 310, "source_id": "docA", "source_offset": 0},
                        {"input_start": 310, "input_end": 701, "source_id": "docB", "source_offset": 0},
                    ],
                }
            ]
            d_layout, d_unique = bind_cases(diff_src, store, left_overlap=512)
            self.assertEqual([d_unique[d.key][1] for d in d_layout[0]], [0, 0])

            # Conflicting metadata (distinct source_id + same_source=True), missing source_offset,
            # and unverified manual left_trim MUST be rejected rather than silently borrowing.
            for bad_docs in (
                [
                    {"input_start": 7, "input_end": 310, "source_id": "docA", "source_offset": 0},
                    {"input_start": 310, "input_end": 701, "source_id": "docB", "source_offset": 0, "same_source": True},
                ],
                [
                    {"input_start": 7, "input_end": 310, "source_id": "docA"},
                    {"input_start": 310, "input_end": 701, "source_id": "docA"},
                ],
                [
                    {"input_start": 7, "input_end": 310, "source_id": "docA", "source_offset": 0},
                    {"input_start": 310, "input_end": 701, "source_id": "docB", "source_offset": 0, "left_trim": 256},
                ],
            ):
                with self.assertRaises(ValueError):
                    bind_cases([{"index": 4, "input_ids": ids, "documents": bad_docs}], store, left_overlap=None)

            bad = [dict(rows[0], input_ids_sha256="0" * 64)]
            with self.assertRaises(ValueError):
                bind_cases(bad, store)


class BenchAndQualityHelperTests(unittest.TestCase):
    def test_cli_has_no_method_flag(self):
        bench_opts = set(build_bench_parser()._option_string_actions)
        prep_opts = set(build_prep_parser()._option_string_actions)
        self.assertIn("--keep-pct", bench_opts)
        self.assertIn("--skip-full", bench_opts)
        self.assertIn("--stage-layers", bench_opts)
        self.assertIn("--decode-profile", bench_opts)
        self.assertIn("--bank-residency", bench_opts)
        self.assertNotIn("--method", bench_opts)
        self.assertNotIn("--methods", bench_opts)
        self.assertIn("--keep-pct", prep_opts)
        self.assertIn("--skip-full", prep_opts)
        self.assertNotIn("--method", prep_opts)
        self.assertNotIn("--methods", prep_opts)

    def test_resolve_group_arms(self):
        group = {"name": "g", "include_full": True, "keep_pcts": ["9+3", "12+4+4"]}
        self.assertEqual(resolve_group_arms(group), ["full", "9+3", "12+4+4"])
        self.assertEqual(resolve_group_arms(group, skip_full=True), ["9+3", "12+4+4"])
        self.assertEqual(resolve_group_arms(group, keep_pct_override="20+0"), ["full", "20"])
        self.assertEqual(resolve_group_arms({"name": "g"}), ["full", "9+3"])
        self.assertEqual(resolve_group_arms({"name": "g", "keep_pcts": []}, has_documents=False), ["full"])
        with self.assertRaises(ValueError):
            resolve_group_arms(group, keep_pct_override="9+3", has_documents=False)
        with self.assertRaises(ValueError):
            resolve_group_arms({"name": "g", "keep_pcts": []}, skip_full=True, has_documents=False)

    def test_span_window_stage_buffer_and_checkpoint_id(self):
        self.assertIsNone(parse_span_window(None))
        self.assertEqual(parse_span_window("2,6"), (2, 6))
        self.assertEqual(parse_span_window("0, 0"), (0, 0))
        for bad in ("2", "2,6,8", "-1,4", "a,b", "2,"):
            with self.assertRaises(ValueError):
                parse_span_window(bad)
        with stage_buffer_context(32768, 32768):
            pass
        with self.assertRaises(ValueError):
            stage_buffer_context(32768, 16384)
        with self.assertRaises(ValueError):
            stage_buffer_context(32768, 32769)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text('{"arch":"v4"}')
            (Path(tmp) / "tokenizer.json").write_text('{"tok":1}')
            (Path(tmp) / "model.safetensors.index.json").write_text('{"weight_map":{"a":"1.safetensors"}}')
            shard = Path(tmp) / "model-00001.safetensors"
            shard.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}" + b"A" * 64)
            cid1 = resolve_checkpoint_id({}, tmp)
            self.assertEqual(len(cid1), 64)
            # In-place same-size shard mutation MUST produce a distinct checkpoint_id.
            shard.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}" + b"B" * 64)
            cid_mut = resolve_checkpoint_id({}, tmp)
            self.assertNotEqual(cid1, cid_mut)
            # Same tokenizer + config but different weight index MUST produce a different checkpoint_id.
            (Path(tmp) / "model.safetensors.index.json").write_text('{"weight_map":{"a":"2.safetensors"}}')
            cid2 = resolve_checkpoint_id({}, tmp)
            self.assertNotEqual(cid_mut, cid2)
            self.assertEqual(resolve_checkpoint_id({"checkpoint_id": "explicit"}, tmp), "explicit")
            self.assertEqual(resolve_checkpoint_id({"checkpoint_sha256": "legacy-id"}, tmp), "legacy-id")

            digests = package_code_digests()
            self.assertIn("direct_prefill.py", digests)
            self.assertIn("runtime/s1_runtime.py", digests)
            self.assertIn("device_backend.py", digests)

            # Run fingerprint must distinguish residency / fixed / max_model_len / windows / logprobs.
            prof_h = HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), int(91.75 * 2**30), 8, residency="host")
            prof_d = HardwareProfile.for_device("Ascend950DT_9582", ("ascend", 950), int(91.75 * 2**30), 8, residency="device")
            common = dict(
                checkpoint_id=cid2,
                decode=DecodeProfile("dspark"),
                actual_nextn=5,
                batch_invariant=1,
                stage_capacity=20480,
                memory_fraction=0.90,
                stage_layers=(2, 14, 20),
                swa_precision="int4",
                left_overlap=512,
                span_window=None,
                online_head=None,
                complete_consumer=True,
                release_layer_temporaries=True,
                release_after_final_selection=True,
                code_digests={"direct_prefill.py": "abc"},
            )
            self.assertNotEqual(
                compute_run_fingerprint(profile=prof_h, **common),
                compute_run_fingerprint(profile=prof_d, **common),
            )
            self.assertNotEqual(
                compute_run_fingerprint(profile=prof_d, fixed=False, **common),
                compute_run_fingerprint(profile=prof_d, fixed=True, **common),
            )
            self.assertNotEqual(
                compute_run_fingerprint(profile=prof_d, max_model_len=16384, **common),
                compute_run_fingerprint(profile=prof_d, max_model_len=139264, **common),
            )
            self.assertNotEqual(
                compute_run_fingerprint(profile=prof_d, group_windows={"9+3": (2, 6)}, **common),
                compute_run_fingerprint(profile=prof_d, group_windows={"9+3": (8, 24)}, **common),
            )

    def test_ruler_scoring_evaluate_and_summarize_deduplicates_padding(self):
        score = score_ruler_case("Answer: ALP, BEX.", ["ALP", "BEX"])
        self.assertEqual(score["part_recall"], 1.0)
        self.assertTrue(score["all_gold_present"])
        self.assertEqual(first_difference([1, 2, 3], [1, 4, 3]), 2)
        self.assertIsNone(first_difference([1, 2], [1, 2]))

        fake_tok = SimpleNamespace(
            token_to_id=lambda s: 99,
            decode=lambda ids, skip_special_tokens=True: "424242",
        )
        ev = evaluate(
            {"objective_gold": ["424242"]},
            {"output_ids": [1, 2], "output_sha256": "a", "stop": "eos", "masks": []},
            "9+3",
            fake_tok,
        )
        self.assertEqual(ev["quality"]["ruler"]["part_recall"], 1.0)

        hw = {
            "device_used_peak_sampled_bytes": 100 * 2**30,
            "torch_peak_allocated_bytes": 90 * 2**30,
            "gpm": None,
        }
        waves = [
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": -1,
                "keep_pct": "full",
                "limit": 64,
                "ranks": [{"index": 1, "ttft_s": 99.0, "drained_s": 99.0, "hardware": hw}],
            },
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": 0,
                "keep_pct": "full",
                "limit": 64,
                "cold_all_s": 10.0,
                "ranks": [
                    {"index": 1, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 2, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 1, "ttft_s": 2.0, "drained_s": 3.0, "hardware": hw, "quality": {"ruler": {"part_recall": 0.0}}},
                ],
            },
            {
                "group": "g0",
                "targets": [1, 2],
                "rep": 0,
                "keep_pct": "9+3",
                "limit": 64,
                "cold_all_s": 6.0,
                "ranks": [
                    {"index": 1, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 1.0}}},
                    {"index": 2, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 0.5}}},
                    {"index": 1, "ttft_s": 1.0, "drained_s": 1.5, "hardware": hw, "quality": {"ruler": {"part_recall": 0.0}}},
                ],
            },
        ]
        summary = summarize(waves)
        by_arm = {row["keep_pct"]: row for row in summary}
        self.assertIsNone(by_arm["full"]["cold_build_and_bind_s"])
        self.assertAlmostEqual(by_arm["9+3"]["ttft_speedup"], 2.0)
        self.assertAlmostEqual(by_arm["9+3"]["wall_speedup"], 2.0)
        self.assertAlmostEqual(by_arm["9+3"]["full_prefill_share_f"], 2.0 / 3.0)
        self.assertEqual(by_arm["9+3"]["break_even_waves"], 4)
        self.assertEqual(by_arm["9+3"]["ruler_string_match_all"], 75.0)
        self.assertEqual(by_arm["full"]["ruler_string_match_all"], 100.0)
        table = format_summary_table(summary)
        self.assertIn("9+3", table)
        self.assertIn("RULER 75.00", table)

    def test_runtime_adapters_and_package_syntax(self):
        profile = DecodeProfile("dspark")
        self.assertEqual(profile.mtp_tokens, 5)
        self.assertEqual(profile.environment()["DEEPINFER_YOCO_PREFILL_KEEP_TOKENS"], "140")
        base_profile = DecodeProfile("base", batch_invariant=0)
        self.assertEqual(base_profile.mtp_tokens, 0)
        self.assertFalse(base_profile.cuda_graphs)
        self.assertEqual(base_profile.environment()["DEEPINFER_ENFORCE_EAGER"], "1")
        self.assertEqual(base_profile.environment()["DEEPINFER_BATCH_INVARIANT"], "0")
        with self.assertRaises(ValueError):
            DecodeProfile("unknown")

        class FakeGraphRunner:
            graphs = {1: object()}

            def replay(self, x):
                return x + 1

        model_runner = SimpleNamespace(cuda_graph_runner=FakeGraphRunner(), dflash_cuda_graph_runner=None)
        meter = GraphReplayMeter(model_runner)
        self.assertEqual(model_runner.cuda_graph_runner.replay(4), 5)
        self.assertEqual(meter.snapshot()["main"]["successful_replay_calls"], 1)
        meter.close()
        self.assertNotIn("replay", model_runner.cuda_graph_runner.__dict__)

        fake_ptrs = SimpleNamespace(tolist=lambda: [7])
        fake_engine = SimpleNamespace(has_unfinished_requests=lambda: True, step=lambda: fake_ptrs)
        fake_api = SimpleNamespace(
            get_request_id=lambda p: f"r-{p}",
            get_token_id=lambda p: 11,
            get_prompt_len=lambda p: 32,
            get_finished=lambda p: True,
            get_finish_reason=lambda p: "stop",
            get_token_logprobs=lambda p: -0.1,
        )
        port = NativeEnginePort(fake_engine, output_api=fake_api, array_factory=list, params_factory=dict)
        self.assertTrue(port.has_unfinished())
        self.assertEqual(port.advance(True)[0]["request_id"], "r-7")

        for py_file in sorted(DIRECT_DIR.rglob("*.py")):
            ast.parse(py_file.read_text(), filename=str(py_file))
        self.assertEqual(redknot_direct.DEFAULT_KEEP_PCT, "9+3")


class PreparePublicCasesTests(unittest.TestCase):
    def test_offline_ruler_and_custom_generation_emit_keep_pcts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _write_byte_level_bpe_tokenizer(root)
            tok = Tokenizer(tok_path)
            self.assertEqual(tok.decode(tok.encode("Hello A A</think>!")), "Hello A A</think>!")

            ruler_out = root / "ruler"
            prep_main(
                [
                    "--model",
                    str(root),
                    "--output",
                    str(ruler_out),
                    "--mode",
                    "ruler",
                    "--haystack",
                    "noise",
                    "--length",
                    "2048",
                    "--per-task",
                    "2",
                    "--ep-size",
                    "4",
                    "--keep-pct",
                    "9+3,12+4+4,20+0",
                ]
            )
            cases = json.loads((ruler_out / "cases.json").read_text())
            self.assertEqual(len(cases["groups"]), 2)
            for group in cases["groups"]:
                self.assertEqual(len(group["records"]), 4)
                self.assertTrue(group["include_full"])
                self.assertEqual(group["keep_pcts"], ["9+3", "12+4+4", "20"])
                self.assertNotIn("methods", group)
                row = json.loads(gzip.decompress((ruler_out / group["records"][0]).read_bytes()))
                self.assertEqual(row["input_tokens"], 2048)
                self.assertTrue(row["documents"])

            doc_file = root / "sample.txt"
            doc_file.write_text("alpha beta gamma " * 40)
            custom_out = root / "custom"
            prep_main(
                [
                    "--model",
                    str(tok_path),
                    "--output",
                    str(custom_out),
                    "--mode",
                    "custom",
                    "--length",
                    "2048",
                    "--ep-size",
                    "4",
                    "--files",
                    str(doc_file),
                    "--question",
                    "Summarize.",
                    "--keep-pct",
                    "9+3",
                    "--skip-full",
                ]
            )
            custom_cases = json.loads((custom_out / "cases.json").read_text())
            self.assertFalse(custom_cases["groups"][0]["include_full"])
            self.assertEqual(custom_cases["groups"][0]["keep_pcts"], ["9+3"])

            with self.assertRaises(SystemExit):
                prep_main(
                    [
                        "--model",
                        str(tok_path),
                        "--output",
                        str(root / "dup"),
                        "--mode",
                        "custom",
                        "--files",
                        str(doc_file),
                        "--keep-pct",
                        "20,20+0",
                    ]
                )

    def test_one_command_launcher_plan_and_reuse(self):
        self.assertEqual(default_max_model_len(131072), 139264)
        self.assertEqual(default_max_model_len(262144), 270336)
        self.assertEqual(default_max_model_len(524288), 540672)
        self.assertEqual(default_stage_capacity(131072), 65536)
        self.assertEqual(default_stage_capacity(524288), 106496)
        self.assertEqual(default_stage_capacity(32768, backend="ascend", ep_size=8), 16384)
        self.assertEqual(default_stage_capacity(131072, backend="ascend", ep_size=8), 28672)
        self.assertEqual(default_stage_capacity(131072, backend="ascend", ep_size=16), 65536)

        opts = set(build_launcher_parser()._option_string_actions)
        self.assertNotIn("--method", opts)
        self.assertNotIn("--methods", opts)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()
            _write_byte_level_bpe_tokenizer(model_dir)
            (model_dir / "config.json").write_text("{}")
            out_dir = root / "out"

            args = build_launcher_parser().parse_args(
                ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--keep-pct", "9+3,20+0", "--length", "2048", "--ep-size", "4"]
            )
            plan = build_launcher_plan(args, python_executable="/usr/bin/python3.12", base_env={})
            self.assertEqual(plan["env"]["DEEPINFER_OWN_RENDEZVOUS"], "1")
            self.assertEqual(
                plan["launch_cmd"][:9],
                [
                    "/usr/bin/python3.12",
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=4",
                    "--no-python",
                    "env",
                    "TORCHELASTIC_USE_AGENT_STORE=False",
                    "/usr/bin/python3.12",
                ],
            )
            self.assertIn("9+3,20", plan["launch_cmd"])
            self.assertIsNotNone(plan["prepare_argv"])
            self.assertEqual(plan["results_dir"], out_dir.resolve() / "results-ruler-noise-2048-n4-ep4-s42")

            prep_main(plan["prepare_argv"])
            reused = build_launcher_plan(args, python_executable="/usr/bin/python3.12", base_env={"DEEPINFER_OWN_RENDEZVOUS": "0"})
            self.assertIsNone(reused["prepare_argv"])
            self.assertNotIn("--no-python", reused["launch_cmd"])

            tuned_args = build_launcher_parser().parse_args(
                ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--span-window", "2,6", "--swa-precision", "bf16"]
            )
            tuned = build_launcher_plan(tuned_args, base_env={})
            self.assertEqual(tuned["results_dir"], out_dir.resolve() / "results-ruler-noise-131072-n8-ep8-s42-w2x6-bf16")

            ascend_ep16_args = build_launcher_parser().parse_args(
                [
                    "--model-path",
                    str(model_dir),
                    "--output-dir",
                    str(out_dir),
                    "--ep-size",
                    "16",
                    "--nnodes",
                    "2",
                    "--node-rank",
                    "0",
                    "--master-addr",
                    "192.0.2.10",
                    "--decode-profile",
                    "base",
                    "--stage-layers",
                    "2,8,20",
                ]
            )
            ep16_plan = build_launcher_plan(
                ascend_ep16_args,
                python_executable="/opt/deepinfer-venv/bin/python3.12",
                base_env={"DEEPINFER_ACCELERATOR": "ascend"},
            )
            self.assertIn("--nnodes=2", ep16_plan["launch_cmd"])
            self.assertIn("--nproc-per-node=8", ep16_plan["launch_cmd"])
            self.assertTrue(any(arg.startswith("--rdzv-id=") for arg in ep16_plan["launch_cmd"]))
            self.assertIn("--stage-layers", ep16_plan["launch_cmd"])
            self.assertIn("--decode-profile", ep16_plan["launch_cmd"])
            self.assertNotIn("--memory-fraction", ep16_plan["launch_cmd"])
            self.assertIsNotNone(ep16_plan["prepare_argv"])

            # Worker node_rank=1 MUST NOT concurrently run prepare_public_cases on shared storage.
            ascend_ep16_node1 = build_launcher_parser().parse_args(
                [
                    "--model-path",
                    str(model_dir),
                    "--output-dir",
                    str(out_dir),
                    "--ep-size",
                    "16",
                    "--nnodes",
                    "2",
                    "--node-rank",
                    "1",
                    "--master-addr",
                    "192.0.2.10",
                    "--decode-profile",
                    "base",
                    "--stage-layers",
                    "2,8,20",
                ]
            )
            ep16_n1_plan = build_launcher_plan(
                ascend_ep16_node1,
                python_executable="/opt/deepinfer-venv/bin/python3.12",
                base_env={"DEEPINFER_ACCELERATOR": "ascend"},
            )
            self.assertIsNone(ep16_n1_plan["prepare_argv"])

            # Different residency / chunk / warmup configs MUST map to distinct results directories.
            host_plan = build_launcher_plan(
                build_launcher_parser().parse_args(
                    ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--bank-residency", "host", "--warmup", "1", "--repeats", "3"]
                ),
                base_env={},
            )
            dev_plan = build_launcher_plan(
                build_launcher_parser().parse_args(
                    ["--model-path", str(model_dir), "--output-dir", str(out_dir), "--bank-residency", "device", "--warmup", "1", "--repeats", "3"]
                ),
                base_env={},
            )
            self.assertNotEqual(host_plan["results_dir"], dev_plan["results_dir"])
            self.assertIn("--warmup", host_plan["launch_cmd"])
            self.assertIn("--repeats", host_plan["launch_cmd"])

            dup_args = build_launcher_parser().parse_args(["--model-path", str(model_dir), "--keep-pct", "20,20+0"])
            with self.assertRaises(ValueError):
                build_launcher_plan(dup_args, base_env={})

            missing_args = build_launcher_parser().parse_args(["--model-path", str(root / "missing")])
            with self.assertRaises(FileNotFoundError):
                build_launcher_plan(missing_args, base_env={})

            # Multi-node shared cases wait verifies manifest hash and surfaces node-0 failure sentinels.
            manifest_ok = wait_for_shared_cases(
                plan["cases_path"],
                expected_tokenizer_sha256=plan["tokenizer_sha256"],
                expected_ep_size=4,
                timeout_s=2.0,
            )
            self.assertEqual(manifest_ok["ep_size"], 4)
            bad_cases_dir = root / "bad_cases"
            bad_cases_dir.mkdir()
            (bad_cases_dir / "cases.json").write_text('{"groups":[]}')
            (bad_cases_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "tokenizer_sha256": plan["tokenizer_sha256"],
                        "ep_size": 4,
                        "cases_sha256": "0" * 64,
                    }
                )
            )
            with self.assertRaises(ValueError):
                wait_for_shared_cases(
                    bad_cases_dir / "cases.json",
                    expected_tokenizer_sha256=plan["tokenizer_sha256"],
                    expected_ep_size=4,
                    timeout_s=1.0,
                )
            fail_dir = root / "fail_cases"
            fail_dir.mkdir()
            (fail_dir / ".prepare_failed.json").write_text('{"error":"ValueError: boom"}')
            with self.assertRaises(RuntimeError):
                wait_for_shared_cases(
                    fail_dir / "cases.json",
                    expected_tokenizer_sha256=plan["tokenizer_sha256"],
                    expected_ep_size=4,
                    timeout_s=1.0,
                )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this Python environment")
class TorchSelectorAndBankTests(unittest.TestCase):
    def test_pack_unpack_int4_and_selector_three_stage(self):
        import torch
        from redknot_direct.bank_store import pack_int4, unpack_int4
        from redknot_direct.selector import Selector

        rows = torch.linspace(-1.0, 1.0, 32 * 16).reshape(32, 16).bfloat16()
        packed, scale = pack_int4(rows)
        self.assertEqual(packed.shape, (32, 8))
        idx = torch.tensor([0, 7, 31], dtype=torch.long)
        restored = unpack_int4(packed, scale, idx)
        self.assertEqual(restored.dtype, torch.bfloat16)
        self.assertLess((restored.float() - rows[idx].float()).abs().max().item(), 0.2)
        self.assertTrue((restored[0] < 0).all().item())
        exact = torch.tensor([[-7.0, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0, -7.0]], dtype=torch.bfloat16)
        ep, es = pack_int4(exact)
        self.assertTrue(torch.allclose(unpack_int4(ep, es, torch.tensor([0])).float(), exact.float(), atol=1e-3))

        # Reject odd widths and non-finite inputs cleanly (C1 audit counterexamples).
        for bad in (
            torch.ones((2, 3), dtype=torch.bfloat16),
            torch.ones((2, 17), dtype=torch.bfloat16),
            torch.tensor([[1.0, float("nan")]], dtype=torch.float32),
            torch.tensor([[1.0, float("inf")]], dtype=torch.float32),
        ):
            with self.assertRaises(ValueError):
                pack_int4(bad)

        # Odd-boundary document exercising 50+50 promotion fallback cleanly.
        docs = [Document("d0", 1, 514)]
        length = 530
        sel = Selector(docs, length, keep_pct="50+50", device="cpu")
        scores = torch.arange(length // 2, dtype=torch.float32)
        first = sel.first(scores)
        union, added = sel.promote(first, scores.flip(0), stage=1)
        self.assertEqual(int(union.numel()), length)
        self.assertEqual(int(added.numel()), length - int(first.numel()))

        sel3 = Selector([Document("d0", 0, 512)], 544, keep_pct="12+4+4", device="cpu", stage_layers="2,8,20")
        self.assertEqual(sel3.spec.anchor_layers, (2, 8, 20))
        p0 = sel3.first(torch.arange(272, dtype=torch.float32))
        p1, a1 = sel3.promote(p0, torch.arange(272, dtype=torch.float32).flip(0), stage=1)
        p2, a2 = sel3.promote(p1, torch.arange(544, dtype=torch.float32), stage=2)
        self.assertEqual(len(p1), len(p0) + len(a1))
        self.assertEqual(len(p2), len(p1) + len(a2))

    def test_gather_packed_int16_and_zero_rows(self):
        import torch
        from redknot_direct.runtime.s1_runtime import gather_hidden, gather_packed_token_rows

        data = torch.arange(16 * 8, dtype=torch.int8).reshape(16, 8)
        sf16 = torch.arange(16 * 4, dtype=torch.int16).reshape(4, 16).transpose(0, 1)
        ids = torch.tensor([1, 4, 9, 12, 15], dtype=torch.int64)
        with patch.dict(os.environ, {"DEEPINFER_ACCELERATOR": "ascend"}, clear=False):
            gd, gsf = gather_packed_token_rows((data, sf16), ids, torch_module=torch, sf_dtype=torch.int16, align_bytes=0)
            self.assertEqual(gsf.dtype, torch.int16)
            self.assertEqual(gsf.stride(), (1, 5))
            self.assertTrue(torch.equal(gd, data.index_select(0, ids)))
            self.assertTrue(torch.equal(gsf, sf16.index_select(0, ids)))

            gd16, gsf16 = gather_packed_token_rows(
                (data, sf16), ids, torch_module=torch, sf_dtype=torch.int16, align_bytes=16
            )
            self.assertEqual(gsf16.stride(), (1, 8))
            self.assertTrue(torch.equal(gsf16, sf16.index_select(0, ids)))

            empty_d, empty_sf = gather_hidden((data, sf16), torch.empty(0, dtype=torch.int64), torch, sf_dtype=torch.int16)
            self.assertEqual(empty_d.shape, (0, 8))
            self.assertEqual(empty_sf.shape, (0, 4))
            self.assertGreater(empty_sf.stride(1), 0)

            # Non-zero storage_offset SF and stride==0 broadcast data must preserve non-aliasing.
            sf_big = torch.arange(32 * 4, dtype=torch.int16).reshape(32, 4)
            sf_off = sf_big[8:24]
            data_bcast = torch.arange(8, dtype=torch.int8).reshape(1, 8).expand(16, 8)
            gb_d, gb_sf = gather_packed_token_rows(
                (data_bcast, sf_off), ids, torch_module=torch, sf_dtype=torch.int16, align_bytes=0
            )
            self.assertNotEqual(gb_d.data_ptr(), data_bcast.data_ptr())
            self.assertTrue(torch.equal(gb_sf, sf_off.index_select(0, ids)))

    def test_host_transfer_pool_pinned_fallback_circuit_breaker(self):
        import torch
        from redknot_direct.direct_prefill import FrontFrames, HostTransferPool

        def failing_pin(elements, *, dtype, device, pin_memory=False):
            if pin_memory:
                raise RuntimeError("aclrtHostRegisterV2 failed: aclError=507899")
            return torch.empty(elements, dtype=dtype, device=device, pin_memory=False)

        pool = HostTransferPool(allow_pinned=True, empty_fn=failing_pin)
        frames = FrontFrames(offload=True, pool=pool)
        h = torch.arange(16 * 4, dtype=torch.bfloat16).reshape(16, 4)
        lazy = SimpleNamespace(
            residual=torch.arange(16 * 4, dtype=torch.bfloat16).reshape(1, 16, 4),
            post_layer_mix=None,
            comb_res_mix=None,
            pre_layer_mix=None,
        )
        topk = torch.arange(16, dtype=torch.int32)
        frames.append(h, lazy, topk)
        self.assertFalse(pool.pinned_enabled)
        self.assertIn("507899", pool.fallback_reason)
        sel_h, sel_lazy, sel_tk = frames.select(torch.tensor([2, 7, 15], dtype=torch.long))
        self.assertTrue(torch.equal(sel_h, h[[2, 7, 15]]))
        self.assertTrue(torch.equal(sel_lazy.residual, lazy.residual[:, [2, 7, 15]]))
        self.assertTrue(torch.equal(sel_tk, topk[[2, 7, 15]]))
        frames.release()
        pool.clear()

    def test_streaming_write_global_matches_dense_including_odd_carry(self):
        import torch

        length = 65
        docs = [Document("d0", 4, 52)]
        host_global = torch.randn((48, 1024), dtype=torch.bfloat16)
        positions = torch.tensor(list(range(0, 4)) + [10, 31] + list(range(52, 65)), dtype=torch.long)
        online_raw = torch.randn((len(positions), 1024), dtype=torch.float32)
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
        fake_cache = SimpleNamespace(ca_state=torch.zeros((1, 2, 2, 512), dtype=torch.float32))
        fake_meta = SimpleNamespace(
            positions_c={"2": torch.arange(32, dtype=torch.int32)},
            slot_mapping_store_ca={"2": torch.arange(32, dtype=torch.int32)},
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
        dense = bank.global_raw(8, torch.device("cpu"))
        dense.index_copy_(0, positions, online_raw)
        self.assertTrue(torch.equal(torch.cat(seen_chunks, dim=0), dense[:64]))
        self.assertEqual(carry_seen[0][1], 65)
        self.assertTrue(torch.equal(carry_seen[0][0], dense[63:65]))

        # Uncovered gap positions MUST raise unconditionally (even on Ascend with debug asserts disabled).
        gap_positions = torch.tensor([0, 1, 2, 3, 52, 60], dtype=torch.long)  # missing 53..59, 61..64
        with patch.dict(os.environ, {"DEEPINFER_ACCELERATOR": "ascend", "REDKNOT_DEBUG_DEVICE_ASSERTS": "0"}, clear=False):
            with self.assertRaises(RuntimeError):
                bank.write_global(8, gap_positions, torch.randn((len(gap_positions), 1024)), fake_cache, fake_meta)

        # Distributed error convergence ensures all ranks fail together on partial visibility or single-rank error.
        class FakeDist:
            def __init__(self, payloads):
                self._payloads = payloads

            def get_world_size(self):
                return len(self._payloads)

            def all_gather_object(self, dst, obj):
                dst[:] = list(self._payloads)

        with self.assertRaises(FileNotFoundError):
            converge_rank_errors(FakeDist([None, ("FileNotFoundError", "missing on rank 1")]), True, 0, None, "bank")
        with self.assertRaises(RuntimeError):
            converge_rank_errors(FakeDist([None, ("ValueError", "bad capture")]), True, 0, None, "capture")

        # Direct BankStore.build partial-visibility test: rank 0 sees cached file while rank 1 does not -> rank 0 also raises!
        with tempfile.TemporaryDirectory() as tmp_bank:
            store = BankStore(tmp_bank, "ckpt-conv", "int4")
            toks = list(range(32))
            cached_path = store.directory / (store.key(toks, 0) + ".safetensors")
            cached_path.write_bytes(b"placeholder")
            fake_dist = SimpleNamespace(
                is_initialized=lambda: True,
                get_rank=lambda: 0,
                get_world_size=lambda: 2,
                all_gather_object=lambda dst, obj: dst.__setitem__(slice(None), [True, False]),
                barrier=lambda: None,
            )
            with patch.object(torch, "distributed", fake_dist):
                with self.assertRaises(FileNotFoundError):
                    store.build(toks, 0, lambda v: {})

            # Capture failure on rank 1 converges to rank 0 as well.
            cached_path.unlink()
            call_state = {"n": 0}

            def fake_gather(dst, obj):
                call_state["n"] += 1
                if call_state["n"] == 1:
                    dst[:] = [False, False]
                else:
                    dst[:] = [obj, ("RuntimeError", "rank1 capture OOM")]

            fake_dist2 = SimpleNamespace(
                is_initialized=lambda: True,
                get_rank=lambda: 0,
                get_world_size=lambda: 2,
                all_gather_object=fake_gather,
                barrier=lambda: None,
            )
            with patch.object(torch, "distributed", fake_dist2):
                with self.assertRaises(RuntimeError):
                    store.build(toks, 0, lambda v: {})

        # SWA index rows for q < 127 MUST be left-packed (valid indices first, trailing -1) to match expand_swa_index.
        swa_bank = BoundBank({3: fake_layer}, [], 200, {}, ops=FakeOps())
        all_pos = torch.arange(200, dtype=torch.long)
        prepared = torch.zeros((200, 1, 512), dtype=torch.bfloat16)
        query = torch.tensor([0, 5, 16, 127, 199], dtype=torch.long)
        _, swa_idx, lookup = swa_bank.swa_memory(3, all_pos, prepared, query)
        self.assertEqual(swa_idx[0, 0].item(), lookup[0].item())
        self.assertTrue((swa_idx[0, 1:] == -1).all().item())
        self.assertTrue(torch.equal(swa_idx[2, :17], lookup[:17].int()))
        self.assertTrue((swa_idx[2, 17:] == -1).all().item())
        self.assertTrue(torch.equal(swa_idx[3], lookup[:128].int()))
        self.assertTrue(torch.equal(swa_idx[4], lookup[72:200].int()))
        _, swa_yoco, lookup_yoco = swa_bank.swa_memory(20, all_pos, prepared, torch.tensor([60, 65, 199], dtype=torch.long), min_key_pos=60)
        self.assertEqual(swa_yoco[0, 0].item(), lookup_yoco[60].item())
        self.assertTrue((swa_yoco[0, 1:] == -1).all().item())
        self.assertTrue(torch.equal(swa_yoco[1, :6], lookup_yoco[60:66].int()))
        self.assertTrue((swa_yoco[1, 6:] == -1).all().item())
        self.assertTrue(torch.equal(swa_yoco[2], lookup_yoco[72:200].int()))

    def test_flattened_multidoc_swa_memory_parity_and_single_call(self):
        import torch
        from redknot_direct.bank_store import pack_int4, unpack_int4

        torch.manual_seed(7)
        length = 420
        # 3 docs including a duplicate key ("dA" used twice) and inter-doc/prefix/suffix gaps
        docs = [Document("dA", 10, 130), Document("dB", 135, 255), Document("dA", 260, 380)]
        raw_a = torch.randn((120, 512), dtype=torch.bfloat16)
        raw_b = torch.randn((120, 512), dtype=torch.bfloat16)
        pa, sa = pack_int4(raw_a)
        pb, sb = pack_int4(raw_b)

        # Online positions cover all gaps [0..9], [130..134], [255..259], [380..419] plus sparse interior rows
        online_list = (
            list(range(0, 10))
            + [20, 55, 110]
            + list(range(130, 135))
            + [160, 210]
            + list(range(255, 260))
            + [290, 350]
            + list(range(380, 420))
        )
        positions = torch.tensor(online_list, dtype=torch.long)
        query = torch.tensor([5, 55, 132, 210, 290, 419], dtype=torch.long)
        prepared = torch.randn((len(positions), 1, 512), dtype=torch.bfloat16)

        calls = []

        class DeterministicSwaOps:
            def prepare_swa(self, attn, raw, pos):
                calls.append(int(pos.numel()))
                # Deterministic row-independent transform of (raw, pos)
                return (raw.float() + pos.float()[:, None] * 0.01).bfloat16().unsqueeze(1)

        fake_layers = {3: SimpleNamespace(self_attn=SimpleNamespace())}
        for mode, tensors in (
            ("int4", {"dA": {"swa_full.3": pa, "swa_full.3.scale": sa}, "dB": {"swa_full.3": pb, "swa_full.3.scale": sb}}),
            ("bf16", {"dA": {"swa_full.3": raw_a}, "dB": {"swa_full.3": raw_b}}),
        ):
            calls.clear()
            bank = BoundBank(fake_layers, docs, length, tensors, ops=DeterministicSwaOps())
            mem, idx, lookup = bank.swa_memory(3, positions, prepared, query)
            # Flattened path must invoke prepare_swa ONCE for all 3 docs combined (not 3 times!)
            self.assertEqual(len(calls), 1, f"Expected single batched prepare_swa call in {mode} mode, got {calls}")
            # Reference per-doc calculation
            needed = torch.zeros(length, dtype=torch.bool)
            for q in query.tolist():
                needed[max(0, q - 127) : q + 1] = True
            needed[max(0, length - 128) :] = True
            ref_mem = torch.zeros_like(mem)
            pos_set = set(online_list)
            for d in docs:
                for p_abs in range(d.start, d.end):
                    if needed[p_abs] and p_abs not in pos_set:
                        t = tensors[d.key]
                        off = torch.tensor([p_abs - d.start], dtype=torch.long)
                        r_row = unpack_int4(t["swa_full.3"], t["swa_full.3.scale"], off) if mode == "int4" else t["swa_full.3"][off]
                        ref_mem[lookup[p_abs]] = DeterministicSwaOps().prepare_swa(None, r_row, torch.tensor([p_abs], dtype=torch.int32))[0]
            for pi, p_abs in enumerate(online_list):
                if needed[p_abs]:
                    ref_mem[lookup[p_abs]] = prepared[pi]
            self.assertTrue(torch.equal(mem, ref_mem), f"Flattened swa_memory mismatch in {mode} mode")

        # Missing non-doc position when docs is empty raises immediately
        empty_bank = BoundBank(fake_layers, [], length, {}, ops=DeterministicSwaOps())
        with self.assertRaises(RuntimeError):
            empty_bank.swa_memory(3, torch.tensor([0, 1, 2], dtype=torch.long), prepared[:3], torch.tensor([5], dtype=torch.long))

    def test_ascend_runtime_compat_helpers(self):
        import torch
        from redknot_direct.device_backend import norm_weight_or_ones
        from redknot_direct.runtime.s1_runtime import _index_select_rows, normalize_metadata_views

        ones = norm_weight_or_ones(None, 16, torch.bfloat16, "cpu", torch_module=torch)
        self.assertEqual(ones.shape, (16,))
        self.assertEqual(ones.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(ones, torch.ones(16, dtype=torch.bfloat16)))
        existing = torch.full((16,), 2.0, dtype=torch.bfloat16)
        self.assertIs(norm_weight_or_ones(existing, 16, torch.bfloat16, "cpu", torch_module=torch), existing)

        base = torch.arange(20, dtype=torch.int32)
        sliced = base[4:16]  # non-zero storage_offset
        expanded = torch.tensor([7], dtype=torch.int32).expand(12)  # stride == 0
        meta = SimpleNamespace(
            positions=sliced,
            input_ids=sliced,
            slot_mapping_store_swa=sliced,
            ke={"2": sliced},
            kv_ca_len={"2": sliced},
        )
        with patch.dict(os.environ, {"DEEPINFER_ACCELERATOR": "ascend"}, clear=False):
            normalize_metadata_views(meta, torch)
        self.assertEqual(meta.positions.storage_offset(), 0)
        self.assertEqual(meta.input_ids.storage_offset(), 0)
        self.assertEqual(meta.ke["2"].storage_offset(), 0)
        self.assertEqual(meta.kv_ca_len["2"].storage_offset(), 0)
        self.assertTrue(torch.equal(meta.positions, base[4:16]))

        idx = torch.tensor([1, 5, 9], dtype=torch.long)
        with patch.dict(os.environ, {"DEEPINFER_ACCELERATOR": "ascend"}, clear=False):
            self.assertTrue(torch.equal(_index_select_rows(sliced, idx, torch), sliced[idx]))
            sel_exp = _index_select_rows(expanded, idx, torch)
            self.assertEqual(sel_exp.stride(0), 0)
            self.assertTrue(torch.equal(sel_exp, torch.tensor([7, 7, 7], dtype=torch.int32)))
            if hasattr(torch, "float8_e4m3fn"):
                fp8 = torch.linspace(-1.0, 1.0, 12 * 4).reshape(12, 4).to(torch.float8_e4m3fn)
                sel_fp8 = _index_select_rows(fp8, idx, torch)
                self.assertEqual(sel_fp8.dtype, torch.float8_e4m3fn)
                self.assertTrue(torch.equal(sel_fp8.view(torch.uint8), fp8.view(torch.uint8)[idx]))


if __name__ == "__main__":
    unittest.main()
