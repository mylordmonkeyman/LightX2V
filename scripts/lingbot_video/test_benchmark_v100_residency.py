"""CPU-only checks for the Phase 13 benchmark harness."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import benchmark_v100_residency as bench


class ResidencyTests(unittest.TestCase):
    def test_native_shared_activation(self):
        log = "".join(f"LingBot native SM70 shared expert activation cumulative calls: {n}\n" for n in (48, 96, 144, 192))
        self.assertEqual(bench.parse_native_shared_activation(log), [48, 96, 144, 192])
        for bad in ("", log.replace("calls: 96", "calls: 95")):
            with self.assertRaises(RuntimeError):
                bench.parse_native_shared_activation(bad)

    def test_native_moe_activation_lut(self):
        log = "".join(
            f"LingBot native SM70 weighted combine cumulative calls: {n}\nLingBot native SM70 expert activation cumulative calls: {n * 128}\nLingBot native SM70 LUT activation cumulative calls: {n * 128}\n"
            for n in (48, 96, 144, 192)
        )
        self.assertEqual(bench.parse_native_moe_activation_lut(log), [6144, 12288, 18432, 24576])
        with self.assertRaises(RuntimeError):
            bench.parse_native_moe_activation_lut(log.replace("LUT activation cumulative calls: 12288", "LUT activation cumulative calls: 12287"))

    def test_native_router_groups(self):
        log = "".join(f"LingBot native SM70 router groups cumulative calls: {n}\n" for n in (48, 96, 144, 192))
        self.assertEqual(bench.parse_native_router_groups(log), [48, 96, 144, 192])
        for bad in ("", log.replace("calls: 96", "calls: 95")):
            with self.assertRaises(RuntimeError):
                bench.parse_native_router_groups(bad)

    def test_native_moe_dispatch(self):
        log = "".join(f"LingBot native SM70 expert dispatch cumulative calls: {n}\n" for n in (48, 96, 144, 192))
        self.assertEqual(bench.parse_native_moe_dispatch(log), [48, 96, 144, 192])
        for bad in ("", log.replace("calls: 96", "calls: 95")):
            with self.assertRaises(RuntimeError):
                bench.parse_native_moe_dispatch(bad)

    def test_native_moe_activation(self):
        log = "".join(f"LingBot native SM70 weighted combine cumulative calls: {n}\nLingBot native SM70 expert activation cumulative calls: {n * 128}\n" for n in (48, 96, 144, 192))
        self.assertEqual(bench.parse_native_moe_activation(log), [6144, 12288, 18432, 24576])
        for bad in ("", log.replace("calls: 12288", "calls: 6144"), log.replace("calls: 144", "calls: 143")):
            with self.assertRaises(RuntimeError):
                bench.parse_native_moe_activation(bad)

    def test_native_full_rms(self):
        log = "".join(
            f"LingBot native SM70 full RMS modulation cumulative calls: {n}\nLingBot native SM70 modulation variance cumulative calls: 0\nLingBot native SM70 Q/K variance cumulative calls: {n // 2}\nLingBot native SM70 RMS square cumulative calls: 0\n"
            for n in (192, 384, 576, 768)
        )
        self.assertEqual(bench.parse_native_full_rms(log), [192, 384, 576, 768])
        self.assertEqual(bench.parse_native_variance(log, full_rms=True)["modulation"], [0, 0, 0, 0])
        with self.assertRaises(RuntimeError):
            bench.parse_native_full_rms(log.replace("calls: 576", "calls: 575"))
        with self.assertRaises(RuntimeError):
            bench.parse_native_variance(log)

    def test_native_full_qk(self):
        log = "".join(
            f"LingBot native SM70 full Q/K cumulative launches: {n}\nLingBot native SM70 modulation variance cumulative calls: {n * 4}\nLingBot native SM70 Q/K variance cumulative calls: 0\nLingBot native SM70 RMS square cumulative calls: 0\n"
            for n in (48, 96, 144, 192)
        )
        self.assertEqual(bench.parse_native_full_qk(log), [48, 96, 144, 192])
        self.assertEqual(bench.parse_native_variance(log, full_qk=True)["Q/K"], [0, 0, 0, 0])
        for bad in ("", log.replace("launches: 144", "launches: 143")):
            with self.assertRaises(RuntimeError):
                bench.parse_native_full_qk(bad)
        with self.assertRaises(RuntimeError):
            bench.parse_native_variance(log)

    def test_phase36_full_qk_control(self):
        identity = dict(
            workload="test",
            timing_only=False,
            cpu_affinity=[0],
            boot_id="test",
            native_combine_library_sha256="combine",
            native_modulation_library_sha256="mod",
            native_rms_modulation_library_sha256="rms",
            native_rms_square_library_sha256="square",
            native_qk_norm_library_sha256="qk",
            native_qk_rope_library_sha256="rope",
            native_rms_variance_library_sha256="variance",
        )
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            resident_blocks=18,
            decoded_sha256=bench.ANCHOR,
            commit="4d9aec303a71c2e2a442c6ad7bde484863a45c4e",
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            native_rms_variance_calls={"modulation": [192, 384, 576, 768], "Q/K": [96, 192, 288, 384]},
            native_rms_modulation_calls=[192, 384, 576, 768],
            native_qk_norm_calls=[96, 192, 288, 384],
            native_qk_rope_calls=[96, 192, 288, 384],
            native_qk_rope_mode=4,
        )
        bench.gate_phase36(previous, identity, gpu, 4)
        for change in ({"native_rms_variance_library_sha256": "other"}, {"native_qk_rope_mode": 0}, {"native_rms_variance_calls": {}}):
            with self.assertRaises(RuntimeError):
                bench.gate_phase36(dict(previous, **change), identity, gpu, 4)

    def test_native_variance(self):
        log = "".join(
            f"LingBot native SM70 modulation variance cumulative calls: {n}\nLingBot native SM70 Q/K variance cumulative calls: {n // 2}\nLingBot native SM70 RMS square cumulative calls: 0\n"
            for n in (192, 384, 576, 768)
        )
        self.assertEqual(bench.parse_native_variance(log)["Q/K"], [96, 192, 288, 384])
        for bad in ("", log.replace("calls: 288", "calls: 289"), log.replace("square cumulative calls: 0", "square cumulative calls: 1", 1)):
            with self.assertRaises(RuntimeError):
                bench.parse_native_variance(bad)

    def test_phase35_variance_control(self):
        identity = dict(
            workload="test",
            timing_only=False,
            cpu_affinity=[0],
            boot_id="test",
            native_combine_library_sha256="combine",
            native_modulation_library_sha256="mod",
            native_rms_modulation_library_sha256="rms",
            native_rms_square_library_sha256="square",
            native_qk_norm_library_sha256="qk",
            native_qk_rope_library_sha256="rope",
        )
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            resident_blocks=18,
            decoded_sha256=bench.ANCHOR,
            commit="048323c272344154ae3bb99101013ea5ee4b245f",
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            native_rms_square_calls=[192, 384, 576, 768],
            native_rms_modulation_calls=[192, 384, 576, 768],
            native_qk_norm_calls=[96, 192, 288, 384],
            native_qk_rope_calls=[96, 192, 288, 384],
            native_qk_rope_mode=4,
        )
        bench.gate_phase35(previous, identity, gpu, 4)
        for change in ({"native_qk_rope_library_sha256": "other"}, {"native_qk_rope_mode": 1}, {"native_qk_rope_calls": [384]}):
            with self.assertRaises(RuntimeError):
                bench.gate_phase35(dict(previous, **change), identity, gpu, 4)

    def test_native_qk_rope(self):
        marker = "LingBot native SM70 Q/K RoPE cumulative calls: {}, mode=0\n"
        log = "".join(marker.format(n) for n in (96, 192, 288, 384))
        self.assertEqual(bench.parse_native_qk_rope(log, 0), [96, 192, 288, 384])
        for bad in ("", log.replace("288", "289"), log.replace("mode=0", "mode=1", 1)):
            with self.assertRaises(RuntimeError):
                bench.parse_native_qk_rope(bad, 0)

    def test_phase34_rope_control(self):
        identity = dict(
            workload="test",
            timing_only=False,
            cpu_affinity=[0],
            boot_id="test",
            native_combine_library_sha256="combine",
            native_modulation_library_sha256="mod",
            native_rms_modulation_library_sha256="rms",
            native_rms_square_library_sha256="square",
            native_qk_norm_library_sha256="qk",
        )
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            resident_blocks=18,
            decoded_sha256=bench.ANCHOR,
            commit="a389dd169f6350b21c5fd40db7d4835e0472cfb4",
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            native_rms_square_calls=[192, 384, 576, 768],
            native_rms_modulation_calls=[192, 384, 576, 768],
            native_qk_norm_calls=[96, 192, 288, 384],
        )
        bench.gate_phase34(previous, identity, gpu)
        for change in ({"native_qk_norm_library_sha256": "other"}, {"native_qk_norm_calls": [384]}, {"workload": "wrong"}):
            with self.assertRaises(RuntimeError):
                bench.gate_phase34(dict(previous, **change), identity, gpu)

    def test_native_qk_norm(self):
        marker = "LingBot native SM70 Q/K norm cumulative calls: {}\n"
        log = "".join(marker.format(n) for n in (96, 192, 288, 384))
        self.assertEqual(bench.parse_native_qk_norm(log), [96, 192, 288, 384])
        for bad in ("", log.replace("288", "289"), log + marker.format(480)):
            with self.assertRaises(RuntimeError):
                bench.parse_native_qk_norm(bad)

    def test_attention_metadata_bypass(self):
        marker = "LingBot skipped attention metadata cumulative calls: {}\n"
        log = "".join(marker.format(n) for n in (48, 96, 144, 192))
        self.assertEqual(bench.parse_attention_metadata(log), [48, 96, 144, 192])
        for bad in (log.replace("144", "143"), log + marker.format(240), ""):
            with self.assertRaises(RuntimeError):
                bench.parse_attention_metadata(bad)

    def test_phase32_metadata_control(self):
        identity = dict(
            workload="test",
            timing_only=False,
            cpu_affinity=[0],
            boot_id="test",
            native_combine_library_sha256="combine",
            native_modulation_library_sha256="mod",
            native_rms_modulation_library_sha256="rms",
            native_rms_square_library_sha256="square",
        )
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            resident_blocks=18,
            decoded_sha256=bench.ANCHOR,
            commit="ef3e41e09226bf9d89c0f81b419a7d621f972d15",
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            native_rms_square_calls=[192, 384, 576, 768],
            native_rms_modulation_calls=[192, 384, 576, 768],
        )
        bench.gate_phase32(previous, identity, gpu)
        for change in ({"native_rms_square_library_sha256": "other"}, {"native_rms_modulation_calls": [768]}, {"native_rms_square_calls": []}, {"workload": "wrong"}):
            with self.assertRaises(RuntimeError):
                bench.gate_phase32(dict(previous, **change), identity, gpu)

    def test_default_v100_performance(self):
        folder = bench.ROOT / "configs/lingbot_video"
        preset = json.loads((folder / "lingbot_video_v100_performance.json").read_text())
        validated = json.loads((folder / "lingbot_video_v100_phase62_auto.json").read_text())
        self.assertEqual(preset, dict(validated, lingbot_reference_resident_blocks=0))
        self.assertTrue(preset["lingbot_reference_auto_residency"])

    def test_frozen_config(self):
        config = json.loads((bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase11.json").read_text())
        config["lingbot_vae_fp16_conv3d"] = True
        control = bench.candidate_config(config, 12, False)
        candidate = bench.candidate_config(config, 14, False)
        self.assertEqual({key for key in control if candidate[key] != control[key]}, {"lingbot_reference_resident_blocks"})
        self.assertEqual(bench.fingerprint(control, {}), bench.fingerprint(candidate, {}))
        packed = bench.candidate_config(config, 12, False, packed=True)
        self.assertEqual(packed.pop("lingbot_reference_packed_staging"), True)
        self.assertEqual(packed, control)
        self.assertNotEqual(bench.fingerprint(control, {}), bench.fingerprint(bench.candidate_config(config, 14, True), {}))
        config["infer_steps"] = 3
        with self.assertRaises(ValueError):
            bench.candidate_config(config, 12, False)

    def test_request(self):
        request = {"size": [480, 832], "num_frames": 49, "seed": 20261226, "negative_prompt": "", "prompt": "exact\njson"}
        self.assertEqual(bench.phase12_request("prefix Effective request: " + json.dumps(request) + "\nmore"), request)
        request["num_frames"] = 17
        with self.assertRaises(ValueError):
            bench.phase12_request("Effective request: " + json.dumps(request))

    def test_memory_gate(self):
        identity = {"commit": "a", "boot_id": "test"}
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(identity, accepted=True, resident_blocks=12, decoded_sha256=bench.ANCHOR, gpu_uuid="GPU-test", gpu_total_mib=32768, driver_peak_used_mib=25000, peak_reserved_mib=24500)
        bench.gate_candidate(12, None, identity, gpu)
        bench.gate_candidate(14, previous, identity, gpu)
        bench.gate_candidate(14, dict(previous, driver_peak_used_mib=29000), identity, gpu)
        for changed in (
            {"driver_peak_used_mib": 31778},
            {"peak_reserved_mib": 31000},
            {"accepted": False},
            {"diagnostic_timing_not_comparable": True},
            {"decoded_sha256": "bad"},
            {"boot_id": "other"},
            {"resident_blocks": 10},
        ):
            with self.assertRaises(RuntimeError):
                bench.gate_candidate(14, dict(previous, **changed), identity, gpu)
        with self.assertRaises(RuntimeError):
            bench.gate_candidate(16, previous, identity, gpu)

    def test_native_same_count_gate(self):
        identity = dict(workload="test", timing_only=False, cpu_affinity=[0], boot_id="test")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            resident_blocks=16,
            decoded_sha256=bench.ANCHOR,
            commit="a266550ba97271fed7109a94832254e00632b118",
            gpu_uuid="GPU-test",
            gpu_total_mib=32768,
            driver_peak_used_mib=30002,
        )
        bench.gate_native_combine(previous, identity, gpu)
        for changed in ({"resident_blocks": 14}, {"accepted": False}, {"workload": "other"}, {"commit": "other"}, {"gpu_uuid": "other"}):
            with self.assertRaises(RuntimeError):
                bench.gate_native_combine(dict(previous, **changed), identity, gpu)

    def test_native_residency_progression(self):
        identity = dict(commit="a" * 40, workload="native", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            decoded_sha256=bench.ANCHOR,
            resident_blocks=16,
            gpu_uuid="GPU-test",
            gpu_total_mib=32768,
            driver_peak_used_mib=29782,
            peak_reserved_mib=26990,
        )
        bench.gate_candidate(18, previous, identity, gpu)
        for changed in ({"native_combine_library_sha256": "other"}, {"workload": "reference"}, {"driver_peak_used_mib": 31000}):
            with self.assertRaises(RuntimeError):
                bench.gate_candidate(18, dict(previous, **changed), identity, gpu)

    def test_vae_cache_same_count_gate(self):
        identity = dict(workload="native", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            accepted=True,
            decoded_sha256=bench.ANCHOR,
            resident_blocks=18,
            commit="fc8055a3d8b9e3f1d3b9cdf0dec6b56fd434cf37",
            gpu_uuid="GPU-test",
            gpu_total_mib=32768,
        )
        bench.gate_vae_cache_trim(previous, identity, gpu)
        for changed in ({"resident_blocks": 16}, {"native_combine_library_sha256": "other"}, {"workload": "other"}, {"accepted": False}, {"commit": "other"}):
            with self.assertRaises(RuntimeError):
                bench.gate_vae_cache_trim(dict(previous, **changed), identity, gpu)

    def test_vae_boundary_parser(self):
        def line(stage, used, allocated, reserved):
            return f"LingBot VAE cache boundary: stage={stage}, driver_used_mib={used}, allocated_mib={allocated}, reserved_mib={reserved}, peak_allocated_mib=29000, peak_reserved_mib=29500\n"

        log = line("before_trim", 30000, 1000, 29500) + "LingBot pre-VAE cache trim: seconds=0.125000\n"
        log += line("after_trim", 1800, 1000, 1200) + line("after_decode", 12000, 2000, 11000)
        result = bench.parse_vae_cache_boundary(log)
        self.assertEqual(result["cache_trim_s"], 0.125)
        self.assertEqual(result["vae_boundary_memory"]["after_trim"]["driver_used_mib"], 1800)
        self.assertEqual(result["vae_boundary_memory"]["after_decode"]["peak_reserved_mib"], 29500)
        with self.assertRaises(RuntimeError):
            bench.parse_vae_cache_boundary(log.replace("after_decode", "after_trim"))

    def test_double_host_same_count_gate(self):
        identity = dict(workload="trimmed", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(identity, accepted=True, decoded_sha256=bench.ANCHOR, resident_blocks=18, commit="4a4b9fc26f7b477b2933921f5c91cd98eda989b0", gpu_uuid="GPU-test", gpu_total_mib=32768)
        bench.gate_double_host(previous, identity, gpu)
        qkv_control = dict(previous, commit="b834a17c35d906c3b2dd7251f78d08e57fd1ee5c")
        bench.gate_double_host(qkv_control, identity, gpu, control_phase="16a")
        text_control = dict(qkv_control, commit="89fea0a73d4985795965720050e60c3b16baabbd")
        bench.gate_double_host(text_control, identity, gpu, control_phase="17a")
        vae_control = dict(text_control, commit="c772ddd659fac3009b0b8da5ea048535d7f365cb")
        bench.gate_double_host(vae_control, identity, gpu, control_phase="18")
        with self.assertRaises(RuntimeError):
            bench.gate_double_host(text_control, identity, gpu, control_phase="18")
        with self.assertRaises(RuntimeError):
            bench.gate_double_host(qkv_control, identity, gpu, control_phase="17a")
        with self.assertRaises(RuntimeError):
            bench.gate_double_host(previous, identity, gpu, control_phase="16a")
        for changed in ({"resident_blocks": 16}, {"native_combine_library_sha256": "other"}, {"workload": "other"}, {"accepted": False}):
            with self.assertRaises(RuntimeError):
                bench.gate_double_host(dict(previous, **changed), identity, gpu)

    def test_launcher_only_revision(self):
        old, new = "a" * 40, "b" * 40
        with patch.object(bench, "command", side_effect=[old, "scripts/lingbot_video/benchmark_v100_residency.py\ndocs/lingbot_v100_performance.md"]):
            self.assertTrue(bench.same_inference_revision(old, new))
        with patch.object(bench, "command", side_effect=[old, "lightx2v/models/networks/lingbot_video/infer/reference_prefetch.py"]):
            self.assertFalse(bench.same_inference_revision(old, new))
        with patch.object(bench, "command", return_value="c" * 40):
            self.assertFalse(bench.same_inference_revision(old, new))
        self.assertFalse(bench.same_inference_revision("not-a-sha", new))
        config = json.loads((bench.ROOT / "configs/lingbot_video/lingbot_video_v100_phase11.json").read_text())
        config["lingbot_vae_fp16_conv3d"] = True
        a = bench.candidate_config(config, 12, False, packed=True)
        b = bench.candidate_config(config, 14, False, packed=True)
        self.assertEqual(bench.fingerprint(a, {}), bench.fingerprint(b, {}))

    def test_log_validation(self):
        log = "eager 1CatRT (vendored kernel)\nLingBot VAE mixed precision: FP16 decoder Conv3d\nLingBot reference residency: count=14,\n"
        for label in ("Run DiT", "Run VAE Decoder", "Total Cost"):
            log += f"{label} cost 2.3 seconds\n"
        for count in (48, 34, 34, 34):
            log += f"infer_main cost 1.2 seconds\nLingBot staging profile: blocks=48, transferred={count}, process_peak_GiB=23.2, process_peak_reserved_GiB=25.5\n"
        self.assertEqual(bench.validate_log(log, 14, False)["peak_reserved_mib"], 25.5 * 1024)
        with self.assertRaisesRegex(RuntimeError, "Packed staging backend"):
            bench.validate_log(log, 14, False, packed=True)
        packed_log = log + "LingBot packed reference staging: one pinned block, two reusable device slots\n" + "LingBot packed staging profile:\n" * 4
        self.assertEqual(bench.validate_log(packed_log, 14, False, packed=True)["peak_reserved_mib"], 25.5 * 1024)
        native_log = packed_log + "LingBot native SM70 weighted combine active\n" + "".join(f"LingBot native SM70 weighted combine cumulative calls: {48 * i}\n" for i in range(1, 5))
        bench.validate_log(native_log, 14, False, packed=True, native_combine=True)
        with self.assertRaisesRegex(RuntimeError, "Native SM70 weighted combine"):
            bench.validate_log(packed_log, 14, False, packed=True, native_combine=True)
        double_log = native_log.replace("one pinned block", "two pinned blocks") + "".join(
            f"LingBot double host profile: speculative_packs={count}, host_reuse_wait_s=0.000\n" for count in (47, 33, 33, 33)
        )
        bench.validate_log(double_log, 14, False, packed=True, native_combine=True, double_host=True)
        marker = "LingBot one-way Qwen3VL text encoding active\n"
        bench.validate_log(double_log + marker, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True)
        vae_marker = "LingBot one-way VAE decode active: uploaded_MiB=100, upload_s=0.1, decode_s=1.0, release_s=0.001\n"
        bench.validate_log(double_log + marker + vae_marker, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True, vae_one_way=True)
        checkpoint_marker = "LingBot parallel checkpoint active: files=13, workers=4, threads=8, seconds=4.0, peak_rss_MiB=60000, original_threads=32, restored_threads=32\n"
        bench.validate_log(
            double_log + marker + vae_marker + checkpoint_marker, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True, vae_one_way=True, parallel_checkpoint=True
        )
        with self.assertRaisesRegex(RuntimeError, "parallel checkpoint"):
            bench.validate_log(double_log + marker + vae_marker, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True, vae_one_way=True, parallel_checkpoint=True)
        with self.assertRaisesRegex(RuntimeError, "one-way VAE"):
            bench.validate_log(double_log + marker, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True, vae_one_way=True)
        for bad_text_log in (double_log, double_log + marker * 2):
            with self.assertRaisesRegex(RuntimeError, "one-way Qwen3VL"):
                bench.validate_log(bad_text_log, 14, False, packed=True, native_combine=True, double_host=True, text_one_way=True)
        with self.assertRaisesRegex(RuntimeError, "Unexpected double host"):
            bench.validate_log(double_log.replace("speculative_packs=33", "speculative_packs=32"), 14, False, packed=True, native_combine=True, double_host=True)
        for bad in (log.replace("transferred=34", "transferred=36"), log.replace("vendored kernel", "fallback"), log.replace("process_peak_reserved_GiB", "missing")):
            with self.assertRaises(RuntimeError):
                bench.validate_log(bad, 14, False)

    def test_parallel_checkpoint_thread_restoration(self):
        log = "LingBot parallel checkpoint active: files=13, workers=4, threads=8, seconds=4.0, peak_rss_MiB=60000, original_threads=32, restored_threads=32"
        self.assertEqual(bench.parse_parallel_checkpoint(log)["restored_threads"], 32)
        for bad in (log.replace("restored_threads=32", "restored_threads=8"), log.replace("original_threads=32", "original_threads=16"), log.replace("files=13", "files=12"), log + "\n" + log):
            with self.assertRaises(RuntimeError):
                bench.parse_parallel_checkpoint(bad)

    def test_native_square_coverage(self):
        log = "\n".join(f"LingBot native SM70 RMS square cumulative calls: {n}" for n in (192, 384, 576, 768))
        self.assertEqual(bench.parse_native_square(log), [192, 384, 576, 768])
        for bad in (log.replace("768", "767"), log.splitlines()[0], log + "\n" + log):
            with self.assertRaises(RuntimeError):
                bench.parse_native_square(bad)

    def test_native_modulation_coverage(self):
        log = "\n".join(f"LingBot native SM70 modulation cumulative calls: {n}" for n in (192, 384, 576, 768))
        self.assertEqual(bench.parse_native_modulation(log), [192, 384, 576, 768])
        self.assertEqual(bench.parse_native_modulation(log.replace("SM70 modulation", "SM70 RMS modulation"), rms=True), [192, 384, 576, 768])
        with self.assertRaises(RuntimeError):
            bench.parse_native_modulation(log, rms=True)
        for bad in (log.replace("768", "767"), log.splitlines()[0], log + "\n" + log):
            with self.assertRaises(RuntimeError):
                bench.parse_native_modulation(bad)

    def test_final_modulation_probe(self):
        rows = {str(n): dict(exact=n >= 128, ms=0.1) for n in (1, 8, 16, 32, 64, 128, 256, 512, 1024)}
        step = dict(tokens=20896, width=4096, dtype="torch.float32", uniform=True, full_ms=15.0, rows=rows)

        def log(steps):
            return "\n".join("LingBot final modulation probe: " + json.dumps(s) for s in steps)

        self.assertEqual(bench.parse_final_modulation_probe(log([step] * 4))["exact_rows_all_steps"], [128, 256, 512, 1024])
        self.assertEqual(bench.parse_final_modulation_probe(log([step] * 3 + [dict(step, uniform=False)]))["exact_rows_all_steps"], [])
        with self.assertRaises(RuntimeError):
            bench.parse_final_modulation_probe(log([step] * 3))
        with self.assertRaises(RuntimeError):
            bench.parse_final_modulation_probe(log([dict(step, rows={})] * 4))

    def test_owned_checkpoint_marker(self):
        log = "LingBot owned checkpoint active: files=13, rss_kib=60000, anon_kib=55000, file_kib=5000, swap_kib=0"
        self.assertEqual(bench.parse_owned_checkpoint(log)["anon_kib"], 55000)
        for bad in (log.replace("files=13", "files=12"), log + "\n" + log):
            with self.assertRaises(RuntimeError):
                bench.parse_owned_checkpoint(bad)
        self.assertGreater(bench.process_memory(os.getpid())["VmRSS"], 0)
        self.assertEqual(bench.process_memory(2**30), {})

    def test_numa_policy_marker(self):
        self.assertEqual(bench.parse_numa_policy("policy: default\n", "default"), "default")
        interleave = "policy: interleave\ninterleavemask: 0 1 \n"
        self.assertEqual(bench.parse_numa_policy(interleave, "interleave"), "interleave")
        for log in ("policy: default\n", interleave.replace("0 1", "0"), interleave * 2):
            with self.assertRaises(RuntimeError):
                bench.parse_numa_policy(log, "interleave")

    def test_raw_host_pack_profile(self):
        first = "LingBot raw host pack profile: calls=48, minor_faults=123, major_faults=45\n"
        later = "LingBot raw host pack profile: calls=30, minor_faults=7, major_faults=0\n"
        log = first + later * 3
        self.assertEqual(bench.parse_raw_host_pack(log, 18)[0], dict(calls=48, minor_faults=123, major_faults=45))
        for bad in (first + later * 2, log.replace("calls=30", "calls=29")):
            with self.assertRaises(RuntimeError):
                bench.parse_raw_host_pack(bad, 18)

    def test_compact_residency_gate(self):
        identity = dict(workload="test", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            commit="136d90a277ef317dcfcdf751c868d3820667a73e",
            accepted=True,
            decoded_sha256=bench.ANCHOR,
            resident_blocks=18,
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            driver_peak_used_mib=26976,
            peak_reserved_mib=26530,
            compact_modulation=dict(rows=128, tokens=20896, width=12288, storage_bytes=49152, steps=4),
        )
        bench.gate_compact_residency(previous, identity, gpu)
        for change in ({"driver_peak_used_mib": 31000}, {"peak_reserved_mib": 31000}, {"compact_modulation": {}}, {"workload": "other"}, {"diagnostic_timing_not_comparable": True}):
            with self.assertRaises(RuntimeError):
                bench.gate_compact_residency(dict(previous, **change), identity, gpu)

    def test_owned_checkpoint_residency_gate(self):
        identity = dict(workload="owned", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(
            identity,
            commit="11f2707605bc86e011c73d8639e76e987c922a6e",
            accepted=True,
            decoded_sha256=bench.ANCHOR,
            resident_blocks=18,
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            driver_peak_used_mib=26976,
            peak_reserved_mib=26530,
            compact_modulation=dict(rows=128, tokens=20896, width=12288, storage_bytes=49152, steps=4),
            owned_checkpoint=dict(files=13),
        )
        bench.gate_compact_residency(previous, identity, gpu, owned=True)
        for change in ({"owned_checkpoint": {}}, {"owned_checkpoint": {"files": 12}}, {"driver_peak_used_mib": 31000}, {"workload": "unowned"}, {"commit": "136d90a277ef317dcfcdf751c868d3820667a73e"}):
            with self.assertRaises(RuntimeError):
                bench.gate_compact_residency(dict(previous, **change), identity, gpu, owned=True)
        with self.assertRaises(RuntimeError):
            bench.gate_compact_residency(previous, identity, gpu)

    def test_compact_modulation_gate_and_log(self):
        identity = dict(workload="test", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="binary")
        gpu = {"uuid": "GPU-test", "total": 32768}
        evidence = dict(steps=[{"128": True}] * 4, exact_rows_all_steps=[128, 1024], storage_bytes=[49152] * 4)
        probe = dict(
            identity,
            commit="b86b56dfce6e22d394467553fd225231aa74349d",
            accepted=True,
            diagnostic_timing_not_comparable=True,
            decoded_sha256=bench.ANCHOR,
            resident_blocks=18,
            gpu_uuid=gpu["uuid"],
            gpu_total_mib=gpu["total"],
            compact_modulation_probe=evidence,
        )
        bench.gate_compact_probe(probe, identity, gpu)
        for change in ({"workload": "other"}, {"accepted": False}, {"compact_modulation_probe": dict(evidence, steps=[{"128": False}] * 4)}):
            with self.assertRaises(RuntimeError):
                bench.gate_compact_probe(dict(probe, **change), identity, gpu)
        marker = "LingBot compact modulation active: rows=128, tokens=20896, width=12288, storage_bytes=49152\n"
        self.assertEqual(bench.parse_compact_modulation(marker * 4)["rows"], 128)
        with self.assertRaises(RuntimeError):
            bench.parse_compact_modulation(marker * 3)
        with self.assertRaises(RuntimeError):
            bench.parse_compact_modulation(marker.replace("128", "256") * 4)

    def test_compact_modulation_probe(self):
        results = {str(rows): rows >= 64 for rows in (1, 8, 16, 32, 64, 128, 256, 512, 1024)}

        def marker(values):
            return "LingBot compact modulation probe: " + json.dumps(values) + "\nLingBot compact modulation storage: bytes=49152\n"

        log = marker(results) * 3 + marker(dict(results, **{"64": False}))
        self.assertEqual(bench.parse_compact_modulation_probe(log)["exact_rows_all_steps"], [128, 256, 512, 1024])
        for bad in (marker(results) * 3, log.replace("49152", "49153"), log.replace('"16": false', '"16": 0')):
            with self.assertRaises(RuntimeError):
                bench.parse_compact_modulation_probe(bad)

    def test_broadcast_modulation(self):
        marker = "LingBot broadcast modulation active: tokens=20896, width=12288, dtype=torch.float32, verify_s=0.020000\n"
        self.assertEqual(bench.parse_broadcast_modulation(marker * 4), [dict(tokens=20896, width=12288, dtype="float32", verify_s=0.02)] * 4)
        for log in (marker * 3, marker * 5, marker.replace("12288", "2048") * 4):
            with self.assertRaises(RuntimeError):
                bench.parse_broadcast_modulation(log)

    def test_breakdown(self):
        stages = {
            name: {"calls": 48, "seconds": 0.2}
            for name in (
                "pre_attention_modulation",
                "qkv_projection",
                "qk_norm_rope",
                "attention_backend",
                "attention_out",
                "between_attention_ffn",
                "post_ffn_residual",
                "router",
                "routed_experts",
                "shared_experts",
            )
        }
        step = dict(tokens=20896, blocks=48, stages=stages)
        line = "LingBot breakdown profile: " + json.dumps(step) + "\n"
        self.assertEqual(bench.parse_breakdown(line * 4)["totals"]["qkv_projection"], {"calls": 192, "seconds": 0.8})
        with self.assertRaises(RuntimeError):
            bench.parse_breakdown(line * 3)
        stages["router"]["calls"] = 47
        with self.assertRaises(RuntimeError):
            bench.parse_breakdown(("LingBot breakdown profile: " + json.dumps(step) + "\n") * 4)

    def test_current_breakdown(self):
        stages = {
            name: {"calls": 48, "seconds": 0.2}
            for name in (
                "pre_attention_modulation",
                "qkv_projection",
                "qk_norm_rope",
                "attention_backend",
                "attention_out",
                "between_attention_ffn",
                "post_ffn_residual",
                "router",
                "expert_dispatch",
                "expert_compute",
                "expert_combine",
                "shared_projections",
                "shared_activation",
                "shared_down",
            )
        }
        step = dict(tokens=20896, blocks=48, stages=stages)
        line = "LingBot breakdown profile: " + json.dumps(step) + "\n"
        self.assertEqual(bench.parse_breakdown(line * 4, expert_detail=True)["totals"]["expert_compute"], {"calls": 192, "seconds": 0.8})
        with self.assertRaises(RuntimeError):
            bench.parse_breakdown(line * 4)
        stages.pop("shared_activation")
        with self.assertRaises(RuntimeError):
            bench.parse_breakdown(("LingBot breakdown profile: " + json.dumps(step) + "\n") * 4, expert_detail=True)

    def test_phase20_control(self):
        identity = dict(workload="test", timing_only=False, cpu_affinity=[0], boot_id="test", native_combine_library_sha256="test")
        gpu = {"uuid": "GPU-test", "total": 32768}
        previous = dict(identity, accepted=True, resident_blocks=18, decoded_sha256=bench.ANCHOR, commit="0d3fe9e50a45833bb31b4332503463624a8763a1", gpu_uuid=gpu["uuid"], gpu_total_mib=gpu["total"])
        bench.gate_double_host(previous, identity, gpu, control_phase="19b")
        for change in ({"commit": "other"}, {"diagnostic_timing_not_comparable": True}, {"workload": "other"}):
            with self.assertRaises(RuntimeError):
                bench.gate_double_host(dict(previous, **change), identity, gpu, control_phase="19b")

    def test_low_vram_is_telemetry_only(self):
        gpu = dict(name="Tesla V100", uuid="GPU-test", total=32768, used=4, limit=200, persistence="Enabled", temp=40, power=30)
        process = Mock(pid=123, returncode=0)
        process.poll.side_effect = [None, None, None, 0]
        high_samples = [dict(gpu, used=31778), dict(gpu, used=32700), dict(gpu, used=32768)]
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(bench.subprocess, "Popen", return_value=process),
            patch.object(bench, "gpu_sample", side_effect=high_samples + [gpu]),
            patch.object(bench, "gpu_pids", return_value=set()),
            patch.object(bench, "stop_process") as stop,
            patch.object(bench.time, "sleep"),
        ):
            trace = Path(path) / "telemetry"
            samples = bench.supervised_run(["mock"], Path(path) / "log", trace, gpu)
            self.assertEqual(samples, [gpu] + high_samples + [gpu])
            self.assertEqual(len(trace.read_text().splitlines()), 5)
            stop.assert_called_once_with(process)

    def test_supervision_stops_own_process(self):
        gpu = dict(name="Tesla V100", uuid="GPU-test", total=32768, used=0, limit=200, persistence="Enabled", temp=40, power=30)
        process = Mock(pid=123)
        process.poll.return_value = None
        with (
            tempfile.TemporaryDirectory() as path,
            patch.object(bench.subprocess, "Popen", return_value=process),
            patch.object(bench, "gpu_sample", return_value=dict(gpu, temp=85)),
            patch.object(bench, "gpu_pids", return_value=set()),
            patch.object(bench, "stop_process") as stop,
        ):
            with self.assertRaisesRegex(RuntimeError, "85 C"):
                bench.supervised_run(["mock"], Path(path) / "log", Path(path) / "telemetry", gpu)
            stop.assert_called_once_with(process)


if __name__ == "__main__":
    unittest.main()
