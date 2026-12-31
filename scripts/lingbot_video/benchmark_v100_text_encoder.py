"""Phase 17: real T2V prompt encoder replay; no production changes."""

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

from benchmark_v100_residency import MODEL, ROOT, assert_device, candidate_config, command, gpu_pids, gpu_sample, interrupted, phase12_request, supervised_run


def worker(out):
    import gc

    import torch
    import transformers

    from lightx2v.models.input_encoders.hf.lingbot_video.qwen3vl import LingBotVideoQwen3VLTextEncoder
    from lightx2v.utils.envs import GET_DTYPE

    config = json.loads((out / "config.json").read_text())
    request = json.loads((out / "request.json").read_text())
    prompt = request["prompt"]
    if torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("Expected SM70")
    start = perf_counter()
    encoder = LingBotVideoQwen3VLTextEncoder(config)
    model = encoder.text_encoder
    base = model.model
    language = base.language_model
    device = torch.device("cuda:0")
    report = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        model_class=type(model).__name__,
        base_class=type(base).__name__,
        language_class=type(language).__name__,
        load_s=perf_counter() - start,
        trials={},
    )

    def save():
        (out / "text-replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def module_bytes(module):
        return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))

    report["parameter_and_buffer_bytes"] = dict(full=module_bytes(model), base=module_bytes(base), language=module_bytes(language))
    if not encoder.cpu_offload or encoder.hidden_state_skip_layer is None:
        raise RuntimeError("Expected CPU-offloaded hidden-state text encoder")
    if any(p.device.type != "cpu" for p in model.parameters()):
        raise RuntimeError("Expected original CPU parameters")

    def compare(result, anchor):
        result = {key: value.detach().cpu() for key, value in result.items()}
        a, b = result["prompt_embeds"], anchor["prompt_embeds"]
        if a.shape != b.shape or a.dtype != b.dtype:
            return dict(exact=False, shape=list(a.shape), dtype=str(a.dtype))
        delta = (a.float() - b.float()).abs()
        finite = bool(torch.isfinite(a).all().item())
        return dict(
            exact=bool(torch.equal(a, b) and torch.equal(result["prompt_mask"], anchor["prompt_mask"])),
            finite=finite,
            max_abs=delta.max().item() if finite else None,
            differing_elements=int(torch.count_nonzero(delta)),
            shape=list(a.shape),
            dtype=str(a.dtype),
        )

    def replay(mode):
        stages = {}

        def stage(name, call):
            torch.cuda.synchronize()
            t = perf_counter()
            value = call()
            torch.cuda.synchronize()
            stages[name] = perf_counter() - t
            return value

        torch.cuda.reset_peak_memory_stats()
        t = perf_counter()
        target = model if mode == "full" else language
        state = None
        try:
            if mode == "text_one_way":
                # Preserve the host tensors; transfer only language parameters
                # and buffers and temporarily bind them for the base forward.
                def upload():
                    return {name: value.to(device) for name, value in list(base.named_parameters()) + list(base.named_buffers()) if name.startswith("language_model.")}

                state = stage("upload", upload)
            else:
                stage("upload", lambda: target.to(device))

            inputs = stage("inputs", lambda: encoder._build_prompt_inputs(prompt).to(device))
            kwargs = dict(inputs, output_hidden_states=True)

            def forward():
                if mode == "text_one_way":
                    return torch.func.functional_call(base, state, (), kwargs, strict=False)
                return (model if mode == "full" else base)(**kwargs)

            outputs = stage("forward", forward)

            def extract():
                embeds = outputs.hidden_states[-(encoder.hidden_state_skip_layer + 1)]
                mask = inputs["attention_mask"]
                crop = encoder._compute_crop_start()
                if crop > 0:
                    embeds, mask = embeds[:, crop:], mask[:, crop:]
                if embeds.shape[0] == 1:
                    length = int(mask[0].sum().item())
                    embeds, mask = embeds[:, :length], mask[:, :length]
                return {"prompt_embeds": embeds.to(dtype=GET_DTYPE()), "prompt_mask": mask}

            result = stage("extract", extract)
            if state is not None:
                stage("return_or_release", state.clear)
            else:
                stage("return_or_release", lambda: target.to("cpu"))
            # Match infer's cleanup while outputs are still in scope.
            stage("empty_cache", torch.cuda.empty_cache)
            stage("gc", gc.collect)
            peak = torch.cuda.max_memory_allocated() / 2**20
            elapsed = perf_counter() - t
            return result, dict(stages_s=stages, total_s=elapsed, peak_allocated_mib=peak)
        finally:
            if state is not None:
                state.clear()
            if any(t.is_cuda for t in list(model.parameters()) + list(model.buffers())):
                model.to("cpu")
            torch.cuda.synchronize()

    with torch.inference_mode():
        # Reference is the actual (unmodified) production call.
        torch.cuda.synchronize()
        start = perf_counter()
        reference = encoder.infer(prompt)
        torch.cuda.synchronize()
        report["production_first_s"] = perf_counter() - start
        anchor = {key: value.detach().cpu() for key, value in reference.items()}
        del reference
        report["anchor_shape"] = list(anchor["prompt_embeds"].shape)
        save()
        # Two rounds in reverse order to reduce order bias. Full replay
        # isolates instrumentation correctness from the candidate changes.
        modes = ("full", "text_only", "text_one_way")
        for order in (modes, modes[::-1]):
            for mode in order:
                torch.cuda.empty_cache()
                try:
                    result, record = replay(mode)
                    record.update(compare(result, anchor))
                    del result
                except Exception as exc:
                    record = dict(exact=False, error=f"{type(exc).__name__}: {exc}")
                report["trials"].setdefault(mode, []).append(record)
                print(mode, json.dumps(record), flush=True)
                save()
        reference = encoder.infer(prompt)
        report["production_final_parity"] = compare(reference, anchor)
        report["medians_s"] = {mode: statistics.median(r["total_s"] for r in rows) for mode, rows in report["trials"].items() if all(r.get("exact") and "total_s" in r for r in rows)}
        report["valid_control"] = all(r.get("exact") for r in report["trials"]["full"]) and report["production_final_parity"]["exact"]
        save()
        if not report["valid_control"]:
            raise RuntimeError("Production replay or final control failed exact parity")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase12", type=Path, default=ROOT / "reference-results/performance-phase12")
    p.add_argument("--worker", type=Path)
    args = p.parse_args()
    if args.worker is not None:
        worker(args.worker)
        return
    signal.signal(signal.SIGTERM, interrupted)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", DTYPE="FP16", SENSITIVE_LAYER_DTYPE="FP32", LORA_DTYPE="FP32", PYTHONPATH=str(ROOT))
    config = candidate_config(json.loads((args.phase12 / "config.json").read_text()), 12, False)
    config["model_path"] = MODEL
    request = phase12_request((args.phase12 / "combined.log").read_text())
    initial = gpu_sample()
    assert_device(initial)
    if gpu_pids() or initial["used"] > 1024:
        raise RuntimeError("GPU 0 not idle")
    commit = command("git", "-C", str(ROOT), "rev-parse", "HEAD")
    if command("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked files have local changes")
    out = ROOT / "reference-results" / f"performance-phase17-text-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    summary = dict(commit=commit, gpu_initial=initial, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), cpu_affinity=sorted(os.sched_getaffinity(0)), accepted=False)
    print(f"Running text encoder replay; monitor {out / 'combined.log'}", flush=True)
    try:
        samples = supervised_run([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(out)], out / "combined.log", out / "telemetry.jsonl", initial)
        summary.update(accepted=True, driver_peak_used_mib=max(s["used"] for s in samples), gpu_final=samples[-1])
    except BaseException as exc:
        summary["error"] = str(exc)
        raise
    finally:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        subprocess.run(["zip", "-qr", f"{out.name}.zip", out.name], cwd=out.parent, check=True)
        print(f"Archive: {out}.zip", flush=True)


if __name__ == "__main__":
    main()
