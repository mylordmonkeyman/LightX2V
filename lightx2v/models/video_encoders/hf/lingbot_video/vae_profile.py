"""Opt-in CUDA-event attribution of the real one-way decoder."""

from collections import defaultdict

import torch
from torch import nn


class VaeDecodeProfile:
    """Capture module intervals and shape metadata without retaining operands."""

    def __init__(self, model, latent):
        self.model = model
        self.latent_shape = list(latent.shape)
        self.handles = []
        self.pending = {}
        self.events = defaultdict(list)
        self.kinds = {}

    def __enter__(self):
        for name, module in self.model.named_modules():
            if name and name != "post_quant_conv" and not name.startswith("decoder"):
                continue
            kind = self.kind(name, module)
            if kind is None:
                continue
            key = name or "model"
            self.kinds[key] = kind
            self.handles.append(module.register_forward_pre_hook(self.before(key)))
            self.handles.append(module.register_forward_hook(self.after(key)))
        return self

    @staticmethod
    def kind(name, module):
        if not name or name == "decoder":
            return "total"
        if name == "post_quant_conv":
            return "post_quant"
        if isinstance(module, nn.Conv3d):
            return "conv3d"
        if isinstance(module, nn.Conv2d):
            return "conv2d"
        if name in ("decoder.mid_block", "decoder.norm_out") or name.startswith("decoder.up_blocks.") and name.count(".") == 2:
            return "decoder_stage"
        if not any(module.children()):
            return "other_leaf"
        return None

    def before(self, name):
        def hook(module, args):
            x = args[0] if args else None
            weight = getattr(module, "weight", None)
            metadata = (
                tuple(x.shape) if isinstance(x, torch.Tensor) else (),
                str(x.dtype) if isinstance(x, torch.Tensor) else "",
                tuple(weight.shape) if isinstance(weight, torch.Tensor) else (),
                str(weight.dtype) if isinstance(weight, torch.Tensor) else "",
            )
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            if name in self.pending:
                raise RuntimeError(f"Reentrant VAE profile module: {name}")
            self.pending[name] = (start, metadata)

        return hook

    def after(self, name):
        def hook(module, args, output):
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            start, metadata = self.pending.pop(name)
            shape = tuple(output.shape) if isinstance(output, torch.Tensor) else ()
            self.events[name].append((start, end, (*metadata, shape)))

        return hook

    def __exit__(self, exc_type, exc, traceback):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def report(self):
        # Called after the existing one-way decode stream synchronization.
        if self.pending:
            raise RuntimeError("Incomplete VAE module profile")
        modules = {}
        categories = defaultdict(float)
        for name, events in self.events.items():
            by_shape = {}
            total = 0.0
            for start, end, metadata in events:
                ms = start.elapsed_time(end)
                total += ms
                if metadata not in by_shape:
                    by_shape[metadata] = {
                        "input_shape": metadata[0],
                        "input_dtype": metadata[1],
                        "weight_shape": metadata[2],
                        "weight_dtype": metadata[3],
                        "output_shape": metadata[4],
                        "calls": 0,
                        "ms": 0.0,
                    }
                by_shape[metadata]["calls"] += 1
                by_shape[metadata]["ms"] += ms
            kind = self.kinds[name]
            modules[name] = {"kind": kind, "calls": len(events), "ms": total, "shapes": list(by_shape.values())}
            categories[kind] += total
        model_ms = modules["model"]["ms"]
        decoder_ms = modules["decoder"]["ms"]
        post_quant_ms = modules["post_quant_conv"]["ms"]
        return {
            "latent_shape": self.latent_shape,
            "model_ms": model_ms,
            "decoder_ms": decoder_ms,
            "post_quant_ms": post_quant_ms,
            "outside_decoder_and_post_quant_ms": model_ms - decoder_ms - post_quant_ms,
            "category_inclusive_ms": dict(categories),
            "modules": modules,
        }
