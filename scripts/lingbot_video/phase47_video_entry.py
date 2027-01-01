"""Benchmark-only entry point: bind a verified 1CatRT library in this child."""

import ctypes
import hashlib
import os
import runpy
from pathlib import Path


def main():
    path = Path(os.environ["LINGBOT_PHASE47_LIBRARY"])
    expected = os.environ["LINGBOT_PHASE47_LIBRARY_SHA256"]
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError("Phase 47 video library identity mismatch")
    from lightx2v.models.networks.lingbot_video.infer import onecat_adapter

    library = ctypes.CDLL(str(path))
    fn = library.lingbot_onecat_forward
    fn.argtypes = onecat_adapter._fn.argtypes
    fn.restype = onecat_adapter._fn.restype
    onecat_adapter._lib = library
    onecat_adapter._fn = fn
    print(f"Phase 47 video library: {digest}", flush=True)
    runpy.run_module("lightx2v.infer", run_name="__main__")


if __name__ == "__main__":
    main()
