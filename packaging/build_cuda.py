"""Prepare the optional wheel payload on the build host, without a GPU.

Run from a checkout with numpy, scipy, nvidia-cuda-nvrtc and nvidia-cufft
installed, after building the source distribution and before building the
wheel. Without explicit targets the compiler supplies the set of
architectures supported by the native path.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo


def prepare(architectures):
    source = Path(__file__).resolve().parents[1] / "src"
    sys.path.insert(0, str(source))
    from meridian._native import kernels, runtime
    from meridian._native.driver import Compiler, abi

    paths = runtime.libraries()
    if paths is None or "nvrtc" not in paths or "nvrtc-builtins" not in paths:
        raise RuntimeError("Expected a matching CUDA compiler and FFT installation")
    root = Path(kernels.__file__).resolve().parent
    if root != source / "meridian" / "_native":
        raise RuntimeError("Expected the package in this checkout")
    if not architectures:
        lib = ct.CDLL(str(paths["nvrtc"]))
        count = ct.c_int()
        abi(lib.nvrtcGetNumSupportedArchs, ct.byref(count))
        targets = (ct.c_int * count.value)()
        abi(lib.nvrtcGetSupportedArchs, targets)
        # The asynchronous copy and byte matrix product need Ampere.
        architectures = sorted(a for a in targets if a >= 80)
        if not architectures:
            raise RuntimeError("The compiler has no compatible CUDA target")
    units = set(kernels.units())

    def _compile_arch(arch):
        dest = root / f"sm_{arch}.zip"
        worker = Compiler(arch, paths)
        try:
            entries = {kernels.binary_name(arch, u): u for u in units}
            with ZipFile(dest, "w") as archive:
                for name, unit in sorted(entries.items()):
                    archive.writestr(ZipInfo(name), worker.binary(*unit).tobytes())
        finally:
            worker.close()
        if kernels.installed(arch, units).keys() != units:
            raise RuntimeError(f"Incomplete image set for architecture {arch}")

    workers = min(len(architectures), max(1, os.cpu_count() or 1))
    if workers == 1:
        for arch in architectures:
            _compile_arch(arch)
    else:
        # Hold process-level library references across parallel threads so
        # per-worker dlclose() calls never unload shared NVRTC symbols early.
        _keep_builtins = ct.CDLL(str(paths["nvrtc-builtins"]))
        _keep_nvrtc = ct.CDLL(str(paths["nvrtc"]))
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_compile_arch, architectures))
        finally:
            del _keep_nvrtc, _keep_builtins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", nargs="*", type=int)
    prepare(parser.parse_args().arch)
