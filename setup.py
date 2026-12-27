"""Build the optional CPU extension on Linux wheel builders.

A plain build requires no compiler. Set MERIDIAN_BUILD_HOST=1 to build
both the portable code and the ahead-of-time kernels with GCC and OpenMP.
The extension consumes PEP 3118 buffers; it does not use the NumPy ABI.
"""

from __future__ import annotations

import os
import platform
import sys

from setuptools import Extension, setup


def build_options():
    if os.environ.get("MERIDIAN_BUILD_HOST") != "1":
        return {}
    # Py_buffer is in the stable ABI starting with CPython 3.11.
    limited = sys.version_info >= (3, 11)
    flags = [
        "-std=c++20", "-O3", "-g0", "-fopenmp", "-fvisibility=hidden",
        "-fno-strict-aliasing", "-fno-math-errno", "-ffp-contract=off",
    ]
    if platform.machine() == "x86_64":
        # This is a preference, not an ISA requirement. Vector code is
        # entered only after runtime processor detection.
        flags.append("-mprefer-vector-width=512")
    extension = Extension(
        "meridian._host._accelerator",
        ["src/meridian/_host/accelerator.cpp"],
        language="c++",
        extra_compile_args=flags,
        extra_link_args=["-fopenmp"],
        define_macros=[("Py_LIMITED_API", "0x030B0000")] if limited else [],
        py_limited_api=limited,
    )
    options = {"bdist_wheel": {"py_limited_api": "cp311"}} if limited else {}
    return dict(ext_modules=[extension], options=options)


setup(**build_options())
