"""Complete-shell entropy and local-mass calibration on host arrays.

Use the same exponent, entropy floor and accumulation order as
``primitives``. Row-sized cache tiles share no reductions with each
other; only their scheduling depends on the number of workers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

from . import _arrays as xp, _host


F = np.float32


def _solve(d, goal, gaussian):
    low, top = d.min(1, keepdims=True), d.max(1, keepdims=True)
    span = top - low
    has = span > 0
    unit = np.where(has, span, F(1))
    x = (d - low) / unit
    if gaussian:
        upper = np.where(top > 0, top, F(1))
        ratio = low / upper
        x *= (d / upper + ratio) / (F(1) + ratio)
        np.copyto(x, F(0), where=~has)
    # For complete rows the upper limit in the general bisection need
    # never be extended. At inverse scale 1/10 local mass is at least
    # k*exp(-0.1) >= log2(k) for k>=2. The entropy shortfall from log(k)
    # is the integral of beta*Var(x) for x in [0,1] up to beta=1/10,
    # at most 0.1**2/8 < log(k/(k-1)) for these shells (k<=256).
    lo = np.full_like(unit, math.log(1e-24 if gaussian else 1e-12))
    hi = np.full_like(unit, np.log(F(10)))
    p, tmp = np.empty_like(x), np.empty_like(x)
    for _ in range(24):
        mid = F(.5) * (lo + hi)
        np.multiply(x, -np.exp(-mid), out=p)
        np.exp(p, out=p)
        total = p.sum(1, keepdims=True)
        if gaussian:
            p /= total
            np.maximum(p, F(1e-12), out=tmp)
            np.log(tmp, out=tmp)
            p *= tmp
            total = -p.sum(1, keepdims=True)
        below = total < goal
        np.copyto(lo, mid, where=below)
        np.copyto(hi, mid, where=~below)
    mid = F(.5) * (lo + hi)
    if gaussian:
        np.multiply(x, -np.exp(-mid), out=p)
        np.exp(p, out=p)
        p /= p.sum(1, keepdims=True)
        return p
    scale = np.maximum(F(1e-30), np.exp(mid))
    sigma = np.where(has, np.clip(scale * unit, np.finfo(F).tiny, np.finfo(F).max), F(1e-30))
    np.divide(-x, scale, out=p)
    np.exp(p, out=p)
    np.maximum(p, F(1e-6), out=p)
    return p, sigma[:, 0]


def _encode(arr):
    return np.rint(np.sqrt(np.clip(arr, 0, 1)) * F(65535)).astype(np.uint16).view(np.int16)


def affinities(idx, dist, kl, step):
    n, k = idx.shape
    h0 = F(math.log(min(2 * kl, max(k - 1, 1))))
    h1 = F(math.log(min(3 * kl, max(k - 1, 1))))
    mass = F(math.log2(max(kl, 2)))
    profile = np.empty(idx.shape, np.int16)
    code, sigma = np.empty_like(profile), np.empty(n, F)
    d = dist.numpy()
    shared = np.empty((min(step, n), k), F)
    # Each floating-point tile occupies at most one MiB per worker.
    size = min((1 << 18) // k, step)

    def encode_profile(sl):
        p = _solve(d[sl], h0, True)
        p /= np.sqrt(np.sum(np.square(p, dtype='f8'), axis=1, keepdims=True)).astype(F)
        profile[sl] = _encode(p)

    def combine(sl):
        x = d[sl]
        overlap = shared[sl.start - a:sl.stop - a]
        sigma[sl] = _solve(x[:, :kl], mass, False)[1]
        top = x.max(1, keepdims=True)
        v = x / np.where(top > 0, top, F(1))
        v /= np.sqrt(np.sqrt(np.maximum(F(1e-6), overlap)))
        sharp = _solve(v[:, :kl], mass, False)[0]
        p = _solve(v, h1, True) * F(2 / 3)
        p[:, :kl] += F(1 / 3) * (sharp / sharp.sum(1, keepdims=True))
        code[sl] = _encode(p)

    threads = max(1, min(xp.get_num_threads(), (n + size - 1) // size))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(encode_profile, (slice(i, min(n, i + size)) for i in range(0, n, size))))
        for a in range(0, n, step):
            b = min(a + step, n)
            args = idx.numpy(), profile, shared
            if not _host.invoke("shared_neighbours", args, (a, b - a, k)):
                from ._cpu import _compute
                from ._kernels_cpu import shared_neighbours
                _compute(shared_neighbours, *args, a, b - a, k)
            list(pool.map(combine, (slice(i, min(i + size, b)) for i in range(a, b, size))))
    return xp.from_numpy(code), xp.from_numpy(sigma)
