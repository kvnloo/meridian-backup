"""Bounded-workspace host operations for the planar particle mesh."""
from __future__ import annotations

import math

import numpy as np
from scipy import fft

from . import _host

_PACKET = 8  # float values in one AVX2 register


def _pack(kernel, workers, packed=None):
    n, m = (s - 1 for s in kernel.shape)
    if packed is None:
        packed = np.empty((n + _PACKET, m + 1), np.float32)
    if not _host.invoke("pack_spectrum", (kernel, packed), (m, n), workers):
        raise ValueError("incompatible convolution spectrum")
    return packed



def extent(y):
    if _host.available():
        out = np.empty(4, np.float32)
        if _host.invoke("bounds", (y.numpy(), out)):
            return tuple(out.tolist())
    # Reducing each strided vector on its own avoids a two-element
    # accumulator on the inner axis of every row. Keep NaNs visible.
    x, z = y.numpy().T
    return float(x.min()), float(z.min()), float(x.max()), float(z.max())


def _halo():
    """Distance beyond which changing the period costs under one float ulp.

    A spread followed by interpolation applies the cubic spline twice.
    The reciprocal squared symbol [3/(2+cos t)]**2 has coefficient
    3*(-r)**abs(j)*(abs(j)+2/sqrt(3)), r=2-sqrt(3), and l1 norm 9.
    All Green values are between 0 and 1. Wrap-around can change the
    coefficient convolution only outside the padding in either axis.
    Sum both tails of this geometric series, times 9 for the other
    axis, then add the bounds for the two axes.
    """
    r = 2 - math.sqrt(3)
    h = 0
    while True:
        q = h + 1
        tail = 3 * r**q * (q + 2 / math.sqrt(3) + r / (1 - r)) / (1 - r)
        if 2 * 2 * 9 * tail <= np.finfo(np.float32).eps:
            return h
        h += 1


_HALO = _halo()


def window(y, outside, box, limits, size, choices):
    """Smallest admissible period covering every occupied stencil.

    The sites read by the gather are exactly those written by the
    spread. Their maximum separation is the occupied width minus one.
    Columns of zeros beyond that and the inverse-spline halo need not
    be transformed. The physical lattice and the direct pairs do not
    change. A saved potential for arbitrary trial sites uses every site.
    """
    if outside is not None:
        live = y.numpy()[~outside.numpy()]
        if not len(live):
            return (size, size), (0, 0)
        x, z = live.T
        limits = x.min(), z.min(), x.max(), z.max()
    bx, by, h = box.numpy()
    inv = np.float32(1) / h

    def axis(origin, low, high):
        # Offsets -1,0,1,2 plus a line on each side for FP rounding.
        start = max(0, int((np.float32(low) - origin) * inv) - 2)
        end = min(size, int((np.float32(high) - origin) * inv) + 4)
        need = end - start + _HALO
        length = next((g for g in choices if need <= g < size), size)
        return length, min(start, size - length)

    rows, i = axis(bx, limits[0], limits[2])
    cols, j = axis(by, limits[1], limits[3])
    return (rows, cols), (i, j)


def tail_bounds(y, start, budget):
    """All remaining extremal ranks the box planner can afford.

    Its lower bound 2*n*N on the work increases as the current best
    decreases. One partition therefore covers every affordable trial.
    """
    N = len(y)
    ranks = []
    n = start
    while n <= N // 64 and 2 * n * N < budget:
        ranks.append(n)
        n *= 2
    positions = np.array(ranks + [N - 1 - i for i in ranks], dtype=np.intp)
    x = y.numpy().T.copy()
    x.partition(np.sort(positions), axis=1)
    edges = x[:, positions].T.tolist()
    return dict(zip(ranks, zip(edges, edges[len(ranks):])))


def green(shape, squared, spacing, order, decay, *, storage=None):
    """Build directly in cosine-transform order with one bounded tile.

    The kernel only depends on the squared radius. Generating the two
    axes in the opposite order removes a grid-sized transpose and leaves
    exactly the same float32 powers and range correction.
    """
    m, n = shape
    out = np.empty((n + 1, m + 1), dtype=np.float32) if storage is None else storage[:n + 1]
    height = max(1, (1 << 18) // (m + 1))  # 1 MiB per float32 tile
    h2, exponent = np.float32(spacing * spacing), np.float32(-order)
    for i in range(0, n + 1, height):
        block = out[i:i + height]
        start = squared[i:i + len(block), None]
        np.add(start, squared[None, :m + 1], out=block)
        block *= h2
        block += np.float32(1)
        if decay:
            z = np.float32(-decay) * block
            factor = -np.expm1(z) if order == 1 else 1 - np.exp(z) * (1 - z)
        np.power(block, exponent, out=block)
        if decay:
            block *= factor
    return out.T


def spectrum(values, sharpen, workers, other=None, *, consume=False):
    """The quarter spectrum of a doubly even convolution.

    Each unnormalized type-I cosine transform is exactly the Fourier
    transform of the even extension. Keep the nonredundant frequencies
    only, in the order used by the transposed strips below.
    """
    source = values.T if consume else values.T.copy()
    data = fft.dctn(source, type=1, overwrite_x=True, workers=workers)
    data *= sharpen[None, :]
    data *= (sharpen if other is None else other)[:, None]
    return data


def _bands(total, limit, workers):
    """Complete SIMD packets per worker followed by a single remainder.

    PocketFFT can round the same complex butterfly differently in a
    scalar tail. Splitting an odd number of independent lines among
    workers creates a different set of tails. Give each worker a multiple
    of 16 lines (a 512-bit packet of single-precision values) and execute
    the remaining lines as a single batch, including the final partial
    packet. The same lines are then scalar for every worker count.
    """
    workers = min(workers, max(1, limit // 16))
    grain = 16 * workers
    width = limit // grain * grain
    a = 0
    if width:
        b = total // grain * grain
        for i in range(0, b, width):
            yield i, min(i + width, b), workers
        a = b
    for i in range(a, total, limit):
        yield i, min(i + limit, total), 1


class Mesh:
    """Scratch for one force evaluation, reusable at every coarser scale.

    All sources and interpolation sites lie in [0,M) x [0,N). Pad a
    strip at a time: after the first real FFT keep M rows of N+1 complex
    values. For each band of frequencies transpose into contiguous lines,
    pad, convolve, and return just the M live rows. This is the original
    zero-padded linear convolution, not a smaller periodic cell.

    The returned real grids borrow this storage until the next spread.
    """

    def __init__(self):
        self.storage = None
        self.start = self.pending = 0
        self.strips = [None, None]

    def _space(self, size):
        if self.storage is None or self.storage.size < size:
            self.storage = None
            self.storage = np.empty(size, np.complex64)

    def _field(self, index, rows, width):
        begin = self.start + index * rows * width
        return self.storage[begin:begin + rows * width].reshape(rows, width)

    def begin(self, rows, cols, two_filters, save_first):
        """Size one slab from the overlapping lifetimes of both densities.

        In a two-filter pass, two full complex spectra are live at once.
        When both trial images must survive, only the real rectangle at
        the start of the first field remains live during the second FFT.
        Round its size up to the next whole complex word, never down.
        """
        self.start = 0
        self.pending = (rows * cols + 1) // 2 if save_first else 0
        packet = _host.invoke("fourier_support", (), (rows, cols))
        size = rows * (cols + (_PACKET if packet else 1))
        self._space(size + max(size if two_filters else 0, self.pending))

    @staticmethod
    def _reserve(pool, index, n, m):
        if pool[index] is None or pool[index].size < n * m:
            pool[index] = None
            pool[index] = np.empty(n * m, np.complex64)
        return pool[index][:n * m].reshape(n, m)

    def retain(self, live):
        """Pin the real part for the next pass, or detach the final slab."""
        if self.pending:
            self.start, self.pending = self.pending, 0
        else:
            live.append(self.storage)
            self.storage = None
            self.start = 0

    def recycle(self, live):
        for storage in live:
            if self.storage is None or self.storage.size < storage.size:
                self.storage = storage
        live.clear()

    def prepare(self, shape, squared, spacing, order, decay, sharpen, workers):
        """Use one allocation through radius, cosine transform and packet packing."""
        m, n = shape
        storage = None
        if _host.invoke("fourier_support", (), (m, n), workers):
            storage = np.empty((n + _PACKET, m + 1), np.float32)
        values = green(shape, squared, spacing, order, decay, storage=storage)
        kernel = spectrum(values, sharpen(m), workers, sharpen(n), consume=True)
        return kernel if storage is None else _pack(kernel, workers, storage)

    def _packet(self, index, m, n):
        storage = self._field(index, m, n + _PACKET).view(np.float32)
        image = storage.ravel()[:m * n].reshape(m, n)
        return storage, image

    def _apply(self, rho, kernel, second, workers, slot=0):
        m, n = rho.shape
        primary, p = self._packet(slot, m, n)
        if not np.shares_memory(p, rho):
            p[:] = rho
        extra, q = self._packet(1, m, n) if second is not None else (None, None)

        def packed(k):
            if k is None or k.shape == (n + _PACKET, m + 1):
                return k
            if k.shape != (n + 1, m + 1):
                raise ValueError("incompatible convolution dimensions")
            return _pack(k, workers)

        args = primary, extra, packed(kernel), packed(second)
        if not _host.invoke("convolve", args, (m, n), workers):
            raise ValueError("incompatible convolution buffers")
        return (p,) if extra is None else (p, q)

    def density(self, rows, cols=None, slot=0):
        cols = rows if cols is None else cols
        packet = _host.invoke("fourier_support", (), (rows, cols))
        pitch = cols + (_PACKET if packet else 1)
        self._space(self.start + (slot + 1) * rows * pitch)
        field = self._field(slot, rows, pitch)
        rho = field.view(np.float32).ravel()[:rows * cols].reshape(rows, cols)
        rho.fill(0)
        return rho

    @staticmethod
    def real(field):
        rows, width = field.shape
        n = width - 1
        return field.ravel().view(np.float32)[:rows * n].reshape(rows, n)

    def convolve(self, rho, kernel, second, workers, slot=0):
        m, n = rho.shape
        count = 1 if second is None else 2
        packet = _host.invoke("fourier_support", (), (m, n), workers)
        if slot and (not packet or second is not None):
            raise ValueError("a secondary input needs its own one-filter packet")
        self._space(self.start + (count + slot) * m * (n + (_PACKET if packet else 1)))
        if packet:
            return self._apply(rho, kernel, second, workers, slot)
        from ._cpu import _compute
        from ._host.portable import _filter, _transpose

        # At most 16 MiB per transform strip, independent of map size.
        width = min(n + 1, max(1, (1 << 21) // (2 * m)))
        height = min(m, max(1, (1 << 21) // (2 * n)))
        fields = [self._field(i, m, n + 1) for i in range(count)]
        strips = [self._reserve(self.strips, i, width, 2 * m) for i in range(count)]
        # Expand in reverse order so a complex output never overwrites an
        # unread real input. Invert in forward order for the same reason.
        bands = list(_bands(m, height, workers))
        for a, b, threads in reversed(bands):
            fields[0][a:b] = fft.rfft(rho[a:b], n=2 * n, workers=threads)
        for a, b, threads in _bands(n + 1, width, workers):
            x = strips[0][:b-a]
            _compute(_transpose, fields[0][:, a:b], x[:, :m])
            x[:, m:] = 0
            f = fft.fft(x, overwrite_x=True, workers=threads)
            for j in range(count - 1, -1, -1):
                y = strips[j][:b-a] if j else f
                _compute(_filter, f, (second if j else kernel)[a:b], y)
                z = fft.ifft(y, overwrite_x=True, workers=threads)
                _compute(_transpose, z[:, :m], fields[j][:, a:b])
        for field in fields:
            grid = self.real(field)
            for a, b, threads in bands:
                grid[a:b] = fft.irfft(field[a:b], n=2 * n, workers=threads)[:, :n]
        return tuple(map(self.real, fields))
