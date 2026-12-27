"""The rows of a map in a tree of cells: how dense the map is around every row, and which rows are nearest to a place."""
from __future__ import annotations

import math

from . import _arrays as xp

from ._cuda import WARP
from ._opt_cuda import _get_driver, _launch_ex

_LEAF = 16                       # splitting threshold of the CPU search, in rows
_THREADS = 4 * WARP              # one warp per query, four groups of candidate keys
_SRC = r"""
using Key = long long;
constexpr unsigned full = 0xffffffffu;
// Any distance, even infinity, precedes this marker: real positions fit a signed int.
constexpr Key missing = 0x7f8000007fffffffLL;

// Match the cell calculation on CUDA. A tensor divided by a scalar is
// multiplied by its rounded reciprocal. They need not agree at a cell edge.
extern "C" __global__ void morton(const float* y, const float* low, Key* code, int n, int depth, float span) {
    const Key i = Key(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int cells = 1 << depth;
    Key value = 0;
    for (int c = 0; c < DIM; ++c) {
        double x = double(y[i * DIM + c] - low[c]) * __ddiv_rn(1.0, double(span));
        Key p = max(0LL, min(__double2ll_rz(x * cells), Key(cells - 1)));
        for (int bit = 0; bit < depth; ++bit) value |= ((p >> bit) & 1) << (DIM * bit + c);
    }
    code[i] = value;
}

// Each cell is a run of equal prefixes. The deepest one with k rows
// containing i is the deepest common prefix of any k consecutive codes
// spanning i. In a window with different endpoints, i agrees with one of
// them through their first differing bit. Moving the window towards the
// other endpoint cannot improve its prefix. Bisect on this observation.
extern "C" __global__ void density(const Key* code, const Key* order, const double* constants,
                                   float* out, int n, int k, int depth) {
    const Key i = Key(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = max(0, int(i) - k + 1), b = min(int(i), n - k), drop = depth;
    while (a <= b) {
        int left = a + (b - a) / 2;
        Key x = code[left], y = code[left + k - 1];
        int bits = 64 - __clzll(x ^ y);
        drop = min(drop, (bits + DIM - 1) / DIM);
        if (!bits) break;
        if ((code[i] >> (bits - 1)) == (x >> (bits - 1))) b = left - 1;
        else a = left + 1;
    }
    int shift = DIM * drop;
    Key prefix = code[i] >> shift;
    int lo = 0, hi = int(i);
    while (lo < hi) {
        int j = lo + (hi - lo) / 2;
        if ((code[j] >> shift) < prefix) lo = j + 1;
        else hi = j;
    }
    int first = lo;
    lo = int(i) + 1; hi = n;
    while (lo < hi) {
        int j = lo + (hi - lo) / 2;
        if ((code[j] >> shift) == prefix) lo = j + 1;
        else hi = j;
    }
    double q = constants[0] - log(double(lo - first)) - constants[1];
    double log_r2 = __dmul_rn(2.0 / DIM, q) + constants[4 + depth - drop];
    out[order[i]] = float(exp(fmin(constants[3], fmax(constants[2], log_r2))));
}

struct Box { float low[DIM], high[DIM]; };

// Each box covers one warp of consecutive rows or of consecutive boxes.
extern "C" __global__ void enclose(const float* y, Box* boxes, int n, int first, int next) {
    const Key i = Key(blockIdx.x) * blockDim.x + threadIdx.x;
    const float inf = __int_as_float(0x7f800000);
    Box b;
    for (int c = 0; c < DIM; ++c) {
        float lo = inf, hi = -inf;
        if (i < n) {
            if (next) { lo = boxes[first + i].low[c]; hi = boxes[first + i].high[c]; }
            else lo = hi = y[i * DIM + c];
        }
        for (int s = 16; s; s >>= 1) {
            lo = fminf(lo, __shfl_down_sync(full, lo, s));
            hi = fmaxf(hi, __shfl_down_sync(full, hi, s));
        }
        b.low[c] = lo; b.high[c] = hi;
    }
    if (i < n && !(i & 31)) boxes[next + (i >> 5)] = b;
}

__device__ __forceinline__ unsigned minimum(unsigned x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(full, x);
#else
    for (int s = 16; s; s >>= 1) x = min(x, __shfl_xor_sync(full, x, s));
    return x;
#endif
}

// best is ascending, one strip of 32 consecutive keys per register. Attach
// a descending strip. The first bitonic split discards the higher half,
// then merge the survivors across strips and across lanes.
template<int strips>
__device__ __forceinline__ void insert(Key (&best)[strips], Key x, int lane) {
    #pragma unroll
    for (int g = 2; g <= 32; g <<= 1) {
        #pragma unroll
        for (int s = g >> 1; s; s >>= 1) {
            Key v = __shfl_xor_sync(full, x, s);
            x = bool(lane & g) == bool(lane & s) ? max(v, x) : min(v, x);
        }
    }
    best[strips - 1] = min(best[strips - 1], x);
    #pragma unroll
    for (int h = strips >> 1; h; h >>= 1) {
        #pragma unroll
        for (int r = 0; r < strips; ++r) if (!(r & h)) {
            Key a = best[r], b = best[r + h];
            best[r] = min(a, b); best[r + h] = max(a, b);
        }
    }
    #pragma unroll
    for (int s = 16; s; s >>= 1) {
        #pragma unroll
        for (int r = 0; r < strips; ++r) {
            Key v = __shfl_xor_sync(full, best[r], s);
            best[r] = lane & s ? max(v, best[r]) : min(v, best[r]);
        }
    }
}

template<int strips>
__device__ __forceinline__ Key get(const Key (&best)[strips], int rank) {
    Key key = missing;
    #pragma unroll
    for (int r = 0; r < strips; ++r) {
        Key x = __shfl_sync(full, best[r], rank & 31);
        if (r == (rank >> 5)) key = x;
    }
    return key;
}

// Compare distances to a point and lower bounds to its box with the same
// sequence of operations: rounding preserves this inequality along every axis.
__device__ __forceinline__ unsigned squared(const float* q, const float* y, const Box* b) {
    float d = 0.f;
    for (int c = 0; c < DIM; ++c) {
        float x = b ? fmaxf(0.f, fmaxf(b->low[c] - q[c], q[c] - b->high[c])) : q[c] - y[c];
        d += x * x;
    }
    return __float_as_uint(fminf(d, __int_as_float(0x7f800000)));
}

template<int strips>
__device__ __forceinline__ void search(const float* q, const float* s, const Box* boxes, const Key* order, const int* ranks, Key* after, int* out,
                                        int m, int n, int k, int count, int width, int root, int offset) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= m) return;
    const int lane = threadIdx.x & 31;
    const float* z = (q ? q : s) + Key(i) * DIM;
    const Key before = after ? after[i] : -1;
    Key best[strips], last = missing;
    for (int r = 0; r < strips; ++r) best[r] = missing;
    // A stack of pending children, one mask per level saved in its own lane.
    // Each base-32 digit of the box index is one step down from the root.
    unsigned saved = 0, pending = full;
    int node = 0, level = root;
    for (;;) {
        const int first = node << 5, bit = (level + 1) * 5;
        const int bound = (unsigned(n - 1) >> bit) + 1, entry = first + lane;
        unsigned gap = entry < bound ? squared(z, nullptr, boxes + offset + entry) : full;
        int child = -1;
        for (;;) {
            unsigned distance = minimum((pending >> lane) & 1 ? gap : full);
            if (distance > unsigned(last >> 32)) break;
            int h = __ffs(pending & __ballot_sync(full, gap == distance)) - 1;
            // For equal distances the earliest possible row in this box
            // breaks the tie; visit nearer children before farther ones.
            if ((Key(distance) << 32 | (Key(first + h) << bit)) >= last) break;
            pending ^= 1u << h;
            if (level) { child = first + h; break; }
            int p = ((first + h) << 5) + lane;
            Key key = missing;
            if (p < n && (q || p != i)) {
                Key d = squared(z, s + Key(p) * DIM, nullptr);
                Key w = d << 32 | p;
                if (w > before) key = w;
            }
            if (__any_sync(full, key < last)) {
                insert(best, key, lane);
                last = get(best, k - 1);
            }
        }
        if (child >= 0) {
            if (lane == level) saved = pending;
            node = child; --level;
            offset -= (unsigned(n - 1) >> (5 * (level + 1))) + 1;
            pending = full;
        } else {
            if (level == root) break;
            offset += bound; ++level; node >>= 5;
            pending = __shfl_sync(full, saved, level);
        }
    }
    if (after && !lane) after[i] = last;
    Key row = q ? i : order[i];
    for (int a = 0; a < count; a += 32) {
        int col = a + lane, rank = col < count ? ranks[col] : 0;
        int j = int(get(best, rank));
        if (col < count) out[row * width + col] = int(order[j]);
    }
}

#define SEARCH(T) extern "C" __global__ void search##T(const float* q, const float* s, const Box* b, const Key* order, const int* ranks, Key* after, int* out, \
    int m, int n, int k, int count, int width, int root, int offset) { search<T>(q, s, b, order, ranks, after, out, m, n, k, count, width, root, offset); }
SEARCH(1)
SEARCH(2)
SEARCH(4)
"""


def source(dim: int) -> str:
    return f"#define DIM {dim}\n" + _SRC


def _gpu_tree(Y) -> bool:
    return Y.is_cuda and Y.dtype == xp.float32 and Y.shape[1] in (2, 3) and _get_driver() is not None


def _boxes(places):
    """Levels are packed bottom up. Each parent covers a warp of children."""
    n, dim = places.shape
    levels = [n]
    while True:
        levels.append((levels[-1] + WARP - 1) // WARP)
        if levels[-1] <= WARP:
            break
    boxes = places.new_empty((sum(levels[1:]), 2 * dim))
    first = end = 0
    for size, count in zip(levels, levels[1:]):
        _launch_ex(source(dim), b"enclose", (places, boxes), (size, first, end), (size + _THREADS - 1) // _THREADS, _THREADS)
        first, end = end, end + count
    return boxes, len(levels) - 2, first


def _column(table, c: int):
    """Where column c of a table begins."""
    if xp.is_tensor(table):
        return table[:, c:]
    from ._stream import Pointer
    return Pointer(table.device, table.data_ptr() + 4 * c)


class MapTree:
    """The rows of the map Y in the order of a tree that halves the bounding cube along every axis: the rows of any of its cells stand side by side."""

    def __init__(self, Y: xp.Tensor):
        N, dim = Y.shape
        limits = None
        if not Y.is_cuda and dim == 2 and N:
            from . import _host
            buf = Y.new_empty((4,))
            if _host.run("bounds", (Y, buf), ()):
                limits = buf
        if limits is not None:
            self.low = limits[:2]
            self.span = float((limits[2:] - self.low).max())
        else:
            self.low = Y.amin(dim=0) if N else Y.new_zeros(dim)
            self.span = float((Y.amax(dim=0) - self.low).max()) if N else 0.0
        self.depth = min(62 // max(dim, 1), 20) if self.span > 0.0 else 0               # float32 tells no finer cells apart
        code = xp.zeros(N, device=Y.device, dtype=xp.int64)
        from . import _host
        if self.depth and _gpu_tree(Y):
            _launch_ex(source(dim), b"morton", (Y.contiguous(), self.low, code), (N, self.depth, self.span), (N + _THREADS - 1) // _THREADS, _THREADS)
        elif self.depth and not (
            Y.device.type == "cpu" and _host.run("morton", (Y, self.low, code), (self.depth, self.span))
        ):
            cell = ((Y - self.low).double() / self.span * (1 << self.depth)).long().clamp_(0, (1 << self.depth) - 1)
            for bit in range(self.depth):
                for c in range(dim):
                    code |= ((cell[:, c] >> bit) & 1) << (bit * dim + c)
        self.code, self.order = code.sort(stable=True)
        self.places = Y[self.order].contiguous()
        self.boxes = _boxes(self.places) if N and _gpu_tree(Y) else None

    def radius2(self, k: int) -> xp.Tensor:
        """For every row, the squared radius of a ball of the map that holds k rows at the density around it: that of the smallest cell with at least k rows."""
        N, dim = self.places.shape
        r2 = xp.ones(N, device=self.places.device, dtype=self.places.dtype)
        if not self.span > 0.0:
            return r2
        log_ball = 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim + 1.0)
        if self.boxes is not None:
            info = xp.finfo(r2.dtype)
            span = math.log(self.span)
            logs = [2.0 * (span - level * math.log(2.0)) for level in range(self.depth + 1)]
            values = xp.tensor([math.log(k), log_ball, math.log(info.tiny), math.log(info.max), *logs],
                               device=r2.device, dtype=xp.float64)
            _launch_ex(source(dim), b"density", (self.code, self.order, values, r2),
                       (N, k, self.depth), (N + _THREADS - 1) // _THREADS, _THREADS)
            return r2
        for level in range(self.depth + 1):
            _, of_row, size = xp.unique_consecutive(self.code >> (dim * (self.depth - level)), return_inverse=True, return_counts=True)
            rows = size[of_row]
            enough = rows >= (k if level else 0)
            if not bool(enough.any()):
                break
            finfo = xp.finfo(r2.dtype)
            log_span = math.log(self.span) - level * math.log(2.0)
            log_r2 = (2.0 / dim) * (math.log(k) - xp.log(rows.double()) - log_ball) + 2.0 * log_span
            r2 = xp.where(enough, xp.exp(log_r2.clamp(math.log(finfo.tiny), math.log(finfo.max))).to(r2.dtype), r2)
        return xp.empty_like(r2).index_copy_(0, self.order, r2)

    @xp.no_grad()
    def nearest(self, Q: xp.Tensor | None, k: int, ranks: list[int] | None = None, out=None):
        """The k rows nearest to every place of Q, nearest first; of every row, itself left out, if Q is None. ranks: only these of them, counted from 0, in ascending order.
        out: where to put them, a tensor or a table in main memory that the device writes (see `_stream`)."""
        (N, dim), dev = self.places.shape, self.places.device
        M, own = (N, 1) if Q is None else (len(Q), 0)
        if Q is not None and (Q.device != dev or Q.dtype != self.places.dtype or Q.shape[1:] != (dim,)):
            raise ValueError("Queries must match the map's device, precision and dimension")
        assert k + own <= N
        ranks = list(range(k)) if ranks is None else ranks
        out = xp.empty((M, len(ranks)), device=dev, dtype=xp.int32) if out is None else out
        if not M or not k or not ranks:
            return out
        if self.boxes is not None:
            boxes, root, offset = self.boxes
            after = xp.full((M,), -1, device=dev, dtype=xp.int64) if k > _THREADS else None
            q = None if own else Q.contiguous()
            for done in range(0, k, _THREADS):
                part = min(_THREADS, k - done)
                strips = 1 << ((part - 1) // WARP).bit_length()
                there = [c for c, r in enumerate(ranks) if done <= r < done + part]
                dest = _column(out, there[0] if there else 0)
                take = xp.tensor([ranks[c] - done for c in there], device=dev, dtype=xp.int32)
                _launch_ex(source(dim), f"search{strips}".encode(), (q, self.places, boxes, self.order, take, after, dest),
                           (M, N, part, len(there), len(ranks), root, offset), (M * WARP + _THREADS - 1) // _THREADS, _THREADS)
            return out
        take = xp.tensor(ranks, device=dev, dtype=xp.int32)
        if dev.type == "cpu" and self.places.dtype == xp.float32 and dim in (2, 3):
            slack = 1e-6 * (float(self.low.abs().max()) + self.span)
            if _launch_ex(source(dim), b"nearest_in_tree", (None if own else Q.contiguous(), self.places, self.code, self.order, self.low, take, None, out),
                          (M, N, dim, k, len(ranks), len(ranks), self.depth, _LEAF, self.span, slack), (M + 127) // 128, 128):
                return out
        for a in range(0, M, step := max(1, (1 << 26) // (N * dim))):
            d = xp.cdist((self.places if own else Q)[a:a + step], self.places, compute_mode="donot_use_mm_for_euclid_dist")
            if own:
                d[xp.arange(len(d), device=dev), xp.arange(a, a + len(d), device=dev)] = float("inf")
            out[self.order[a:a + step] if own else slice(a, a + step)] = self.order[d.topk(k, largest=False).indices[:, take.long()]].to(xp.int32)
        return out
