"""Row-to-patch distance correlation on the device: the global-order force of `optimize_all_rows`."""
from __future__ import annotations

import math

from . import _arrays as xp

from ._opt_cuda import _launch_ex
from ._population import _normalize_b_rows, compute_patch_moments_x

_BINS = 1 << 14
_WARP = 64.0

_SRC = r"""
extern "C" __global__ void patch_pull(const float2* __restrict__ Y, const float4* __restrict__ patch,
    const unsigned char* __restrict__ code, const long long* __restrict__ base,
    const int* __restrict__ comp_row, const int* __restrict__ first,
    const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight,
    float* __restrict__ out, double* __restrict__ sums, const int N, const float b2, const float root, int parts, int nc) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    const unsigned mask = __ballot_sync(0xffffffffu, i < N);
    if (i >= N) return;
    const int c = comp_row ? comp_row[i] : 0;
    if (c < 0) return;
    const unsigned char* at = code + base[blockIdx.x] + threadIdx.x * 4;
    const float lo = decode[2 * c], step = decode[2 * c + 1];
    const float r0 = sqrtf(b2), a0 = sqrtf(r0);
    const float mean_T = fit[3 * c], slope = fit[3 * c + 1] / root, mean_a = root * (fit[3 * c + 2] + a0) - a0;
    const float2 y = Y[i];
    const int begin = first[c], n = first[c + 1] - begin;
    float gx = 0.f, gy = 0.f, s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll 2
    for (int block = 0; block < n; block += 4) {
        unsigned cs = *(const unsigned*)(at + 256LL * block);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            int j = block + jj;
            if (j >= n) continue;
            float4 z = patch[begin + j];
            float dx = y.x - z.x, dy = y.y - z.y, e = fmaxf(dx * dx + dy * dy + z.z, 0.f);
            float r = sqrtf(e + b2), sr = sqrtf(r), a = e / ((r + r0) * (sr + a0)), w = z.w;
            float T = lo + step * (float)((cs >> (8 * jj)) & 255u);
            float g = -0.5f * w * (T - mean_T - slope * (a - mean_a)) / (sr * r);
            gx += g * dx; gy += g * dy;
            s0 += w * a; s1 += w * a * a; s2 += w * T; s3 += w * T * a;
        }
    }
    const float m = (weight ? weight[i] : 1.f) / (float)N;
    out[2 * i] += m * gx; out[2 * i + 1] += m * gy;
    double partial[4] = {s0, s1, s2, s3};
    if (comp_row) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) atomicAdd(sums + 4LL * (nc * (blockIdx.x % parts) + c) + b, partial[b]);
    } else {
        int lane = threadIdx.x % 32;
        #pragma unroll
        for (int k = 16; k; k /= 2) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                double other = __shfl_down_sync(mask, partial[b], k);
                if (lane + k < __popc(mask)) partial[b] += other;
            }
        }
        if (!lane) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) sums[4 * (i / 32) + b] = partial[b];
        }
    }
}
extern "C" __global__ void patch_change(const float2* __restrict__ A, const float2* __restrict__ B, const int* __restrict__ row, const float2* __restrict__ Z, const float* __restrict__ var,
    const float* __restrict__ q, const unsigned char* __restrict__ code, const long long* __restrict__ base, const int* __restrict__ comp_row, const int* __restrict__ first,
    const int* __restrict__ member, const float* __restrict__ decode, const float* __restrict__ fit, const float* __restrict__ weight, float* __restrict__ out, const int n_row, const float b2, const float root) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_row) return;
    const int i = row[r], c = comp_row ? comp_row[i] : 0;
    if (c < 0) return;
    const unsigned char* at = code + base[i / 256] + 4 * (i % 256);
    const float lo = decode[2 * c], step = decode[2 * c + 1], mean_T = fit[3 * c], slope = fit[3 * c + 1] / root;
    const float mean = root * (fit[3 * c + 2] + sqrtf(sqrtf(b2)));
    const int begin = first[c], n = first[c + 1] - begin;
    float s = 0.f;
    for (int m = 0; m < n; ++m) {
        const int l = member[begin + m];
        const float ax = A[r].x - Z[l].x, ay = A[r].y - Z[l].y, bx = B[r].x - Z[l].x, by = B[r].y - Z[l].y;
        const float a = sqrtf(sqrtf(fmaxf(ax * ax + ay * ay + var[l], 0.f) + b2)), b = sqrtf(sqrtf(fmaxf(bx * bx + by * by + var[l], 0.f) + b2));
        const float T = lo + step * (float)at[256LL * (m & -4) + (m & 3)] - mean_T;
        s -= q[l] * (b - a) * (T - 0.5f * slope * (a + b - 2.f * mean));
    }
    out[r] += (weight ? weight[i] : 1.f) * s;
}
extern "C" __global__ void regress(const double* __restrict__ m, const double* __restrict__ n_row, float* __restrict__ fit, const int nc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    const double inv = 1.0 / n_row[c], ma = m[4 * c] * inv, ma2 = m[4 * c + 1] * inv, mT = m[4 * c + 2] * inv, mTa = m[4 * c + 3] * inv;
    const double spread = ma2 - ma * ma;
    fit[3 * c] = (float)mT;
    fit[3 * c + 1] = spread <= 1e-10 * fmax(ma2, 1e-24) ? 0.f : (float)((mTa - mT * ma) / spread);
    fit[3 * c + 2] = (float)ma;
}
"""



_CHANGES = r"""
constexpr int OFFERS=COUNT_OFFERS;
extern "C" __global__ void changes(const float2* __restrict__ A, const float2* __restrict__ steps,
    const long long* __restrict__ own, const int* __restrict__ rank,
    const float2* __restrict__ Z, const float* __restrict__ var,
    const float* __restrict__ q, const unsigned char* __restrict__ code, const long long* __restrict__ base,
    const int* __restrict__ comp_row, const int* __restrict__ first,
    const int* __restrict__ member, const float* __restrict__ decode, const float* __restrict__ fit,
    const float* __restrict__ weight, float* __restrict__ out,
    const int n_row, const int n, const int pieces, const float b2, const float root) {
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n_row) return;
    const int r=rank[i];
    if (r<0) return;
    const int c=comp_row ? comp_row[i] : 0;
    if (c<0) return;
    const unsigned char* at=code+base[i/256]+4*(i%256);
    const float lo=decode[2*c], step=decode[2*c+1];
    const float mean_T=fit[3*c], slope=fit[3*c+1]/root, mean=root*(fit[3*c+2]+sqrtf(sqrtf(b2)));
    const int begin=first[c], count=first[c+1]-begin;
    float2 B[OFFERS];
    float sum[OFFERS]={};
    #pragma unroll
    for(int t=0;t<OFFERS;t++) {
        const float2 d=steps[(long long)t*pieces+own[r]];
        B[t]=make_float2(__fadd_rn(A[r].x,d.x),__fadd_rn(A[r].y,d.y));
    }
    for (int m=0;m<count;m+=4) {
        const unsigned cs=*(const unsigned*)(at+256LL*m);
        #pragma unroll 1
        for (int j=0;j<4 && m+j<count;j++) {
            const int l=member[begin+m+j];
            const float ax=A[r].x-Z[l].x, ay=A[r].y-Z[l].y;
            const float a=sqrtf(sqrtf(fmaxf(ax*ax+ay*ay+var[l],0.f)+b2));
            const float T=lo+step*(float)((cs>>(8*j))&255u)-mean_T;
            #pragma unroll
            for(int t=0;t<OFFERS;t++) {
                const float bx=B[t].x-Z[l].x, by=B[t].y-Z[l].y;
                const float b=sqrtf(sqrtf(fmaxf(bx*bx+by*by+var[l],0.f)+b2));
                sum[t]-=q[l]*(b-a)*(T-0.5f*slope*(a+b-2.f*mean));
            }
        }
    }
    #pragma unroll
    for(int t=0;t<OFFERS;t++) out[(long long)t*n+r]+=(weight?weight[i]:1.f)*sum[t];
}
"""


def _code_blocks(row, size):
    """Byte width of each consecutive 256-row CUDA block, padded to words."""
    width = xp.zeros((len(row) + 255) // 256 * 256, device=row.device, dtype=xp.int32)
    width[:len(row)] = xp.where(row >= 0, size[row.clamp_min(0).long()], 0)
    return ((width.view(-1, 256).amax(1).long() + 3) // 4) * (256 * 4)


def code_bytes(levels, n, patches):
    """Budget all encoded levels; patches of zero mass can only reduce it."""
    needed = 0
    for level in levels:
        if not level["n_comp"]:
            continue
        row, patch = level["cp"], level["cl"]
        if row is None:
            needed += ((n + 255) // 256 * 256) * ((patches + 3) // 4 * 4)
        else:
            size = xp.bincount(patch[patch >= 0], minlength=int(level["n_comp"]))
            needed += int(_code_blocks(row, size).sum())
    return needed


class PatchTargets:
    """Standardised targets of every level of the global-order hierarchy, built once and reused in every epoch."""

    @xp.no_grad()
    def __init__(self, X, lm_idx, B_vals, L, w_iso, levels, D_init=None, alpha_pt=None, b2=1.0, block=1 << 22):
        from ._stream import Rows
        self.pool = X.pool if isinstance(X, Rows) else None
        self.N, self.L, self.b2, self.root = len(X), int(L), float(b2), 1.0
        self.is_cuda = X.device.type == "cuda"
        # The host loops over the selected component columns in cache-sized
        # tiles. The device uses its own launch-sized blocks.
        step = max(1, (block if self.is_cuda else min(block, 1 << 20)) // self.L)
        self.sums = None if self.is_cuda else xp.empty((self.N, 4), device=X.device)
        dist, q = self._input_distances(X, lm_idx, B_vals, float(w_iso), D_init, alpha_pt, step)
        self.levels = [self._encode(dist, q, lv, step) for lv in levels if lv["n_comp"] > 0]

    def rescaled(self, factor: float) -> None:
        self.root *= factor ** 0.5

    def _input_distances(self, X, lm_idx, B_vals, w_iso, D_init, alpha_pt, step):
        N, L, dev = self.N, self.L, X.device
        if self.is_cuda:
            from ._target_builder import input_moments
            z, v, q = input_moments(X, lm_idx, B_vals, L)
        else:
            z, v, q = compute_patch_moments_x(X, lm_idx, B_vals, L)
        mu = z.float().mean(0, keepdim=True)
        zc = (z.float() - mu).contiguous()
        z2 = zc.square().sum(1) + v.float()
        _distance = _mm = None
        if not self.is_cuda:
            from ._host.ops import center_distances as _distance, mm_bt as _mm

        def radius(x):
            if xp.native() and x.is_cuda and x.dtype == xp.float32:
                from ._native.products import center_distances
                return center_distances(x, zc, x.square().sum(1), z2, kind="target")
            if _distance is not None:
                return _distance(x, zc, z2, root=True)
            return xp.addmm(z2, x, zc.T, alpha=-2.0).add_(x.square().sum(1, keepdim=True)).clamp_min_(0.0).sqrt_()

        if D_init is None or alpha_pt is None:
            def dist(a):
                x = X[a:a + step] - mu
                return radius(x), 1.0 - w_iso
            return dist, q
        idx, B = lm_idx.long(), _normalize_b_rows(B_vals)
        qs = xp.where(q > 0.0, q, xp.ones_like(q))
        P = xp.zeros(L * L, device=dev, dtype=xp.float64)
        for a in range(0, N, step):
            i, b = idx[a:a + step], B[a:a + step]
            P.index_add_(0, (i[:, :, None] * L + i[:, None]).reshape(-1), (b[:, :, None] * b[:, None] / N).reshape(-1))
        if _mm is None:
            d2 = (D_init.double().square() @ (P.view(L, L) / qs[:, None]).T).contiguous()
        else:
            d2 = _mm(D_init.double().square(), (P.view(L, L) / qs[:, None]).contiguous()).contiguous()
        a_patch = xp.zeros(L, device=dev, dtype=xp.float64).index_add_(0, idx.reshape(-1), (B / N * alpha_pt.double()[:, None]).reshape(-1)) / qs

        def dist(a):
            x = X[a:a + step] - mu
            A = radius(x)
            G = xp.zeros_like(A)
            for s in range(idx.shape[1]):
                G.add_((d2[idx[a:a + step, s]] * B[a:a + step, s:s + 1]).float())
            mix = (0.5 * (alpha_pt[a:a + step].double()[:, None] + a_patch[None])).float()
            return A + mix * (G.clamp_min_(0.0).sqrt_() - A), (1.0 - w_iso) * (1.0 - mix)
        return dist, q

    def _encode(self, dist, q, lv, step):
        N, L, nc, dev, f64 = self.N, self.L, int(lv["n_comp"]), q.device, xp.float64
        row = xp.zeros(N, device=dev, dtype=xp.int32) if lv["cp"] is None else lv["cp"]
        patch = xp.zeros(L, device=dev, dtype=xp.int32) if lv["cl"] is None else lv["cl"]
        patch = xp.where((q > 0.0) & (patch >= 0), patch, xp.full_like(patch, -2)).contiguous()
        on = patch >= 0
        qc = xp.zeros(nc, device=dev, dtype=f64).index_add_(0, patch[on].long(), q[on])
        qn = xp.zeros(L, device=dev, dtype=f64)
        qn[on] = q[on] / qc[patch[on].long()]
        n_row = xp.bincount(row[row >= 0].long(), minlength=nc).double()
        used = (n_row > 0) & (qc > 0)

        if self.is_cuda:
            from ._target_builder import pass_over
            row, patch = row.int().contiguous(), patch.int().contiguous()
            shared = dist, step, row, patch, qn.float().contiguous(), _BINS, _WARP
            lo = xp.full((nc,), float("inf"), device=dev)
            hi = xp.zeros(nc, device=dev)
            pass_over(*shared, 0, lo=lo, hi=hi)
            lo = xp.where(used, lo, xp.zeros_like(lo))
            bounds = lo, _WARP / (hi - lo).clamp_min(1e-12)
            H = xp.zeros(nc * _BINS, device=dev, dtype=f64)
            m1, m2 = xp.zeros(nc, device=dev, dtype=f64), xp.zeros(nc, device=dev, dtype=f64)
            pass_over(*shared, 1, bounds=bounds, hist=H, totals=(m1, m2))
            n1 = n_row.clamp_min(1.0)
            m1 /= n1
            sd_root = (m2 / n1 - m1 * m1).clamp_min(0.0).sqrt()
            H = H.view(nc, _BINS) / n1[:, None]
            below = H.cumsum(1) - H
            sd_rank = (H * ((below - 0.5) * (below - 0.5 + H) + H * H / 3.0)).sum(1).clamp_min(0.0).sqrt()

            def inv(sd):
                return xp.where(sd > 1e-9, 1.0 / sd.clamp_min(1e-9), xp.zeros_like(sd)).float()
            i_root, i_rank, m1f, belowf, Hf = inv(sd_root), inv(sd_rank), m1.float(), below.float().view(-1), H.float().view(-1)
            table = belowf, Hf, i_rank, i_root, m1f
            t1, t2 = xp.zeros(nc, device=dev, dtype=f64), xp.zeros(nc, device=dev, dtype=f64)
            t_lo, t_hi = xp.full((nc,), float("inf"), device=dev), xp.full((nc,), -float("inf"), device=dev)
            pass_over(*shared, 2, bounds=bounds, table=table, totals=(t1, t2), lo=t_lo, hi=t_hi)
            t_lo, t_hi = xp.where(used, t_lo, xp.zeros_like(t_lo)), xp.where(used, t_hi, xp.zeros_like(t_hi))
            width = (t_hi - t_lo).clamp_min(1e-12) / 255.0
            size = xp.bincount(patch[on], minlength=nc)
            first = xp.zeros(nc + 1, device=dev, dtype=xp.int64)
            first[1:] = size.cumsum(0)
            member = on.nonzero().squeeze(1)
            member = member[patch[member].argsort(stable=True)]
            slot = xp.zeros(L, device=dev, dtype=xp.int64)
            slot[member] = xp.arange(len(member), device=dev) - first[patch[member].long()]
            per_block = _code_blocks(row, size)
            base = per_block.cumsum(0) - per_block
            count = int(per_block.sum())
            code = xp.zeros(count, device=dev, dtype=xp.uint8) if self.pool is None else self.pool.host((count,), xp.uint8)
            pass_over(*shared, 3, bounds=bounds, table=table, layout=(t_lo, width, slot, base, code))
            t1 /= n1
            i_T = inv((t2 / n1 - t1 * t1).clamp_min(0.0).sqrt()).double()
            decode = xp.stack([(t_lo - t1) * i_T, width * i_T], 1).float().contiguous()
            weight = None if lv["pt_w"] is None else lv["pt_w"].reshape(-1).contiguous()
            return {"code": code, "base": base, "row": None if lv["cp"] is None else row, "first": first.to(xp.int32),
                    "member": member.to(xp.int32), "q": qn.float().contiguous(), "decode": decode, "weight": weight,
                    "n_row": n1, "nc": nc, "fit": xp.zeros((nc, 3), device=dev), "fresh": False}

        from ._targets_cpu import encode
        return encode(dist, step, row, patch, qn, n_row, used, lv["pt_w"], _BINS, _WARP)

    @xp.no_grad()
    def __call__(self, Y: xp.Tensor, Z: xp.Tensor, var: xp.Tensor, out: xp.Tensor) -> xp.Tensor:
        for lv in self.levels:
            if not lv["fresh"]:
                # The first pass estimates the regression and discards
                # the forces. Its accumulator still needs a defined value.
                self._pass(lv, Y, Z, var, out.zero_())
        out.zero_()
        for lv in self.levels:
            self._pass(lv, Y, Z, var, out, self.root)
        self.root = 1.0
        return out

    @staticmethod
    def _table(lv):
        return tuple(lv[key] for key in ("q", "code", "base", "row", "first", "member", "decode", "fit", "weight"))

    @xp.no_grad()
    def change(self, A: xp.Tensor, B: xp.Tensor, row: xp.Tensor, Z: xp.Tensor, var: xp.Tensor) -> xp.Tensor:
        out = xp.zeros(len(row), device=A.device)
        for lv in self.levels:
            if not _launch_ex(_SRC, b"patch_change", (A, B, row, Z, var, *self._table(lv), out),
                              (len(row), self.b2, self.root), (len(row) + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        return out

    @xp.no_grad()
    def trials(self, A: xp.Tensor, steps: xp.Tensor, own: xp.Tensor, row: xp.Tensor, Z: xp.Tensor, var: xp.Tensor) -> xp.Tensor:
        """One energy change for every (proposal, moving row), in proposal order."""
        offers, pieces = steps.shape[:2]
        out = xp.zeros((offers, len(row)), device=A.device)
        rank = xp.full((self.N,), -1, device=A.device, dtype=xp.int32)
        rank[row.long()] = xp.arange(len(row), dtype=xp.int32, device=A.device)
        source = _CHANGES.replace("COUNT_OFFERS", str(offers))
        for lv in self.levels:
            args = A, steps, own, rank, Z, var, *self._table(lv), out
            if not _launch_ex(source, b"changes", args,
                              (self.N, len(row), pieces, self.b2, self.root), (self.N + 255) // 256, 256, fast_math=True):
                if self.is_cuda:
                    raise RuntimeError("CUDA kernel launch failed")
                # A strided argument cannot enter the compiled batch. Form
                # each translated position and evaluate the same energies.
                for t in range(offers):
                    out[t] = self.change(A, A + steps[t, own], row, Z, var)
                break
        return out

    def _pass(self, lv, Y, Z, var, out, root: float = 1.0) -> None:
        nc = lv["nc"]
        if self.is_cuda:
            whole = lv["row"] is None
            parts = (self.N + 31) // 32 if whole else (((self.N + 255) // 256) + nc - 1) // nc
            sums = xp.zeros((parts, nc, 4), device=Y.device, dtype=xp.float64)
            patch = xp.cat((Z, var[:, None], lv["q"][:, None]), 1)[lv["member"]].float().contiguous()
            table = tuple(lv[key] for key in ("code", "base", "row", "first", "decode", "fit", "weight"))
            if not _launch_ex(_SRC, b"patch_pull", (Y, patch, *table, out, sums), (self.N, self.b2, root, parts, nc),
                              (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
            total = sums.sum(0)
            if not _launch_ex(_SRC, b"regress", (total, lv["n_row"], lv["fit"]), (nc,), (nc + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
        else:
            if not _launch_ex(_SRC, b"patch_pull", (Y, Z, var, *self._table(lv), out, self.sums), (self.N, self.b2, root),
                              (self.N + 255) // 256, 256, fast_math=True):
                raise RuntimeError("CUDA kernel launch failed")
            total = xp.zeros((nc, 4), device=Y.device, dtype=xp.float64)
            ok = nc > 512 or _launch_ex(_SRC, b"component_sums", (self.sums, lv["row"], total), (self.N, nc), (self.N + 255) // 256, 256, fast_math=True)
            if nc > 512:
                for a in range(0, self.N, 1 << 22):
                    total.index_add_(0, lv["row"][a:a + (1 << 22)].clamp_min(0), self.sums[a:a + (1 << 22)].double())
            if not (ok and _launch_ex(_SRC, b"regress", (total, lv["n_row"], lv["fit"]), (nc,), (nc + 255) // 256, 256, fast_math=True)):
                raise RuntimeError("CUDA kernel launch failed")
        lv["fresh"] = True
