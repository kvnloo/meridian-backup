"""Regression tests for v0.15.1 geodesic 2-hop boolean product and real-dtype input guards."""
from __future__ import annotations
import math, numpy as np, pytest
torch = pytest.importorskip("torch")
from scipy import sparse
from meridian import MERIDIAN
from meridian._metrics import (
    normalize_chunk_torch, normalize_rows_float32,
    parse_precomputed_fit, parse_precomputed_query, preprocess_fit_stats,
)
from meridian.geodesic import _centroid_1d_deficit


def _naive_1d_deficit(pts: np.ndarray, sub: sparse.csr_matrix) -> float:
    s2 = []
    for u in range(len(pts)):
        n1 = sub.indices[sub.indptr[u]:sub.indptr[u + 1]]
        if len(n1) == 0:
            continue
        n2 = np.unique(np.concatenate([n1, [u]] + [sub.indices[sub.indptr[v]:sub.indptr[v + 1]] for v in n1]))
        if len(n2) < 4:
            continue
        pc = pts[n2].astype(np.float64)
        pc = pc - pc.mean(axis=0, keepdims=True)
        ev = np.sort(np.maximum(np.linalg.eigvalsh(pc @ pc.T if pc.shape[0] < pc.shape[1] else pc.T @ pc), 0.0))
        if len(ev) >= 2 and ev[-1] > 1e-12:
            s2.append(min(1.0, max(0.0, float(ev[-2] / ev[-1]))))
    if not s2:
        return 1.0
    sm = float(np.median(s2))
    p = sm / (1.0 + sm)
    h = 0.0 if (p <= 1e-15 or p >= 1.0 - 1e-15) else -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    return (1.0 - h) ** 2


def test_centroid_1d_deficit_no_int8_overflow_on_dense_2hop_graphs():
    """K_257 (255 shared + direct edge = 256) and K_{2,256} must not wrap to 0."""
    n = 257
    gx, gy = np.meshgrid(np.arange(17.0), np.arange(17.0))
    pts = np.column_stack([gx.ravel()[:n], gy.ravel()[:n], np.zeros(n)])
    rows, cols = np.where(~np.eye(n, dtype=bool))
    sub = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    got, ref = _centroid_1d_deficit(pts, sub), _naive_1d_deficit(pts, sub)
    assert abs(got - ref) < 1e-12 and got < 0.05

    pts_b = np.zeros((258, 3), dtype=np.float64)
    pts_b[2:, 0] = np.linspace(-1.0, 1.0, 256)
    pts_b[0, 1], pts_b[1, 1] = 10.0, -10.0
    r = np.concatenate([np.zeros(256, int), np.ones(256, int), np.arange(2, 258), np.arange(2, 258)])
    c = np.concatenate([np.arange(2, 258), np.arange(2, 258), np.zeros(256, int), np.ones(256, int)])
    sub_b = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(258, 258))
    assert abs(_centroid_1d_deficit(pts_b, sub_b) - _naive_1d_deficit(pts_b, sub_b)) < 1e-12
    if torch.cuda.is_available():
        assert abs(_centroid_1d_deficit(pts, sub, mu_c_t=torch.as_tensor(pts.astype(np.float32), device="cuda")) - ref) < 1e-5


def test_reject_complex_and_temporal_feature_inputs_without_warnings():
    """Complex and temporal inputs fail closed across fit/transform/atlas without warnings."""
    X_ok = np.random.default_rng(7).normal(size=(24, 6)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=5, seed=0).fit(X_ok)
    m_at = MERIDIAN(device="cpu", atlas_size=12, n_ivf=4, n_macro=4, n_epochs=5, seed=0).fit(X_ok)
    bads = [
        (X_ok + 1j * X_ok).astype(np.complex64), sparse.csr_matrix(X_ok + 1j * X_ok),
        torch.complex(torch.from_numpy(X_ok), torch.from_numpy(X_ok)),
        (np.datetime64("2026-01-01") + np.arange(X_ok.size, dtype="timedelta64[D]")).reshape(X_ok.shape),
        np.arange(X_ok.size, dtype="timedelta64[s]").reshape(X_ok.shape),
    ]
    for bad in bads:
        for fn in (lambda b=bad: MERIDIAN(device="cpu", n_epochs=5, seed=0).fit(b), lambda b=bad: m.transform(b[:4]), lambda b=bad: m_at.transform(b[:4])):
            with pytest.raises(ValueError, match="real-valued"):
                fn()
    for fn in (lambda: m.transform(np.empty((0, 6), dtype=np.complex128)), lambda: preprocess_fit_stats(bads[0], "euclidean"), lambda: normalize_rows_float32(bads[0], "euclidean", None, 1.0), lambda: normalize_chunk_torch(bads[2], "euclidean", None, 1.0)):
        with pytest.raises(ValueError, match="real-valued"):
            fn()


def test_reject_complex_and_temporal_precomputed_inputs_without_warnings():
    """Precomputed fit/query reject complex (dense, list, sparse) and temporal matrices."""
    X = np.random.default_rng(11).normal(size=(12, 4))
    D = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
    m = MERIDIAN(device="cpu", metric="precomputed", n_epochs=5, seed=0).fit(D)
    for bad in (D + 1j, (D + 1j).tolist(), sparse.csr_matrix(D + 1j), np.arange(D.size, dtype="timedelta64[s]").reshape(D.shape)):
        q = bad[:3, :] if sparse.issparse(bad) else bad[:3]
        for fn in (lambda b=bad: MERIDIAN(device="cpu", metric="precomputed", n_epochs=5, seed=0).fit(b), lambda b=bad: parse_precomputed_fit(b, 5, None, 0.5, 0, torch.device("cpu")), lambda q=q: m.transform(q), lambda q=q: parse_precomputed_query(q, len(D), 5, torch.device("cpu"))):
            with pytest.raises(ValueError, match="real-valued"):
                fn()


def test_valid_bool_integer_and_object_numeric_inputs_remain_accepted():
    """Binary bool, integer, and numeric object-dtype inputs remain supported."""
    X = np.random.default_rng(19).normal(size=(24, 6))
    for arr in (X > 0, sparse.csr_matrix(X > 0), np.round(X * 10).astype(np.int64), X.astype(object)):
        m = MERIDIAN(device="cpu", n_epochs=5, seed=0).fit(arr)
        assert m.embedding_.shape == (24, 2) and np.isfinite(m.embedding_).all() and m.transform(arr[:4]).shape == (4, 2)


def test_batched_patch_thickness_gram_budget_skip_preserves_exact_fallback():
    """Skipped high-D Gram patches must stay -1.0 (never silently 0.0) and match exact fallback."""
    from meridian import _arrays as xp
    from meridian.geodesic import _batched_patch_thickness

    rng = np.random.default_rng(123)
    counts = np.array([100, 120, 140, 160, 180, 200, 220, 240], dtype=np.int64)
    D = 8000
    N = int(counts.sum())
    X_np = rng.normal(size=(N, D)).astype(np.float32)
    assign = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    M = len(counts)
    mu = np.zeros((M, D), dtype=np.float64)
    for p in range(M):
        mu[p] = X_np[assign == p].mean(axis=0, dtype=np.float64)
    # Budget allows batch_all_gram (8 * 240^2 * 16 = 7.4 MiB <= 25 MiB) while single_b for n>=200 exceeds gram_room!
    budget = 25 * 1024 * 1024
    X_t = xp.as_tensor(X_np)
    vp_t = xp.as_tensor(np.arange(N, dtype=np.int64), dtype=xp.long)
    asg_t = xp.as_tensor(assign, dtype=xp.long)
    mu_t = xp.as_tensor(mu, dtype=xp.float64)
    got = _batched_patch_thickness(X_t, vp_t, asg_t, mu_t, counts, np.arange(M, dtype=np.int64), M, budget)
    exact = np.empty(M, dtype=np.float64)
    for p in range(M):
        Xc = X_np[assign == p].astype(np.float64) - mu[p]
        sv = np.linalg.svd(Xc, compute_uv=False)
        tot = float(np.sum(sv * sv))
        exact[p] = np.sqrt(max(float(np.sum(sv[2:] * sv[2:])) / max(tot, 1e-12), 0.0))
    # Computed patches match exact SVD; budget-skipped patches MUST stay -1.0 (NOT 0.0!)
    assert np.any(got < 0.0), "Test setup must skip at least one oversized Gram patch"
    for p in range(M):
        if got[p] >= 0.0:
            assert abs(got[p] - exact[p]) < 1e-6
        else:
            assert got[p] == -1.0
