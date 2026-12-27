"""CPU array and solver checks independent of any tensor framework."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from meridian import _arrays as xp


def test_host_model_uses_no_tensor_runtime(tmp_path):
    script = """
import sys
import numpy as np
from scipy.spatial.distance import cdist

class Reject:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in {'torch', 'triton'}, name

sys.meta_path.insert(0, Reject())
from meridian import MERIDIAN
rng = np.random.default_rng(11)
x = rng.normal(size=(160, 12)).astype('f')
q = rng.normal(size=(21, 12)).astype('f')
for options in ({}, {'n_components': 3}, {'n_components': 4}, {'metric': 'precomputed'},
                {'compression': 0.2}, {'core': True}, {'n_neighbors': 65}):
    precomputed = options.get('metric') == 'precomputed'
    train, test = (cdist(x, x), cdist(q, x)) if precomputed else (x, q)
    model = MERIDIAN(device='cpu', n_epochs=8, seed=13, **options).fit(train)
    ref = model.embedding_.copy()
    assert ref.shape == (len(x), options.get('n_components', 2)) and np.isfinite(ref).all()
    query = model.transform(test)
    assert np.isfinite(query).all() and np.array_equal(ref, model.embedding_)
    model.save(sys.argv[1])
    restored = MERIDIAN.load(sys.argv[1])
    assert np.array_equal(query, restored.transform_with_diagnostics(test)['Y'])
    if not precomputed:
        restored.partial_fit(q, freeze_reference=True)
        assert np.array_equal(ref, restored.embedding_[:len(x)])
        model.partial_fit(q, freeze_reference=False, n_update_epochs=4)
        assert model.embedding_.shape == (len(x) + len(q), ref.shape[1])
        assert np.isfinite(model.embedding_).all()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run([sys.executable, "-Bc", script, str(tmp_path / "state")], check=True, env=env)


@pytest.mark.parametrize("width,keep", [(1, 0), (2, 1), (17, 9), (64, 32), (301, 4), (572, 33)])
def test_stable_row_prefix(width, keep):
    from meridian._native import api

    x = np.random.default_rng(3).integers(-4, 4, (47, width)).astype("f")
    x[0] = np.nan
    x[1::2, ::4] = np.inf
    x[2::3, ::5] = np.nan
    x[3, :2] = -np.inf
    actual, ids = api.from_numpy(x).topk(keep, largest=False)
    order = np.argsort(x, axis=1, kind="stable")[:, :keep]
    np.testing.assert_array_equal(ids.numpy(), order)
    np.testing.assert_array_equal(actual.numpy(), np.take_along_axis(x, order, axis=1))


def test_median_is_an_observation():
    from meridian._native import api

    x = api.from_numpy(np.array([6, 1, 2, 9, np.nan], "f"))
    assert np.isnan(float(x.median())) and float(x.nanmedian()) == 2
    assert float(x[:-1].median()) == 2 and float(x[:3].median()) == 2
    assert np.isnan(float(x[-1:].nanmedian()))


@xp.on_host
def test_sparse_reverse_edges_have_stable_payloads():
    from meridian._cpu import transpose
    from meridian._graph_cuda import _decode, _encode

    to = np.array([[1, 4, 1, 3], [2, 2, 3, 4], [1, 1, 1, 1], [1, 4, 2, 4], [3, 4, 1, 1]], "i")
    code = np.random.default_rng(7).integers(-32768, 32768, to.shape, dtype="i2")
    table = _encode(0.5 * _decode(xp.arange(1 << 16, dtype=xp.int32)))
    full = np.ones(to.shape, bool)
    for mask in [full, ~full, code < 0]:
        ptr, rev, val = transpose(xp.from_numpy(to), mask=xp.from_numpy(mask), codes=xp.from_numpy(code), lookup=table)
        for dest in range(len(to)):
            row, col = np.nonzero((to == dest) & mask)
            m = slice(int(ptr[dest]), int(ptr[dest + 1]))
            np.testing.assert_array_equal(rev.numpy()[m], row)
            np.testing.assert_array_equal(val.numpy()[m], table.numpy()[code[row, col].view(np.uint16)])
    ptr, rev, lv = transpose(xp.from_numpy(to), per_level=2)
    for dest in range(len(to)):
        row, col = np.nonzero(to == dest)
        m = slice(int(ptr[dest]), int(ptr[dest + 1]))
        np.testing.assert_array_equal(rev.numpy()[m], row)
        np.testing.assert_array_equal(lv.numpy()[m], col // 2)


@pytest.mark.parametrize("size", [7, 64, 96, 181])
def test_host_fields_equal_full_padded_convolution(size):
    from meridian._mesh_cpu import Mesh, spectrum

    r = np.random.default_rng(37)
    solver = Mesh()
    n = size
    rho = solver.density(n)
    rho[:] = r.normal(size=rho.shape)
    source = rho.copy()
    kernels, explicit = [], []
    for power in (1, 2):
        u = (np.arange(n + 1, dtype="f") * np.float32(0.25)) ** 2
        spatial = (1 + u[:, None] + 2 * u[None, :]) ** -power
        adjust = (6.0 / (4.0 + 2.0 * np.cos(np.pi * np.arange(n + 1) / n))) ** 2
        kernels.append(spectrum(spatial, adjust.astype("f"), 1))
        idx = np.abs(np.arange(-n, n))
        idx = np.roll(idx, n)
        whole = spatial[np.ix_(idx, idx)].astype(float)
        weights = np.fft.rfft2(whole).real * adjust[idx, None] * adjust[None, :]
        signal = np.fft.rfft2(source.astype(float), s=(2 * n, 2 * n), axes=(0, 1))
        explicit.append(np.fft.irfft2(signal * weights)[:n, :n])
    one, two = solver.convolve(rho, *kernels, workers=1)
    for field, expected in zip((one, two), explicit):
        relative = np.linalg.norm(field - expected) / np.linalg.norm(expected)
        assert relative < 3e-6
    retained = one.copy()
    rho = solver.density(n)
    rho[:] = source
    again, = solver.convolve(rho, kernels[0], None, workers=2)
    np.testing.assert_array_equal(again, retained)


@pytest.mark.parametrize('n', [32, 127, 512])
def test_planar_fields_do_not_depend_on_fft_workers(n):
    from meridian._mesh_cpu import Mesh, spectrum

    rng = np.random.default_rng(n)
    density = rng.standard_normal((n, n), dtype=np.float32)
    values = rng.standard_normal((n + 1, n + 1), dtype=np.float32)
    sharp = np.ones(n + 1, dtype='f')
    mesh = Mesh()

    def field(workers):
        kernel = spectrum(values, sharp, workers)
        rho = mesh.density(n)
        rho[:] = density
        return tuple(grid.copy() for grid in mesh.convolve(rho, kernel, -kernel, workers))

    reference = field(1)
    for count in (3, 4, 8):
        actual = field(count)
        for old, new in zip(reference, actual):
            np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize("features", [1, 30, 127])
def test_list_scan_matches_matrix_join_with_ties(features):
    from meridian._cpu import mm_bt
    from meridian._kernels_cpu import run
    from meridian._search_cpu import merge

    @xp.on_host
    def check():
        rng = np.random.default_rng(97)
        x = xp.from_numpy(rng.integers(-2, 3, (59, features)).astype("f"))
        q = xp.from_numpy(rng.permutation(len(x)).astype("i"))
        a = rng.integers(-2, 3, (73, features)).astype("f")
        a[30:45] = a[:15]
        candidates = xp.from_numpy(a)
        best = xp.full((len(x), 24), float("inf")), xp.full((len(x), 24), -1, dtype=xp.int32)
        fused = tuple(t.clone() for t in best)
        for start in (0, len(a), 0):
            run(b"merge_nearest", (mm_bt(x, candidates), q, x.square().sum(1),
                                    candidates.square().sum(1), *best),
                (len(x), len(a), best[0].shape[1], start))
            merge(x, q, candidates, start, *fused)
            for actual, expected in zip(fused, best):
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    check()


def test_occupied_stencil_preserves_the_field_and_trial_window(monkeypatch):
    from meridian import _mesh_cpu as mesh
    from meridian._repulsion_cuda import CauchyRepulsion2D

    @xp.on_host
    def solve(y):
        y = xp.from_numpy(y)
        rep = CauchyRepulsion2D(len(y), xp.device("cpu"), 512)
        a, z = rep(y, count=True)
        arrays = [t.numpy().copy() for t in (a, z, rep.pot, rep.held)]
        shape = rep.grid
        a, z = rep(y, count=True, keep=True)
        assert rep.grid == (rep.G, rep.G) and rep.origin == (0, 0)
        return shape, arrays, [t.numpy().copy() for t in (a, z, rep.pot, rep.held)]

    sample = np.random.default_rng(67).normal(size=(2049, 2)).astype("f")
    sample *= [72, 6]
    shape, actual, trial = solve(sample)
    assert shape[1] < shape[0]
    monkeypatch.setattr(mesh, "window", lambda *a: ((512, 512), (0, 0)))
    _, expected, reference = solve(sample)
    for grid, full in zip(actual, expected):
        assert np.linalg.norm(grid - full) <= 1e-5 * np.linalg.norm(full)
    for grid, full in zip(trial, reference):
        np.testing.assert_array_equal(grid, full)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "correlation"])
def test_host_reconstructs_the_exact_rows_used_by_search(monkeypatch, metric):
    from meridian import MERIDIAN, _graph_cuda as graph

    original, observed = graph.probe_knn, []

    def capture(x, *args, **kw):
        result = original(x, *args, **kw)
        observed.append(x.numpy().copy())
        return result

    monkeypatch.setattr(graph, "probe_knn", capture)
    x = np.random.default_rng(183).normal(size=(1079, 19)).astype("f")[:, ::2]
    x[29::17] = x[0]
    model = MERIDIAN(device="cpu", seed=61, metric=metric, n_epochs=10).fit(x)
    assert len(observed) == 1 and len(observed[0]) < len(x)
    np.testing.assert_array_equal(model._X_ref.numpy(), observed[0])


def test_graph_mass_uses_all_reverse_edges():
    from meridian import _graph_cuda as graph

    @xp.on_host
    def check():
        rng = np.random.default_rng(83)
        n, k = 127, 19
        cols = [rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)]
        idx = xp.from_numpy(np.array(cols, dtype="i"))
        dist = xp.from_numpy(np.sort(rng.random((n, k), dtype="f"), axis=1))
        g = graph.SharedNeighborGraph(idx, dist, 15).symmetrise()
        ptr = g.ptr.numpy()
        for power in (1, 2):
            out = graph._decode(g.w).pow_(power).numpy()
            rev = graph._decode(g.rev_w).pow_(power).numpy()
            ref = [out[i].sum(dtype=float) + rev[ptr[i]:ptr[i + 1]].sum(dtype=float) for i in range(n)]
            np.testing.assert_allclose(g._sum(power).numpy(), ref, rtol=3e-15, atol=1e-15)

        from meridian import _host
        if _host.available():
            keep = g.held()
            g._held = None
            identities = idx.numpy().copy()
            reference = g._sum(1).numpy()
            g.compact_host()
            assert g.held() == keep
            np.testing.assert_array_equal(g._sum(1).numpy(), reference)
            np.testing.assert_array_equal(g.host_ids(slice(None), slice(None)).numpy(), identities)

    check()


def test_standalone_public_array_helpers():
    from scipy.spatial.distance import cdist
    from meridian import (
        compute_developable_macro_metric, fit_ood_state, place_queries_with_diagnostics, score_ood,
    )

    rng = np.random.default_rng(81)
    x = rng.normal(size=(63, 6)).astype("f")
    y = rng.normal(size=(len(x), 2)).astype("f")
    dist = cdist(x, x).astype("f")
    idx = np.argsort(dist, axis=1)[:, 1:9].astype("i")
    d = np.take_along_axis(dist, idx, axis=1)
    state = fit_ood_state(ref_knn_idx=idx, ref_knn_dists=d)
    np.testing.assert_array_equal(state["d_ref"], d.mean(1))
    np.testing.assert_array_equal(state["listed"], np.bincount(idx.ravel(), minlength=len(x)))
    qi, qd = idx[:14], d[:14]
    novelty, support = score_ood(qi, qd, state)
    assert isinstance(novelty, np.ndarray) and np.all(np.isfinite(novelty))
    assert isinstance(support, np.ndarray) and np.all((support >= 0) & (support <= 1))
    placed = place_queries_with_diagnostics(
        x[:14], qi, qd, {"X_ref": x, "Y_ref": y, "Z_ref": y[:3]}, state, 1.0, 1.0,
    )
    np.testing.assert_array_equal(placed["novelty"], novelty)
    np.testing.assert_array_equal(placed["in_dist_support"], support)
    assert isinstance(placed["Y"], np.ndarray) and np.all(np.isfinite(placed["Y"]))
    patch, alpha, info = compute_developable_macro_metric(x[:3], None, None, np.ones(3))
    assert isinstance(patch, np.ndarray) and alpha == info["alpha_geo"] == 0
    np.testing.assert_allclose(patch, dist[:3, :3], atol=np.finfo(np.float32).eps)


def test_double_replacement_limits_are_not_rounded_to_float():
    from meridian._native import api

    values = np.array([np.nan, -np.inf, np.inf, 1e180, -1e280])
    with np.errstate(over="raise"):
        result = api.nan_to_num(api.from_numpy(values))
    np.testing.assert_array_equal(result.numpy(), np.nan_to_num(values))


def test_extreme_finite_query_keeps_direction_without_cast_overflow():
    from meridian._graph_cuda import ListSearch

    @xp.on_host
    def check():
        ref = xp.from_numpy(np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype="f"))
        search = ListSearch(ref, xp.arange(len(ref)), ref, 1)
        q = xp.from_numpy(np.array([[1e34, 0], [-1e34, 0], [0, 2]], dtype="f"))
        with np.errstate(over="raise"):
            ids, distances = search(q, 1)
        np.testing.assert_array_equal(ids.numpy()[:, 0], [0, 1, 2])
        assert np.isfinite(distances.numpy()).all()

    check()


def test_affine_spline_contains_no_force_from_the_offset():
    from meridian import _host, _kernels_cpu

    # Both samples and field values are exact binary fractions. A cubic
    # B-spline reproduces a plane and differentiates constants to zero.
    n = 396
    u = np.random.default_rng(41).uniform(1.05, 28.95, (n, 2)).astype('f')
    box = np.array([0, 0, 0.125], 'f')
    y = u * box[2]
    far = np.zeros(n, dtype=bool)
    i, j = np.mgrid[:31, :31].astype('f')
    for shift, a, b in [(4096, 0, 0), (65536, 0.125, -0.25)]:
        phi = (np.float32(shift) + np.float32(a)*i + np.float32(b)*j).astype("f")
        grad, pot = np.empty_like(y), np.empty(n, 'f')
        inputs = y, far, box, phi, grad, pot
        _kernels_cpu.gather(*inputs, n, 62, 0, 0)
        expected = (np.array([a, b]) / box[2])[None, :] + np.zeros_like(y)
        np.testing.assert_allclose(grad, expected, rtol=2e-6, atol=0)
        np.testing.assert_allclose(pot, shift + a*u[:, 0].astype(float) + b*u[:, 1], rtol=2e-7)
        if _host.available():
            copy, values = grad.copy(), pot.copy()
            for count in (1, 4, 8):
                grad.fill(np.nan)
                pot.fill(np.nan)
                assert _host.invoke('gather', inputs, (n, 62, 0, 0), count)
                np.testing.assert_array_equal(grad, copy)
                np.testing.assert_array_equal(pot, values)


def test_portable_edge_readers_accept_a_packed_graph():
    # These direct calls deliberately add non-standard signatures. Do not
    # mix them with the JIT cache of the normal estimator in this process.
    folder = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(folder), str(folder.parent / "src")]))
    subprocess.run([sys.executable, "-Bc", "import test_host_arrays as t; t._check_edge_readers()"],
                   check=True, env=env)


def _check_edge_readers():
    # A non-contiguous trial view uses the portable operator even if its
    # graph was prepared by the optional compiled extension.
    from meridian import _kernels_cpu as cpu

    rng = np.random.default_rng(483)
    n, k = 123, 9
    coordinates = rng.normal(size=(n, 4)).astype('f')[:, ::2]
    ids = rng.integers(0, n, (n, k), dtype='i')
    codes = rng.integers(-32768, 32768, size=ids.shape, dtype='i2')
    ptr = np.arange(n + 1, dtype='i8') * 3
    rev = rng.integers(0, n, ptr[-1], dtype='i')
    weights = rng.integers(-32768, 32768, size=rev.shape, dtype='i2')

    def pack(idx, value):
        word = idx | (value.astype('i') << 24)
        return word, (value.view('u2') >> 8).astype('u1')

    def outputs(idx, w, back, tags):
        force = np.empty((n, 2), 'f')
        cpu.attract(coordinates, idx, w, ptr, back, tags, force, n, k, np.float32(1))
        parent = np.arange(n, dtype='i')
        cpu.join(coordinates, idx, parent, n, k, np.float32(0.375))
        cpu.flatten(parent, n)
        rows = np.arange(n, dtype='i')
        empty_i = np.empty(0, 'i')
        empty_float = np.empty(0, 'f')
        change = np.empty(n, 'f')
        cpu.link_change(coordinates, -coordinates, rows, parent, idx, w, ptr, back, tags,
                        empty_i.reshape(0, 0), np.empty(0, 'i8'), empty_i, np.empty(0, 'u1'),
                        empty_float, empty_float, empty_float, change, n, k, 0, 1)
        return force, parent, change

    def check_close(actual, expected):
        if actual.dtype.kind == "f":
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(actual, expected)

    want = outputs(ids, codes, rev, weights)
    have = outputs(*pack(ids, codes), *pack(rev, weights))
    for actual, expected in zip(have, want):
        check_close(actual, expected)

    def nibbles(idx, value):
        word = idx | (value.astype('i') << 20)
        tag = (value.view('u2') >> 12).astype('u1').ravel()
        packed = tag[::2].copy()
        packed[:len(tag) // 2] |= tag[1::2] << 4
        return word, packed.reshape(1, -1) if idx.ndim == 2 else packed

    rows = np.arange(n, dtype='i')
    nd, scale = 4, 2
    far = rng.integers(n, size=(n, nd), dtype='i')
    ends = np.arange(n + 1, dtype='i8') * nd
    back = rng.integers(n, size=n * nd, dtype='i')
    level = rng.integers(nd // scale, size=len(back), dtype='u1')
    tag = np.r_[(far.ravel() >> 16).astype('u1'), (level << 4) | (back >> 16).astype('u1')]
    old = (far, ends, back, level)
    small = (far.astype('i2'), ends, back.astype('i2'), tag)
    active = np.array([0.0, 0.25], 'f')
    width2 = np.array([2.5, 1.25], 'f')
    packed = (*nibbles(ids, codes), ptr, *nibbles(rev, weights))
    reference = (ids, codes, ptr, rev, weights)
    apply = outputs(*packed[:2], *packed[-2:])
    for actual, expected in zip(apply, want):
        check_close(actual, expected)
    for graph, distant in ((reference, old), (packed, small)):
        v, mass, score = np.empty((n, 2), 'f'), np.empty(n, 'f'), np.empty(n, 'f')
        cpu.attract_far(coordinates, *distant, active, width2, v, mass, n, nd, scale, np.float32(0.25))
        cpu.link_change(coordinates, -coordinates, rows, rows, *graph, *distant,
                        active, active[::-1].copy(), width2, score, n, k, nd, scale)
        if graph is reference:
            ref = (v, mass, score)
        else:
            for actual, expected in zip((v, mass, score), ref):
                check_close(actual, expected)


def test_compact_edges_mask_the_unused_high_nibble():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(478)
    # Odd starts, a lone edge, empty reverse lists and both SIMD tails.
    n = 257
    xy = rng.normal(size=(n, 2)).astype('f')
    counts = rng.integers(0, 25, n)
    ptr = np.r_[0, counts.cumsum()].astype('i8')
    for k in (1, 3, 15, 16, 17, 32, 33):
        ids = rng.integers(n, size=(n, k), dtype='i')
        weights = rng.integers(65536, size=ids.shape, dtype='u2')
        back = rng.integers(n, size=ptr[-1], dtype='i')
        codes = rng.integers(65536, size=len(back), dtype='u2')
        plain = ids.copy(), np.empty_like(ids, dtype='u1'), ptr, back.copy(), np.empty(len(back), 'u1')
        small = ids.copy(), np.empty((1, (ids.size + 1) // 2), 'u1'), ptr, back.copy(), np.empty((len(back) + 1) // 2, 'u1')
        for graph in (plain, small):
            args = graph[0], weights, graph[1], graph[3], codes, graph[4]
            assert _host.invoke('fold_edges', args, (n,), 4)
            force = np.empty_like(xy)
            assert _host.invoke('attract', (xy, *graph, force), (n, k, 1.0), 4)
            if graph is plain:
                expected = force
            else:
                np.testing.assert_array_equal(force, expected)


def test_prebuilt_two_dimensional_fit_uses_compiled_kernels(monkeypatch):
    from meridian import MERIDIAN, _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    used = set()
    call = _host.invoke
    packed = call("rank_layout", (np.empty(2, np.int64),), (5000,))
    rank_engine = "packed_forces" if packed else "rank_forces"

    def observe(name, *args):
        ok = call(name, *args)
        if ok:
            used.add(name)
        return ok

    monkeypatch.setattr(_host, "invoke", observe)
    rng = np.random.default_rng(0)
    x = (4 * rng.normal(size=(8, 12))[rng.integers(8, size=5000)] + rng.normal(size=(5000, 12))).astype("f")
    x[0] = 1000.0
    for size in (None, 512):
        y = MERIDIAN(device="cpu", seed=0, grid_size=size).fit_transform(x)
        assert np.isfinite(y).all()
    assert {"spread", "near_pairs", "potential_at", "finish", "balance", "step", "team_mates",
            "attract_far", "link_change", "far_on_all", rank_engine} <= used


@pytest.mark.parametrize('dim', [2, 3])
def test_exact_tree_prefix_keeps_the_order_of_ties(dim):
    from meridian import _host
    from meridian._map_tree import MapTree

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")

    @xp.on_host
    def tree_for(points):
        return MapTree(xp.from_numpy(points))

    rng = np.random.default_rng(362)
    points = rng.integers(-3, 4, (521, dim)).astype('f')
    points[::3] = 0
    tree = tree_for(points)
    data, codes, order = (a.numpy() for a in (tree.places, tree.code, tree.order))
    # Integer coordinates make every pairwise square exact. Break equal
    # distances by position in the stable spatial order, not by input id.
    n = len(points)
    d = ((points[:, None] - data) ** 2).sum(axis=2)
    d[order, np.arange(n)] = np.inf
    expected = order[np.argsort(d, axis=1, kind='stable')]
    for k in (1, 13, 75, n - 1):
        cols = np.array([0, k // 2, k // 2, k - 1], 'i')
        actual = np.empty((n, len(cols)), 'i')
        args = None, data, codes, order, None, cols, None, actual
        for count in (1, 4, 8):
            actual.fill(-1)
            assert _host.invoke('nearest_in_tree', args, (n, n, dim, k, len(cols)), count)
            np.testing.assert_array_equal(actual, expected[:, cols])


def test_joint_field_sampling_includes_all_partial_packets():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(293)
    box = np.array([-3, 1, .25], 'f')
    field = rng.normal(32, 1, size=(73, 81)).astype('f')
    square = rng.normal(56, 2, size=field.shape).astype('f')
    offset = 8, 2
    for n in range(97, 113):
        at = rng.uniform([9, 3], [78.99, 80.99], size=(n, 2)).astype('f')
        y = box[:2] + box[2] * at
        outside = rng.random(n) < .1
        y[outside] = np.inf
        force, energy, mass = np.empty_like(y), np.empty(n, 'f'), np.empty(n, 'f')
        ref = force.copy(), energy.copy(), mass.copy()
        scalars = n, 172, *offset
        shape = y, outside, box
        assert _host.invoke('gather', (*shape, field, *ref[:2]), scalars, 1)
        assert _host.invoke('gather_value', (*shape, square, ref[2]), (n, 172, .25, *offset), 1)
        for nt in (1, 4, 8):
            both = *shape, field, force, energy, square, mass
            if not _host.invoke('sample_field', both, (*scalars, .25), nt):
                pytest.skip("this CPU uses the scalar field reader")
            for result, expected in zip((force, energy, mass), ref):
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(64, 96), (80, 64), (192, 256)])
def test_paired_densities_reuse_the_count_spectrum(shape):
    from meridian import _host
    from meridian._mesh_cpu import Mesh

    if not _host.invoke("fourier_support", (), shape):
        pytest.skip("this CPU uses the portable field transform")
    n, box, offset = 1091, np.array([1, -3, .25], 'f'), (2, 4)
    rng = np.random.default_rng(494)
    points = rng.uniform([1., 1.], np.array(shape) - 2.01, size=(n, 2))
    y = box[:2] + box[2] * (points + offset).astype('f')
    outside = rng.random(n) < .125
    y[outside] = np.inf
    charges = rng.normal(1., .1, len(y)).astype('f')
    scalars = n, 2 * (max(shape) + 4), *offset
    expected = []
    for charge in (None, charges):
        image = np.zeros(shape, 'f')
        assert _host.invoke("spread", (y, outside, box, charge, image), scalars, 1)
        expected.append(image)
    weights = [rng.normal(size=(shape[1] + 1, shape[0] + 1)).astype('f') for _ in range(2)]
    mesh = Mesh()
    mesh.begin(*shape, True, False)
    reserved = mesh.storage
    unit = [x.copy() for x in mesh.convolve(expected[0], *weights, 1)]
    weighted = mesh.convolve(expected[1], weights[0], None, 1)[0].copy()
    for nt in (1, 4, 8):
        base = mesh.density(*shape)
        other = mesh.density(*shape, slot=1)
        if not _host.invoke("spread_pair", (y, outside, box, charges, base, other), scalars, nt):
            pytest.skip("this CPU uses separate assignments")
        np.testing.assert_array_equal(base, expected[0])
        np.testing.assert_array_equal(other, expected[1])
        read = mesh.convolve(other, weights[0], None, nt, slot=1)
        np.testing.assert_array_equal(read[0], weighted)
        np.testing.assert_array_equal(base, expected[0])
        for actual, want in zip(mesh.convolve(base, *weights, nt), unit):
            np.testing.assert_array_equal(actual, want)
        assert mesh.storage is reserved


def test_charged_completion_keeps_the_strict_disk_and_both_energies():
    from meridian import _host

    n = 719
    rng = np.random.default_rng(1974)
    y = rng.uniform(-3, 3, (n, 2)).astype("f")
    # Include coincident rows and the representable floats around the cut.
    y[:5] = 0
    y[2:5, 0] = np.nextafter(np.ones(3, "f"), np.array([0, 1, 2], "f"))
    box = np.array([-3, -3, .25], "f")
    outside = np.zeros(n, bool)
    outside[-13:] = True
    charge = rng.uniform(.5, 2., size=n).astype("f")
    delta = y[:, None].astype(float) - y[None, :].astype(float)
    distance = (delta ** 2).sum(2)
    support = ((y[:, None] - y[None, :]) ** 2).sum(2) < 1
    np.fill_diagonal(support, False)
    support &= ~outside[:, None] & ~outside[None, :]
    alpha = .32 / .25 ** 2
    value = support * np.exp(-alpha * (1 + distance)) / (1 + distance)
    slope = value * (alpha + 1 / (1 + distance))
    pull = slope * (charge[:, None].astype(float) + charge[None, :])
    expected = value.sum(1), slope.sum(1), -2 * (pull[:, :, None] * delta).sum(1), value @ charge
    for nt in (1, 4, 8):
        actual = tuple(np.zeros_like(a, dtype='f') for a in expected)
        if not _host.invoke("weighted_pairs", (y, outside, box, charge, *actual), (n, 7, 4, .32), nt):
            pytest.skip("this CPU stores both derivative fields")
        for a, b in zip(actual, expected):
            assert np.linalg.norm(a - b) < 2e-6 * np.linalg.norm(b)
        if nt == 1:
            first = actual
        else:
            for a, b in zip(actual, first):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("n,first,k,known", [(19, 0, 1, 1), (281, 11, 9, 36), (2013, 0, 15, 60), (529, 71, 65, 260)])
@xp.on_host
def test_full_rank_tables_keep_ties_and_do_not_push_frozen_rows(n, first, k, known):
    from meridian import _host, _ranks
    from meridian._host.ops import pack_map, rank_layout

    rng = np.random.default_rng(743)
    Y = rng.normal(size=(n + first, 2)).astype("f")
    Y[1:3] = Y[0]
    Y[-1] = Y[0]
    near = rng.integers(0, len(Y), (n, len(_ranks.kept_ranks(k, known)[0])), dtype=np.int32)
    rec = _ranks._Recall(xp.from_numpy(near), first, k, known)
    around = rng.integers(0, len(Y), (n, len(rec.columns)), dtype=np.int32)
    around[:, :min(2, around.shape[1])] = np.arange(min(2, around.shape[1]))
    rec.around = xp.from_numpy(around)
    packed = rank_layout(rec.near, len(rec.columns), first)
    if packed is None:
        pytest.skip("this CPU uses the portable rank tables")
    assert pack_map(packed, rec.around, first)
    prior = rng.normal(size=(n, 2)).astype("f")
    lack = rng.normal(size=len(Y)).astype("f")
    numbers = (n, first, near.shape[1], around.shape[1], rec.ranked, len(rec.sizes), rec.middle, _ranks._ENTROPY)
    scales = tuple(x.numpy() for x in rec.fixed)
    for missing in (None, lack):
        g, r = prior.copy(), np.empty(n, "f")
        assert _host.invoke("rank_forces", (Y, near, around, *scales, g, r, missing), numbers, 1)
        for nt in (1, 4, 8):
            grad, radii = prior.copy(), np.empty(n, "f")
            args = (Y, *packed[:2], *scales, grad, radii, missing, packed[2])
            assert _host.invoke("packed_forces", args, numbers, nt)
            assert np.linalg.norm((grad-g).astype(float)) <= 3e-6 * np.linalg.norm(g.astype(float))
            np.testing.assert_allclose(radii, r, atol=0, rtol=2e-6)
            if nt == 1:
                first_result = grad, radii
            else:
                np.testing.assert_array_equal(grad, first_result[0])
                np.testing.assert_array_equal(radii, first_result[1])


def test_query_products_keep_one_complete_chart_in_a_small_workspace(monkeypatch):
    from meridian import MERIDIAN, _place

    x = np.random.default_rng(1974).normal(size=(549, 11)).astype('f')
    model = MERIDIAN(device="cpu", n_components=4, n_epochs=16).fit(x[:537])
    original = model.embedding_.copy()
    expected = model.transform(x[537:])
    monkeypatch.setattr(_place, "_WORK_BYTES", 1)
    np.testing.assert_array_equal(model.transform(x[537:]), expected)
    np.testing.assert_array_equal(model.embedding_, original)


@pytest.mark.parametrize("dim,centers,width", [(1, 1, 1), (9, 71, 4), (30, 800, 33), (303, 129, 65)])
@xp.on_host
def test_host_projection_keeps_rounded_scores_and_stable_ties(dim, centers, width):
    from meridian import _host
    from meridian._host import ops

    if not _host.available():
        pytest.skip("optional CPU accelerator not installed")
    rng = np.random.default_rng(188)
    x = rng.standard_normal((131, dim), dtype=np.float32)
    z = rng.standard_normal((centers, dim), dtype=np.float32)
    x[::3] += np.float32(1000)
    z[1::5] = z[0]
    x[0] = z[0]
    a, c = xp.from_numpy(x), xp.from_numpy(z)
    c2 = c.square().sum(1)
    assigned = ops.project_patches(a, c, c2)
    soft = ops.project_patches(a, c, c2, width)
    for pair, scores, k in (
        (assigned, ops.addmm_bt(c2, a, c, alpha=-2.0), 1),
        (soft, (a.square().sum(1, keepdim=True) + c2 - 2 * ops.mm_bt(a, c)).clamp_min(0), width),
    ):
        expected = np.argsort(scores.numpy(), 1, kind="stable")[:, :k]
        np.testing.assert_array_equal(pair[1].numpy().reshape(-1, k), expected)
        values = np.take_along_axis(scores.numpy(), expected, axis=1)
        np.testing.assert_array_equal(pair[0].numpy().reshape(-1, k), values)
    label, order = ops.project_lists(a, c, width)
    ref = ops.center_distances(a.double(), c.double(), c.double().square().sum(1)).numpy()
    labels = ref.argmin(1)
    np.testing.assert_array_equal(label.numpy(), labels)
    ref[np.arange(len(x)), labels] = -1
    np.testing.assert_array_equal(order.numpy(), np.argsort(ref, axis=1, kind="stable")[:, :width])


@xp.on_host
def test_mutual_rows_keep_root_order_and_bridge_multiplicity():
    from meridian import _host
    from meridian.geodesic import _device_components
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    n, k = 257, 9
    rng = np.random.default_rng(87)
    ids = rng.integers(n, size=(n, k + 2), dtype="i")
    nb = ids[:, :k]
    nb[:, 0] = (np.arange(n) - 1) % n
    nb[:, 1] = nb[:, 2] = (np.arange(n) + 1) % n
    patch = np.arange(n, dtype='i8') // 17
    linked = np.zeros((n, n), bool)
    linked[np.arange(n)[:, None], nb] = True
    both = linked & linked.T
    local = both & (patch[:, None] == patch)
    count, expected = connected_components(csr_matrix(local), directed=False)
    bridges = np.zeros((count, count), 'i')
    for i, row in enumerate(nb):
        for j in row:
            if i < j and both[i, j] and expected[i] != expected[j]:
                a, b = sorted((expected[i], expected[j]))
                bridges[a, b] += 1
    for block in (k, 123 * k, n * k):
        values = _device_components(xp.from_numpy(nb), xp.from_numpy(patch), 1, block)
        assert values is not None and values[1] == count
        np.testing.assert_array_equal(values[0], expected)
        np.testing.assert_array_equal(values[2].toarray(), bridges)


def test_competing_translations_reuse_patch_rows_and_edges_in_order():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(872)
    n, m, k, trials = 513, 33, 15, 5
    xy = rng.normal(size=(n, 2)).astype('f')
    delta = rng.normal(size=(trials, 7, 2)).astype('f')
    active = rng.random((trials, 7)) < .5
    rows = rng.permutation(np.arange(0, n, 2)).astype('i')
    piece = rng.integers(7, size=n, dtype='i')
    order = piece[rows].astype('i8')
    piece[1::2] = -1
    request = np.full(n, -1, 'i')
    request[rows] = np.arange(len(rows))
    # Short, non-contiguous runs include the last code in a three-byte row.
    component = rng.integers(-1, 3, n, dtype='i')
    component[:3] = 0
    component[3:256] = 1
    base, size = np.empty(n, 'i8'), np.empty(1, 'i8')
    starts = np.array([0, 5, 17, m], 'i')
    columns = rng.permutation(m).astype('i')
    assert _host.invoke('target_layout', (component, starts, columns, base, size))
    code = rng.integers(256, size=size[0], dtype='u1')
    def data(*shape):
        return rng.random(shape, dtype='f')
    table = (data(m, 2), data(m), data(m), code, base, component, starts,
             columns, data(3, 2), data(3, 3), data(n))
    src = xy[rows]
    expected = np.zeros((trials, len(rows)), 'f')
    edge_cost = np.empty_like(expected)
    graph = (rng.integers(n, size=(n, k), dtype='i'), rng.integers(65536, size=(n, k), dtype='u2'),
             np.arange(n + 1, dtype='i8') * 3, rng.integers(n, size=3*n, dtype='i'),
             rng.integers(65536, size=3*n, dtype='u2'))
    far = (rng.integers(n, size=(n, 6), dtype='i'), np.arange(n + 1, dtype='i8') * 6,
           rng.integers(n, size=6*n, dtype='i'), rng.integers(2, size=6*n, dtype='u1'),
           data(2), data(2), 1 + data(2))
    params = len(rows), k, 6, 3
    for i, shift in enumerate(delta):
        moved = src + shift[order]
        args = src, moved, rows, *table, expected[i]
        assert _host.invoke('patch_change', args, (len(rows), 1.21, .91), 1)
        args = xy, moved, rows, piece, *graph, *far, edge_cost[i]
        assert _host.invoke('link_change', args, params, 1)
    edge_cost[~active[:, order]] = 0
    for threads in (1, 4, 8):
        actual = np.zeros_like(expected)
        args = src, delta, order, request, *table, actual
        assert _host.invoke('changes', args, (n, len(rows), 7, 1.21, .91), threads)
        np.testing.assert_array_equal(actual, expected)
        actual.fill(np.nan)
        args = xy, delta, rows, piece, *graph, *far, active, actual
        assert _host.invoke('link_change', args, params, threads)
        np.testing.assert_array_equal(actual, edge_cost)


def test_blocked_householder_ql_keeps_all_columns_and_repeated_roots():
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(123)
    n = 193
    a = rng.standard_normal((n, 17))
    gram = a @ a.T
    roots, vec = np.empty(n), np.empty_like(gram)
    assert _host.invoke('eigh', (gram, roots, vec))
    assert np.all(np.diff(roots) >= 0)
    tol = 32 * n * np.finfo(gram.dtype).eps
    assert np.linalg.norm(gram @ vec - roots * vec) <= tol * np.linalg.norm(gram)
    assert np.linalg.norm(vec.T @ vec - np.eye(n)) <= tol * np.sqrt(n)


@pytest.mark.parametrize('width', [3, 16, 31, 257])
def test_probe_screen_preserves_one_ulp_incumbents(width):
    from meridian import _host
    if not _host.available():
        pytest.skip("requires the compiled CPU wheel")
    rng = np.random.default_rng(211)
    q = rng.standard_normal((19, width), 'f')
    x = rng.standard_normal((115, width), 'f')
    x[1:4] = q[4]
    x[2] = np.nextafter(x[2], np.float32(0))
    x[9] = 0
    q[1] = 0
    order = rng.permutation(len(q)).astype('i')
    for exponent in (-82, -60, 0, 58):
        a, b = np.ldexp(q, exponent), np.ldexp(x, exponent)
        # Infinite cutoffs force the full float32 scan. A finite cutoff
        # on either side of the answer must give the same strict order.
        exact = np.full((len(q), 1), np.inf, 'f')
        ids = np.full(exact.shape, -1, 'i')
        args = a, order, b
        assert _host.invoke('merge_rows', (*args, exact, ids), (len(q),), 1)
        assert np.isfinite(exact).all()
        for bound in (exact, np.nextafter(exact, np.float32(np.inf)),
                      np.nextafter(exact, np.float32(-np.inf))):
            found, labels = bound.copy(), np.full_like(ids, -1)
            for workers in (8, 4):
                assert _host.invoke('merge_rows', (*args, found, labels), (len(q),), workers)
                np.testing.assert_array_equal(found, np.minimum(exact, bound))
                np.testing.assert_array_equal(labels, np.where(exact < bound, ids, -1))


def test_direct_maps_match_with_different_worker_counts(tmp_path):
    """Exercise direct fitting, including the tall matrix × vector product."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[1] / 'src')
    worker = r"""
import sys
import numpy as np
from meridian import MERIDIAN

outputs = {}
for name, seed, n, d, options in (
        ('core', 29333, 411, 12, dict(core=True)),
        ('compression', 29591, 815, 15, dict(compression=.2)),
        ('wide', 29594, 1211, 26, dict(n_neighbors=65)),
        ('wider', 29595, 635, 18, dict(n_neighbors=257)),
        ('four', 29462, 1231, 16, dict(n_components=4)),
        ('eight', 29463, 701, 19, dict(n_components=8))):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype('f')
    q = rng.normal(size=(23, d)).astype('f')
    model = MERIDIAN(device='cpu', seed=39, n_epochs=33, **options).fit(x)
    layout = model.embedding_.copy()
    outputs[name] = layout
    outputs[name + '_query'] = model.transform(q)
    np.testing.assert_array_equal(model.embedding_, layout)
assert 'torch' not in sys.modules
np.savez(sys.argv[1], **outputs)
"""
    previous = None
    for workers in (1, 8, 4):
        env = dict(os.environ, PYTHONPATH=src, NUMBA_CACHE_DIR=str(tmp_path / 'cache'))
        for var in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            env[var] = str(workers)
        path = tmp_path / f'maps_{workers}.npz'
        subprocess.run([sys.executable, '-c', worker, str(path)], env=env, check=True, timeout=300)
        with np.load(path) as result:
            if previous is None:
                previous = dict(result)
            assert set(result.files) == set(previous)
            for name in result.files:
                assert np.isfinite(result[name]).all()
                np.testing.assert_array_equal(result[name], previous[name], err_msg=name)


@pytest.mark.parametrize("shape", [(8, 8), (16, 120), (72, 40), (120, 24), (640, 768)])
def test_packed_real_transform_with_unaligned_storage(shape):
    from meridian import _host
    from meridian._mesh_cpu import _pack
    from scipy import fft

    m, n = shape
    if not _host.invoke("fourier_support", (), shape):
        pytest.skip("this processor uses the portable transform")
    rng = np.random.default_rng(543)
    grid = rng.standard_normal(shape, dtype=np.float32)
    signal = fft.rfft2(grid.astype(float), s=(2*m, 2*n))
    expected, filters = [], []
    for _ in range(2):
        quarter = rng.standard_normal((n + 1, m + 1), dtype=np.float32)
        full = np.concatenate((quarter.T, quarter.T[-2:0:-1]))
        expected.append(fft.irfft2(signal * full)[:m, :n])
        filters.append(_pack(quarter, 1))
    length = 2 * m * len(filters[0])
    buffers = [np.full(length + 2, np.nan, dtype="f") for _ in range(2)]
    first, second = (b[1:-1] for b in buffers)
    reference = []
    for workers in (1, 4, 8):
        for two in (True, False):
            first[:] = second[:] = np.nan
            first[:m*n] = grid.ravel()
            args = first, second if two else None, filters[0], filters[1] if two else None
            assert _host.invoke("convolve", args, shape, workers)
            outputs = (first, second) if two else (first,)
            for j, value in enumerate(outputs):
                actual = value[:m*n].reshape(shape)
                error = np.linalg.norm(actual - expected[j]) / np.linalg.norm(expected[j])
                assert error < 3e-6
                if j == len(reference):
                    reference.append(actual.copy())
                np.testing.assert_array_equal(actual, reference[j])
            assert all(np.isnan(b[[0, -1]]).all() for b in buffers)


def test_load_legacy_torch_zip_checkpoint_without_torch(tmp_path, monkeypatch):
    """MERIDIAN.load() decodes legacy PyTorch 2.x ZIP tensor pickles even when torch is absent."""
    import io
    import pickle
    import subprocess
    import sys
    import types
    import zipfile
    from meridian import MERIDIAN

    x = np.random.default_rng(19).normal(size=(160, 8)).astype(np.float32)
    m = MERIDIAN(device="cpu", n_epochs=20, seed=0).fit(x)
    ref_emb = m.embedding_.copy()
    ref_tr = m.transform(x[:24]).copy()

    # Build a byte-exact PyTorch 2.x ZIP-format pickle using temporary stub modules
    # (works identically whether torch is installed or absent in the test environment).
    st_map = {
        np.dtype(np.float32): "FloatStorage",
        np.dtype(np.float64): "DoubleStorage",
        np.dtype(np.int64): "LongStorage",
        np.dtype(np.int32): "IntStorage",
        np.dtype(np.int16): "ShortStorage",
        np.dtype(np.uint8): "ByteStorage",
        np.dtype(np.int8): "CharStorage",
        np.dtype(np.bool_): "BoolStorage",
    }
    fake_torch = types.ModuleType("torch")
    fake_utils = types.ModuleType("torch._utils")
    fake_storage = types.ModuleType("torch.storage")
    st_classes = {}
    for dt, st_name in st_map.items():
        cls = type(st_name, (), {"__module__": "torch"})
        setattr(fake_torch, st_name, cls)
        st_classes[dt] = cls

    def _rebuild_tensor_v2(*args):
        return args
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    fake_utils._rebuild_tensor_v2 = _rebuild_tensor_v2

    def _load_from_bytes(blob):
        return blob
    _load_from_bytes.__module__ = "torch.storage"
    _load_from_bytes.__qualname__ = "_load_from_bytes"
    fake_storage._load_from_bytes = _load_from_bytes

    def _fake_device(*args):
        return "cpu"
    _fake_device.__module__ = "torch"
    _fake_device.__qualname__ = "device"
    fake_torch.device = _fake_device

    class _DevProxy:
        def __reduce__(self):
            return (_fake_device, ("cpu",))

    def _pack_torch_zip(arr: np.ndarray) -> bytes:
        arr = np.ascontiguousarray(arr)
        sentinel = object()
        st_cls = st_classes[arr.dtype]

        class _InnerPickler(pickle.Pickler):
            def persistent_id(self, obj):
                if obj is sentinel:
                    return ("storage", st_cls, "0", "cpu", int(arr.size))
                return None

        strides = tuple(s // arr.dtype.itemsize for s in arr.strides)

        class _TensorProxy:
            def __reduce__(self):
                return (_rebuild_tensor_v2, (sentinel, 0, arr.shape, strides, False, {}))

        inner_buf = io.BytesIO()
        _InnerPickler(inner_buf, protocol=2).dump(_TensorProxy())
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("archive/data.pkl", inner_buf.getvalue())
            zf.writestr("archive/data/0", arr.tobytes())
        return zbuf.getvalue()

    class _OuterProxy:
        def __init__(self, blob: bytes):
            self.blob = blob
        def __reduce__(self):
            return (_load_from_bytes, (self.blob,))

    from meridian._native.buffer import View
    state = dict(m.__dict__)
    converted = 0
    ckpt = tmp_path / "legacy_v0240.pkl"
    state["_dev_cache"] = {"device": _DevProxy()}
    state["_legacy_device_attr"] = _DevProxy()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", fake_torch)
        mp.setitem(sys.modules, "torch._utils", fake_utils)
        mp.setitem(sys.modules, "torch.storage", fake_storage)
        for k, v in list(state.items()):
            if isinstance(v, View):
                state[k] = _OuterProxy(_pack_torch_zip(v.numpy()))
                converted += 1
        assert converted >= 4
        with open(ckpt, "wb") as f:
            pickle.dump(state, f, protocol=4)
        ckpt_whole = tmp_path / "legacy_v0240_whole.pkl"
        whole = MERIDIAN.__new__(MERIDIAN)
        whole.__dict__.update(state)
        with open(ckpt_whole, "wb") as f:
            pickle.dump(whole, f, protocol=4)

    np.save(tmp_path / "x.npy", x[:24])
    script = f"""
import sys, numpy as np
class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")
        return None
sys.meta_path.insert(0, _BlockTorch())
from meridian import MERIDIAN
m = MERIDIAN.load({str(ckpt)!r})
mw = MERIDIAN.load({str(ckpt_whole)!r})
assert "torch" not in sys.modules
np.testing.assert_array_equal(mw.embedding_, m.embedding_)
np.save({str(tmp_path / 'emb.npy')!r}, m.embedding_)
x = np.load({str(tmp_path / 'x.npy')!r})
np.save({str(tmp_path / 'tr.npy')!r}, m.transform(x))
"""
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "emb.npy"), ref_emb)
    np.testing.assert_allclose(np.load(tmp_path / "tr.npy"), ref_tr, atol=1e-6, rtol=1e-6)
