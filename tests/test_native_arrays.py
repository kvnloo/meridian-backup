"""End-to-end and arithmetic checks for the native CUDA implementation."""

from __future__ import annotations

import builtins
import gc
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from meridian import MERIDIAN


def test_import_is_lazy():
    script = """
import sys
class Reject:
    def find_spec(self, name, *a):
        assert name.split('.')[0] not in {'torch', 'triton', 'numba', 'cuda'}, name
sys.meta_path.insert(0, Reject())
from meridian import MERIDIAN
assert MERIDIAN().n_components == 2
"""
    import meridian

    env = dict(os.environ, PYTHONPATH=str(Path(meridian.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-Bc", script], env=env, check=True)


@pytest.fixture
def device():
    from meridian import _arrays as xp

    dev = xp._device(MERIDIAN(device="cuda"))
    if dev is None:
        pytest.skip("requires a GPU supporting the native array path")
    return dev


@pytest.fixture
def gpu(device):
    from meridian import _arrays as xp
    from meridian._native import api, runtime

    assert not xp.native()
    token = xp._active.set(api)
    try:
        with runtime.execute(device):
            yield api
    finally:
        xp._active.reset(token)
    assert device.depth == 0 and device.planner is None


@pytest.mark.parametrize("path,kind", [("direct", "u2"), ("resident", "u4"), ("mapped", "u8")])
def test_count_fit_without_tensor_runtime(device, monkeypatch, tmp_path, path, kind):
    from meridian import _arrays as xp, meridian as engine

    # A signed cast would put the upper half of these counts on the wrong
    # side of the origin. Span the sign bit of all three unsigned formats.
    rng = np.random.default_rng(47)
    center = 1 << (8 * np.dtype(kind).itemsize - 1)
    x = rng.integers(center - 32_000, center + 32_000, size=(827, 17), dtype=kind)
    x.flags.writeable = False
    copy = x.copy()
    old = builtins.__import__

    def check(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "numba", "triton", "cuda"}, name
        return old(name, *args, **kwargs)

    route = {"rows": "all", "reason": None}
    if path == "mapped":
        monkeypatch.setattr(engine, "_all_rows_memory", lambda *a, **kw: 1 << 60)
        route["streamed"] = True
    if path == "direct":
        # Row count no longer switches from the all-row law. Exercise its
        # fallback explicitly, with a reported denial and full reference.
        route["reason"] = "all-row path unavailable"
        monkeypatch.setattr(MERIDIAN, "_optimize_every_row", lambda *a, **kw: route["reason"])
    gc.collect()
    live = device.live
    with monkeypatch.context() as guard:
        guard.setattr(builtins, "__import__", check)
        m = MERIDIAN(device="cuda", n_epochs=35, atlas_size=900 if path == "direct" else 200)
        if path == "mapped":
            with pytest.warns(RuntimeWarning, match="streaming host-backed tables"):
                y = m.fit_transform(x)
        else:
            y = m.fit_transform(x)
        assert m._native_fit and m._every_row == (path != "direct")
        assert y.dtype == np.float32 and np.isfinite(y).all()
        assert m.fit_route_ == route
        assert np.array_equal(y, m.transform(x))
        p = tmp_path / "map"
        m.save(p)
        n = MERIDIAN.load(p)
        assert np.array_equal(n.transform(x), y) and np.array_equal(n.embedding_, y)
        assert np.array_equal(copy, x) and not xp.native()
        del n, m, y
    gc.collect()
    assert device.pins == 0 and device.live == live and device.depth == 0


@pytest.mark.parametrize("d,n,k", [(3, 4097, 256), (33, 257, 1), (529, 521, 60)])
def test_nearest_ties_and_cancellation(gpu, d, n, k):
    from meridian._native.products import nearest

    rng = np.random.default_rng(5)
    # Exactly represented small integer offsets. Even double products of
    # differences are exact here, but expanded distances in single are not.
    x = (rng.integers(-7, 8, (n, d)) + 2**20).astype("f")
    q = x[:137].copy()
    x[137::2] = x[0]
    ids, r = nearest(gpu.as_tensor(x, device="cuda"), gpu.as_tensor(q, device="cuda"), k, 0)
    for a in range(0, len(q), 11):
        b = min(a + 11, len(q))
        diff = q[a:b, None].astype("d") - x
        scores = np.einsum("ijk,ijk->ij", diff, diff)
        scores[np.arange(b - a), np.arange(a, b)] = np.inf
        order = np.argsort(scores, kind="stable")[:, :k]
        actual = np.take_along_axis(scores, order, axis=1)
        assert np.array_equal(ids[a:b].cpu().numpy(), order)
        assert np.array_equal(r[a:b].cpu().numpy(), np.sqrt(actual).astype("f"))


def test_center_distances_and_prefixes_near_ties(gpu):
    from meridian._screen import _Order
    from meridian._graph_cuda import _squared_distances

    # Integer inputs scaled within 53 exact significant bits, with enough
    # duplicates to force the rank boundary through a long tie.
    x = np.random.default_rng(8).integers(-9, 10, size=(65 + 1027, 41)).astype("f")
    x += np.float32(2**19)
    x[102:] = x[65]
    q, ref = x[:65], x[65:]
    a, c = [gpu.as_tensor(v, device="cuda") for v in (q, ref)]
    delta = q.astype("d")[:, None] - ref
    expected = np.einsum("ijk,ijk->ij", delta, delta)
    actual = gpu.cat([r for _, r in _squared_distances(a, c)])
    assert np.array_equal(actual.cpu().numpy(), expected)
    order = _Order(a, c)
    # Query rows are physically reordered now; make every requested prefix
    # again in the original order, including an overflowing row.
    actual = order._make(1, 128, order.order.argsort())
    assert np.array_equal(actual.cpu().numpy(), expected.argsort(kind="stable")[:, 1:128])


@pytest.mark.parametrize("m,n", [(128, 128), (512, 256), (71, 39)])
def test_real_fft_independent_spectrum_and_inverse(gpu, m, n):
    x = np.random.default_rng(41).normal(size=(3, n, m)).astype("f")
    a = gpu.as_tensor(x, device="cuda").transpose(1, 2)
    expected = x.transpose(0, 2, 1).astype("d")
    ref = np.fft.rfft2(expected)
    freq = gpu.fft.rfft2(a)
    original = freq.cpu().numpy()
    back = gpu.fft.irfft2(freq, s=(m, n)).cpu().numpy()
    assert np.array_equal(original, freq.cpu().numpy())
    assert np.linalg.norm(original - ref) < 5e-6 * np.linalg.norm(ref)
    assert np.linalg.norm(back - expected) < 5e-6 * np.linalg.norm(expected)


def test_lower_median_preserves_bits(gpu):
    from meridian._native.order import median_float

    x = np.resize(np.array([-1.0, -0.0, 0.0, 2.0, np.inf, -np.inf], "f"), 65537)
    x[[2001, 3103]] = np.nan
    x.view("u4")[2001] |= 3
    q = gpu.as_tensor(x, device="cuda")
    for omit in (True, False):
        answer = median_float(q, omit).cpu().numpy()
        # As in a full stable sort, NaNs rank last. Non-omitting
        # reductions return the last ranked item when there are any.
        y = x[np.argsort(x, kind="stable")]
        scalar = y[(len(x) - np.isnan(x).sum() - 1) // 2] if omit else y[-1]
        assert answer.view("u4") == scalar.view("u4")


@pytest.mark.parametrize("fail", [None, "host", "storage", "pool"])
def test_capture_advances_exactly_once(gpu, device, monkeypatch, fail):
    from meridian._native import graph

    x = gpu.zeros(31, device="cuda")
    calls = []
    allocate = device.allocate

    def reserve(n):
        if fail == "pool" and calls == [False] and device.planner is None:
            raise graph.DeviceFull("refused the recording arena")
        return allocate(n)

    def step(refresh_box=False):
        calls.append(refresh_box)
        v = x + 2.0
        if len(calls) == 2:
            if fail == "host":
                x.cpu()
            if fail == "storage":
                gpu.zeros(113, device="cuda")
        x.add_(v)

    with monkeypatch.context() as m:
        m.setattr(device, "allocate", reserve)
        captured = graph.steady(step, False)
    assert device.planner is None and (captured is None) == (fail is not None)
    for j in range(5):
        if j:
            step() if captured is None else captured.replay()
        assert np.all(x.cpu().numpy() == 2 * (2 ** (j + 1) - 1))
    if captured is not None:
        captured.reset()
        with pytest.raises(RuntimeError):
            captured.replay()


@pytest.mark.parametrize("unified", [True, False])
def test_host_capacity_respects_ancestor_and_namespace(tmp_path, unified):
    from meridian.meridian import free_memory

    info = tmp_path / "meminfo"
    group = tmp_path / "group"
    root = tmp_path / "hierarchy"
    info.write_text("MemAvailable: 12000 kB\n")
    group.write_text(("0:" if unified else "5:cpu,memory,blkio") + ":/team/worker\n")
    limit = "memory.max" if unified else "memory.limit_in_bytes"
    usage = "memory.current" if unified else "memory.usage_in_bytes"
    reclaim = "inactive_file" if unified else "total_inactive_file"
    for path, used in [(root, 800), (root / "team", 970), (root / "team/worker", 100)]:
        path.mkdir()
        (path / limit).write_text("1000")
        (path / usage).write_text(str(used))
        (path / "memory.stat").write_text(f"{reclaim} 25\n")
    kwargs = dict(
        meminfo_path=str(info),
        proc_cgroup_path=str(group),
        cgroup_v1_dir=str(root if not unified else tmp_path / "none"),
        cgroup_v2_dir=str(root if unified else tmp_path / "none"),
    )
    assert free_memory(**kwargs) == 55
    group.write_text(("0:" if unified else "5:memory") + ":/\n")
    assert free_memory(**kwargs) == 225


def test_returned_storage_is_claimed_exactly_once():
    """A finalizer may return a second allocation while the first is being claimed."""
    from meridian._native.driver import Device

    owner = Device.__new__(Device)
    stream = object()
    pending = [(1024, 256, stream)]

    class Returned(list):
        def ready(self, value):
            if pending:
                self.append(pending.pop())
            return value

        def __getitem__(self, index):
            return self.ready(super().__getitem__(index))

        def pop(self):
            return self.ready(super().pop())

    owner.returned = Returned([(2048, 256, stream)])
    first = owner.acquire(256, stream)
    second = owner.acquire(256, stream)
    assert {first, second} == {1024, 2048}
    assert not owner.returned


def test_driver_errors_are_not_all_shortages():
    from meridian._stream import _mapping, HostMemoryShortage

    for code in (2, 205, 304, 800, 801):
        with pytest.raises(HostMemoryShortage, match="host memory"):
            _mapping((code,), "test")
    for code in (201, 700):
        with pytest.raises(RuntimeError) as exc:
            _mapping((code,), "test")
        assert not isinstance(exc.value, HostMemoryShortage)


def test_requery_finds_distinct_near_coincidences(device):
    m = MERIDIAN(device="cuda", n_epochs=44)
    rng = np.random.default_rng(34)
    a = rng.normal(size=(2, 12)).astype("f")
    x = (a[np.arange(1536) % 2] + rng.normal(0, 1e-5, size=(1536, 12))).astype("f")
    m.fit(x)
    assert len(np.unique(m._X_ref.numpy(), axis=0)) == len(x)
    assert np.array_equal(m.transform(x), m.embedding_)


def test_host_checkpoint_with_older_driver():
    # Loading a host array must not depend on the stream-pool ABI in the
    # optional runtime. Fake an older libcuda, not an active context.
    script = """
import ctypes
from unittest.mock import patch
import numpy as np
from meridian import MERIDIAN, _arrays
class Partial:
    def __getattr__(self, name):
        if name == 'cuMemPoolCreate':
            raise AttributeError(name)
        def unavailable(*args):
            raise AssertionError('must not start a context on an unsupported driver')
        return unavailable
loader = ctypes.CDLL
with patch.object(ctypes, 'CDLL', lambda name, *a, **kw:
                  Partial() if name == 'libcuda.so.1' else loader(name, *a, **kw)):
    from meridian._native.linear import Matrix
    assert Matrix.host(np.arange(9)).tolist() == list(range(9))
    assert _arrays._device(MERIDIAN(device='cuda')) is None
"""
    import meridian

    env = dict(os.environ, PYTHONPATH=str(Path(meridian.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-Bc", script], env=env, check=True)


@pytest.mark.parametrize("error", ["mmap", 304, 700])
def test_optional_upload_buffers(gpu, device, monkeypatch, error):
    from types import SimpleNamespace
    from meridian import _affine
    from meridian._native import ffi

    monkeypatch.setattr(_affine, "_step", lambda d: 32)
    x = np.arange(115 * 19).reshape(115, 19).astype("f")
    attempts = []

    def refuse(*args, **kw):
        attempts.append(True)
        if error == "mmap":
            raise OSError("no room for a temporary mapping")
        return (error,)

    if error == "mmap":
        monkeypatch.setattr(gpu, "mmap", SimpleNamespace(mmap=refuse, MAP_PRIVATE=2, MAP_ANONYMOUS=32))
    else:
        monkeypatch.setattr(ffi, "cuMemHostRegister", refuse)
    if error == 700:
        with pytest.raises(RuntimeError, match="700"):
            list(_affine._upload(x, "cuda"))
    else:
        result = np.vstack([tile.cpu().numpy() for _, tile in _affine._upload(x, "cuda")])
        assert np.array_equal(result, x)
    assert attempts and not device.pins


def test_raw_device_arguments_refuse_host_views(gpu):
    from meridian._native import numeric
    from meridian._native.buffer import View, state

    host = View.host(np.ones(5, dtype="f"))
    with pytest.raises(ValueError, match="host"):
        state().launch('extern "C" __global__ void unused(float*){}', b"unused", (host,), 1)
    with pytest.raises(ValueError, match="host"):
        numeric.ref(host)


def test_cpu_retry_of_second_chunk_restarts_from_original_reference(device, monkeypatch):
    pytest.importorskip("torch")
    x = np.random.default_rng(7).normal(size=(1000, 11)).astype("f")
    model = MERIDIAN(device="cuda", n_epochs=40, seed=0, atlas_size=128).fit(x[:800])
    assert model._native_fit and model._every_row
    before = model.embedding_.copy()
    query_device = model._query_device
    transitions = []

    def choose(n_queries=0):
        from meridian import _arrays as xp

        if xp.native() and len(model.embedding_) > len(before):
            transitions.append(len(model.embedding_))
            return xp.device("cpu")
        return query_device(n_queries)

    monkeypatch.setattr(model, "_query_device", choose)
    model.partial_fit(x[800:], freeze_reference=True, n_update_epochs=20)
    assert transitions == [928]
    assert len(model.embedding_) == len(model._X_ref) == len(x)
    assert np.array_equal(before, model.embedding_[:len(before)])
    assert np.isfinite(model.embedding_).all()

def test_draw_levels_and_following_words(gpu):
    """One draw uses exponential clocks, while a batch samples the CDF."""
    torch = pytest.importorskip("torch")

    # A moving kernel is bracketed by one level or two adjacent levels.
    weights = np.zeros(14, dtype=np.float32)
    ref = torch.Generator(device="cuda").manual_seed(239)
    gen = gpu.Generator(device="cuda").manual_seed(239)
    for i in range(len(weights) - 1):
        weights.fill(0)
        weights[i:i + 2] = i + 1, len(weights) - i
        a = torch.as_tensor(weights, device="cuda")
        b = gpu.as_tensor(weights, device="cuda")
        for n in (1, 2, 257, 65539):
            if n == 1:
                # A singleton on the current generator uses -log(1-U).
                # Older tensor versions used -log(U); the uniform tape
                # itself is stable. These draws are far from any tie.
                u = torch.rand(len(weights), device="cuda", generator=ref).double()
                score = a / -torch.log1p(-u)
                indices = score.argmax().reshape(1)
            else:
                indices = torch.multinomial(a, n, replacement=True, generator=ref)
            got = gpu.multinomial(b, n, replacement=True, generator=gen)
            assert np.array_equal(got.cpu().numpy(), indices.cpu().numpy())
            x = torch.rand(131, device="cuda", generator=ref)
            y = gpu.rand(131, device="cuda", generator=gen)
            assert np.array_equal(x.cpu().numpy(), y.cpu().numpy())


def test_real_fft_matches_two_axis_order_and_preserves_input(gpu):
    torch = pytest.importorskip("torch")

    for m, n in ((127, 127), (512, 512), (256, 128), (63, 96)):
        x = np.random.default_rng(83).normal(size=(m, n)).astype("f")
        a = gpu.as_tensor(x, device="cuda")
        b = torch.as_tensor(x, device="cuda")
        want = torch.fft.rfft2(b)
        got = gpu.fft.rfft2(a)
        assert got.stride() == want.stride()
        assert np.array_equal(got.cpu().numpy(), want.cpu().numpy())
        back = gpu.fft.irfft2(got, s=(m, n))
        inverse = torch.fft.irfft2(want, s=(m, n))
        assert np.array_equal(back.cpu().numpy(), inverse.cpu().numpy())
        assert np.array_equal(got.cpu().numpy(), want.cpu().numpy())
        assert np.array_equal(a.cpu().numpy(), x)


def test_bounded_sampling_matches_double_clocks_and_counter(gpu):
    torch = pytest.importorskip("torch")

    for n in (1, 255, 257, 6012, 1306127):
        expected = torch.Generator(device="cuda").manual_seed(n)
        observed = gpu.Generator(device="cuda").manual_seed(n)
        a = torch.empty(n, device="cuda", dtype=torch.float64).exponential_(generator=expected)
        b = gpu.empty(n, device="cuda", dtype=gpu.float64).exponential_(generator=observed)
        assert np.array_equal(a.cpu().numpy(), b.cpu().numpy())
        x = torch.rand(129, device="cuda", generator=expected)
        y = gpu.rand(129, device="cuda", generator=observed)
        assert np.array_equal(x.cpu().numpy(), y.cpu().numpy())

@pytest.mark.parametrize("call", ["cuMemHostRegister", "cuMemHostGetDevicePointer"])
@pytest.mark.parametrize("code", [304, 700])
def test_streamed_registration_distinguishes_execution_errors(gpu, device, monkeypatch, call, code):
    from meridian._native import ffi
    from meridian._stream import HostMemoryShortage, Transfer

    unregistered = []
    original = ffi.cuMemHostUnregister

    def track(p):
        unregistered.append(p)
        return original(p)

    with Transfer(gpu.device(f"cuda:{device.index}")) as pool:
        pool.host((97,), gpu.float32)
        monkeypatch.setattr(ffi, call, lambda *args: (code,))
        monkeypatch.setattr(ffi, "cuMemHostUnregister", track)
        with pytest.raises(RuntimeError) as error:
            pool.host((77, 5), gpu.float32)
        assert isinstance(error.value, HostMemoryShortage) == (code == 304)
        assert pool.reserved == 97 * 4
        assert len(unregistered) == int(call == "cuMemHostGetDevicePointer")
    assert not pool.live and not pool.reserved
    assert len(unregistered) == 1 + int(call == "cuMemHostGetDevicePointer")


def test_new_rows_include_exact_copies_and_refill_ties(gpu, monkeypatch):
    from meridian import _graph_cuda as graph, _list_search as lists, _screen as screen

    if gpu.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires signed byte matrix instructions")
    # Features and all squared distances fit in the mantissa, but expanding
    # the norms of the offset points would cancel all the small differences.
    rng = np.random.default_rng(98)
    x = (rng.integers(-3, 4, (291, 65)) + 2**20).astype("f")
    x[50:204] = x[2]
    labels = np.repeat(np.array([0, 2, 3]), [50, 158, 83])
    c = x[[0, 0, 50, 209]]
    q = x[:65].copy()
    # An empty list is the nearest one in the plan, the exact copies in
    # the next. Force repeated spills down to individual reference ranges.
    plan = np.tile(np.array([1, 0, 2], "i2"), (len(q), 1))
    monkeypatch.setattr(screen, "_HITS", 97)
    dev = gpu.device("cuda")
    f = lambda u: gpu.as_tensor(u, device=dev)
    stored = lists.transfer_reference(gpu.as_tensor(x), dev)
    search = graph.ListSearch(stored, f(labels), f(c), plan.shape[1])
    ids = screen.query_knn(search, f(q), f(plan), 15)
    diff = q[:, None].astype("d") - x
    d = np.einsum("ijk,ijk->ij", diff, diff)
    d[:, labels == 3] = np.inf
    assert np.array_equal(ids.cpu().numpy(), np.argsort(d, kind="stable")[:, :15])
    # Without scratch, scan the same lists page by page.
    def refuse(*args, **kwargs):
        raise gpu.cuda.OutOfMemoryError("insufficient memory for reference codes")

    monkeypatch.setattr(screen._Join, "allocate", refuse)
    also, _ = search._within_lists(f(q), f(plan), 15)
    assert np.array_equal(ids.cpu().numpy(), also.cpu().numpy())


def test_query_radii_keep_input_precision_and_lane_order(gpu):
    # In 50 dimensions a warp has two inputs in lanes 0..17 and one
    # elsewhere. Compare to that arithmetic, not to alternate framework
    # versions that used a different reduction tree.
    x = np.random.default_rng(484).standard_normal((53, 15, 50), dtype=np.float32)
    a = np.pad(x * x, ((0, 0), (0, 0), (0, 14)))
    for gap in (32, 16, 8, 4, 2, 1):
        a = a[..., :gap] + a[..., gap:]
    actual = gpu.as_tensor(x, device="cuda").norm(dim=2).cpu().numpy()
    assert np.array_equal(actual, np.sqrt(a[..., 0]))


def test_wide_graph_keeps_distances_in_the_same_precision(gpu):
    from meridian._screen import fit_knn

    if gpu.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires signed byte matrix instructions")
    # The first feature over a 128 KiB coded tile. Pairs separated by
    # one unit near a large dispersed cloud cannot be distinguished by
    # a matrix of expanded norms in single precision.
    rng = np.random.default_rng(45)
    x = rng.integers(-8192, 8192, (256, 1025)).astype("f")
    x[1::2] = x[::2]
    x[1::2, 0] += 1
    order, idx, distances, _, _ = fit_knn(gpu.as_tensor(x, device="cuda"), 15, seed=41)
    moved = x[order.cpu().numpy()].astype("d")
    diff = moved[:, None] - moved[idx.cpu().numpy()]
    d = np.sqrt((diff * diff).sum(axis=2))
    assert np.all(d[:, 0] == 1) and np.all(np.diff(d, axis=1) >= 0)
    assert np.array_equal(distances.cpu().numpy(), d.astype("f"))


def test_save_does_not_duplicate_a_contiguous_reference(tmp_path):
    # Measure in a fresh process, without disturbing any caller's tracing.
    import meridian

    script = """
import sys
import tracemalloc
import numpy as np
from meridian import MERIDIAN
from meridian._native.buffer import View

x = np.arange(4096 * 307, dtype='f4').reshape(4096, 307)
m = MERIDIAN()
m._X_ref = View.host(x)
m._native_fit = True
tracemalloc.start()
m.save(sys.argv[1])
peak = tracemalloc.get_traced_memory()[1]
assert peak < x.nbytes, (peak, x.nbytes)
tracemalloc.stop()
np.testing.assert_array_equal(MERIDIAN.load(sys.argv[1])._X_ref.numpy(), x)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(meridian.__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-Bc", script, str(tmp_path / "model")], env=env, check=True)


@pytest.mark.parametrize("fallback", [False, True])
def test_native_checkpoint_survives_cpu_query(device, monkeypatch, tmp_path, fallback):
    # CPU access borrows the fitted storage. Saving after it must still
    # produce a GPU checkpoint usable without a tensor framework.
    pytest.importorskip("torch")
    from meridian import _arrays as xp

    x = np.random.default_rng(139).standard_normal((1201, 17)).astype("f")
    m = MERIDIAN(device="cuda", n_epochs=40, seed=0).fit(x[:901])
    fitted = m.embedding_.copy()
    query = x[901:]
    original = m.transform_with_diagnostics(query)
    ref = m._X_ref
    if fallback:
        select = MERIDIAN._query_device

        def host(model, n_queries=0):
            return xp.device("cpu") if xp.native() else select(model, n_queries)

        monkeypatch.setattr(MERIDIAN, "_query_device", host)
    else:
        m.device_str = "cpu"
    cpu = m.transform(query)
    assert m._dev_cache["dev"].type == "cpu"
    assert np.all(np.isfinite(cpu)) and np.array_equal(cpu, m.transform(query))
    with pytest.raises(ValueError):
        m.transform(query[:, 1:])
    assert np.array_equal(m.embedding_, fitted)
    if fallback:
        monkeypatch.setattr(MERIDIAN, "_query_device", select)
    m.device_str = "cuda"
    path = tmp_path / "cpu-roundtrip"
    m.save(path)
    original_import = builtins.__import__

    def check(name, *args, **kwargs):
        if name.partition(".")[0] == "torch":
            raise AssertionError("Reloading a GPU fit needs the tensor runtime after a CPU query")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(builtins, "__import__", check)
        restored = MERIDIAN.load(path)
        for candidate in (m, restored):
            now = candidate.transform_with_diagnostics(query)
            assert np.array_equal(candidate.embedding_, fitted)
            for key, values in original.items():
                np.testing.assert_array_equal(now[key], values)
            assert candidate._native_fit
    assert m._X_ref is ref and not xp.native()


@pytest.mark.parametrize("where,code", [("plan", 2), ("replay", 2), ("plan", 6), ("replay", 6)])
def test_fft_memory_retry_and_execution_errors(device, monkeypatch, where, code):
    """Only a vendor allocation refusal should send a fit to streamed storage."""
    from meridian._native import commands, runtime
    from meridian._native.driver import DeviceFull

    gc.collect()
    live = device.live
    library = runtime.local_fft(device.paths["cufft"])
    events = []
    replay = commands._Tape.replay
    playing = False

    def playback(*args, **kwargs):
        nonlocal playing
        playing = True
        try:
            return replay(*args, **kwargs)
        finally:
            playing = False

    monkeypatch.setattr(commands._Tape, "replay", playback)

    class Fourier:
        def __getattr__(self, name):
            return getattr(library, name)

        def cufftXtMakePlanMany(self, *args):
            if where == "plan" and not events:
                events.append(where)
                return code
            return library.cufftXtMakePlanMany(*args)

        def cufftExecR2C(self, *args):
            # Each bound method goes into a command list. Inject only when
            # it is really being replayed, not while recording the list.
            if where == "replay" and not events and playing:
                events.append(where)
                return code
            return library.cufftExecR2C(*args)

    monkeypatch.setattr(device, "fft", None, raising=False)
    monkeypatch.setattr(runtime, "local_fft", lambda path: Fourier())
    raw = np.random.default_rng(71).standard_normal((1979, 19)).astype("f")
    original = raw.copy()
    fit = MERIDIAN(device="cuda", atlas_size=257, n_epochs=56, seed=8)
    if code == 2:  # CUFFT_ALLOC_FAILED
        layout = fit.fit_transform(raw)
        assert fit.fit_route_ == {"rows": "all", "reason": None, "streamed": True}
        assert np.isfinite(layout).all() and layout.shape == (len(raw), 2)
        np.testing.assert_array_equal(fit.transform(raw), layout)
    else:  # CUFFT_EXEC_FAILED
        with pytest.raises(RuntimeError) as error:
            fit.fit(raw)
        assert not isinstance(error.value, DeviceFull)
        del error  # release the traceback, which retains the failed fit
    assert events == [where]
    del fit
    gc.collect()
    assert device.live == live and device.pins == 0
    np.testing.assert_array_equal(raw, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_cost_keeps_small_improvements(gpu, dtype):
    # With u one ULP at 1, a half-weighted proposal has score
    # -(1+u)/4 + round((1+u)**2/2) * (1-u)/2 = -u**2/2.
    # Multiplying the share by the common coefficient first rounds
    # (1-u**2)/4 to 1/4, falsely leaving a tie with the current point.
    u = float(np.finfo(dtype).eps)
    share = gpu.as_tensor(np.array([(1+u)/2], dtype=dtype), device="cuda")
    cost = gpu.as_tensor(np.array([[1+u], [1+u]], dtype=dtype), device="cuda")
    score = gpu.as_tensor(np.full(cost.shape, -(1+u)/4, dtype=dtype), device="cuda")
    score.addcmul_(share, cost, value=(1-u)/2)
    np.testing.assert_array_equal(score.cpu().numpy(), np.full(cost.shape, -u*u/2, dtype=dtype))


def test_default_wheel_image_runs_without_compiler(device, monkeypatch, tmp_path):
    """A release built without a card still contains code for this one."""
    import runpy
    from shutil import copyfile
    from meridian._native import driver, kernels, runtime

    if "nvrtc" not in (runtime.libraries() or {}):
        pytest.skip("NVRTC required to build test wheel image")
    script = Path(__file__).resolve().parents[1] / "packaging" / "build_cuda.py"
    builder = tmp_path / "packaging" / script.name
    builder.parent.mkdir()
    copyfile(script, builder)
    root = tmp_path / "src" / "meridian" / "_native"
    root.mkdir(parents=True)
    image = ('extern "C" __global__ void stamp(int *code) { *code = __CUDA_ARCH__; }', False)
    monkeypatch.setattr(kernels, "__file__", str(root / "kernels.py"))
    monkeypatch.setattr(kernels, "units", lambda: [image])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [str(builder)])
    with monkeypatch.context() as build:
        build.setenv("CUDA_VISIBLE_DEVICES", "")
        runpy.run_path(str(builder), run_name="__main__")

    def no_compile(*args):
        pytest.fail("The default wheel did not supply a CUDA image")

    monkeypatch.setattr(driver, "Compiler", no_compile)
    reader = driver.Device(device.index, device.paths)
    try:
        reader.artifacts.update(kernels.installed(reader.arch, {image}))
        with reader:
            word = reader.allocate(4)
            try:
                reader.launch(image[0], "stamp", (word,), 1, 1)
                assert reader.download(word, (1,), np.int32)[0] == 10 * reader.arch
            finally:
                del word
    finally:
        reader.close()


def test_single_row_append_has_no_within_batch_neighbours(device):
    x = np.random.default_rng(471).standard_normal((91, 3)).astype(np.float32)
    m = MERIDIAN(device="cuda", n_neighbors=1).fit(x[:-1])
    reference = m.embedding_.copy()
    m.partial_fit(x[-1:], freeze_reference=True)
    assert m._native_fit and np.array_equal(m.embedding_[:-1], reference)
    np.testing.assert_array_equal(m.transform(x), m.embedding_)


def test_prepared_images_support_different_neighbourhood_widths(device, monkeypatch):
    from meridian._native import driver, runtime

    runtime.prepare(device)

    def unexpected(*args, **kwargs):
        pytest.fail("A changed neighbourhood reloaded the CUDA compiler")

    monkeypatch.setattr(driver.Compiler, "__init__", unexpected)
    x = np.random.default_rng(37).normal(size=(300, 17)).astype(np.float32)
    for k in (3, 33, 64):
        m = MERIDIAN(device="cuda", n_neighbors=k, n_epochs=35).fit(x[:257])
        assert m._native_fit and np.isfinite(m.transform(x[257:])).all()
        reference = m.embedding_.copy()
        m.partial_fit(x[257:], freeze_reference=True)
        assert np.array_equal(m.embedding_[:257], reference)
        np.testing.assert_array_equal(m.transform(x), m.embedding_)

@pytest.mark.parametrize("dim", [2, 3])
def test_map_search_keeps_equal_distances_in_morton_order_across_pages(gpu, dim):
    from meridian._map_tree import MapTree

    # Include exact repeats and cell edges. The reciprocal of 49 rounded
    # to double and multiplied by 24.5 falls just below the half-span.
    rng = np.random.default_rng(75)
    y = rng.integers(0, 99, (513, dim)).astype(np.float32) * 0.5
    y[0], y[-1] = 0, 49
    y[1:17] = 24.5
    cell = np.minimum((y.astype(np.float64) * (1.0 / 49) * 2**20).astype(np.int64), 2**20 - 1)
    code = np.zeros(len(y), dtype=np.int64)
    for bit in range(20):
        for axis in range(dim):
            code |= ((cell[:, axis] >> bit) & 1) << (bit * dim + axis)
    order = code.argsort(kind="stable")
    tree = MapTree(gpu.as_tensor(y, device="cuda"))
    np.testing.assert_array_equal(tree.order.cpu().numpy(), order)
    cols = [0, 1, 31, 32, 63, 64, 127, 128, 259]
    d2 = np.square(y[:, None] - y[order]).sum(axis=2)
    for own in (False, True):
        if own:
            d2[order, np.arange(len(y))] = np.inf
        query = None if own else gpu.as_tensor(y, device="cuda")
        ids = tree.nearest(query, 260, cols)
        expected = order[d2.argsort(axis=1, kind="stable")[:, cols]]
        np.testing.assert_array_equal(ids.cpu().numpy(), expected)


def test_map_density_uses_the_storage_type_of_the_map(gpu):
    from meridian._map_tree import MapTree

    y = np.array([[0, 0], [0.5, 0.5], [1, 0], [1, 1]], dtype=np.float64)
    # The three occupied quadrants each hold fewer than three rows;
    # every row therefore uses the density of the full unit square.
    radius2 = MapTree(gpu.as_tensor(y, device="cuda")).radius2(3)
    assert radius2.dtype == gpu.float64
    np.testing.assert_allclose(radius2.cpu().numpy(), 3 / (4 * np.pi), rtol=1e-14)


def test_libraries_decoupled_from_nvrtc(monkeypatch):
    """runtime.libraries() discovers libcufft even when nvidia-cuda-nvrtc metadata is absent."""
    from importlib.metadata import PackageNotFoundError
    from meridian._native import runtime

    has_cufft = (runtime._dist_lib("nvidia-cufft", "cufft") or runtime._system_cufft()) is not None
    orig_dist = runtime.distribution

    def fake_dist(name):
        if name.startswith("nvidia-cuda-nvrtc"):
            raise PackageNotFoundError(name)
        return orig_dist(name)

    monkeypatch.setattr(runtime, "distribution", fake_dist)
    runtime.libraries.cache_clear()
    try:
        paths = runtime.libraries()
        if has_cufft:
            assert paths is not None
            assert "cufft" in paths
            assert "nvrtc" not in paths
    finally:
        runtime.libraries.cache_clear()


def test_host_generator_large_n_sparse_permutation():
    """HostGenerator.permutation(n >= 214_748_364, prefix=16) runs in O(prefix) memory and time."""
    from meridian._native.sampling import HostGenerator

    g = HostGenerator(42)
    n = 250_000_000
    p = g.permutation(n, prefix=16)
    assert p.shape == (16,)
    assert p.dtype == np.int64
    assert len(set(p.tolist())) == 16
    assert int(p.min()) >= 0 and int(p.max()) < n


def test_pin_failure_closes_mmap(monkeypatch):
    """api.empty(pin_memory=True) closes anonymous mmap if host pinning raises."""
    import mmap as _mmap
    from meridian._native import api
    from meridian._stream import HostMemoryShortage

    closed = []

    class TrackedMmap(_mmap.mmap):
        def close(self):
            closed.append(True)
            return super().close()

    def boom_pin(a, region):
        raise HostMemoryShortage("injected pin failure")

    monkeypatch.setattr(api.mmap, "mmap", TrackedMmap)
    monkeypatch.setattr(api, "_Pin", boom_pin)
    with pytest.raises(HostMemoryShortage):
        api.empty((128,), dtype=np.float32, device="cpu", pin_memory=True)
    assert closed == [True]


def test_deferred_index_error_and_refresh_data_ptr(monkeypatch):
    """Deferred sticky index checks avoid per-call syncs, isolate nested errors, and Refresh keys on data_ptr()."""
    from meridian._native import api, driver, runtime
    from meridian._native.graph import Refresh

    dev = runtime.device("cuda:0")
    if dev is None:
        pytest.skip("No native CUDA device")

    # 1. Valid indexed read inside execute() performs zero synchronous host stalls.
    def _check_zero_syncs():
        syncs = []
        orig_sync = driver.Stream.synchronize
        monkeypatch.setattr(driver.Stream, "synchronize", lambda s: (syncs.append(1), orig_sync(s))[1])
        try:
            with runtime.execute(dev):
                a = api.arange(8, device=dev.place, dtype=np.float32)
                idx = api.tensor([1, 3, 5], device=dev.place, dtype=np.int64)
                syncs.clear()
                _ = a[idx]
                assert len(syncs) == 0
        finally:
            monkeypatch.setattr(driver.Stream, "synchronize", orig_sync)

    _check_zero_syncs()
    assert dev.live == 0

    # 2. Out-of-bounds index raises IndexError cleanly with zero leaked bytes.
    def _run_oob():
        with runtime.execute(dev):
            a = api.arange(4, device=dev.place, dtype=np.float32)
            bad = api.tensor([99], device=dev.place, dtype=np.int64)
            _ = a[bad]

    with pytest.raises(IndexError):
        _run_oob()
    assert dev.live == 0
    assert dev._deferred_index_error is None

    # 3. Nested execute() abnormal exit clears its sticky flag without leaking to outer execute().
    def _run_nested_isolated():
        with runtime.execute(dev):
            a = api.arange(4, device=dev.place, dtype=np.float32)
            bad = api.tensor([99], device=dev.place, dtype=np.int64)
            with pytest.raises(ValueError):
                with runtime.execute(dev):
                    _ = a[bad]
                    raise ValueError("inner failure")
            good = api.tensor([1], device=dev.place, dtype=np.int64)
            assert float(a[good].item()) == 1.0

    _run_nested_isolated()
    assert dev.live == 0

    # 3b. Outer OOB error set BEFORE a nested execute() that raises a caught exception is preserved.
    def _run_outer_oob_preserved():
        with runtime.execute(dev):
            a = api.arange(4, device=dev.place, dtype=np.float32)
            bad = api.tensor([99], device=dev.place, dtype=np.int64)
            _ = a[bad]
            with pytest.raises(ValueError):
                with runtime.execute(dev):
                    raise ValueError("inner failure")

    with pytest.raises(IndexError):
        _run_outer_oob_preserved()
    assert dev.live == 0
    assert dev.pins == 0

    # 3c. Piggybacked D2H read after indexed op uses a single stream.synchronize() (no secondary sync).
    def _check_single_sync_piggyback():
        syncs = []
        orig_sync = driver.Stream.synchronize
        monkeypatch.setattr(driver.Stream, "synchronize", lambda s: (syncs.append(1), orig_sync(s))[1])
        try:
            with runtime.execute(dev):
                a = api.arange(8, device=dev.place, dtype=np.float32)
                idx = api.tensor([2], device=dev.place, dtype=np.int64)
                syncs.clear()
                v = float(a[idx].item())
                assert v == 2.0
                assert len(syncs) == 1
        finally:
            monkeypatch.setattr(driver.Stream, "synchronize", orig_sync)

    _check_single_sync_piggyback()
    assert dev.live == 0
    assert dev.pins == 0

    # 4. Refresh.__call__ stores GPU data_ptr() (not Python object id()) in its cache key.
    def _check_refresh_key():
        with runtime.execute(dev):
            y = api.zeros((8, 2), device=dev.place, dtype=np.float32)
            grad = api.zeros((8, 2), device=dev.place, dtype=np.float32)
            r = Refresh()
            cache = {"G": 16, "_grad_rep": grad, "_ker_fft": grad}

            def _field(*a, **kw):
                grad.zero_()
                return grad, None

            r(_field, y, 16, cache, None, False)
            assert r.key == (16, y.data_ptr(), None, False)
            assert r.key[1] != id(y)
            r.clear()

    _check_refresh_key()
    assert dev.live == 0


@pytest.mark.parametrize("dim,k", [(2, 65), (3, 15), (4, 15)])
def test_packaged_queries_and_charts_do_not_need_runtime_compilation(device, monkeypatch, dim, k):
    """Both the fitted map and new rows must use only wheel-supplied programs."""
    from meridian._native import driver, kernels, runtime
    from meridian import _place

    runtime.prepare(device)
    # Stage the same sources as a wheel build; exclude unrelated chart widths.
    from meridian import _charts_cuda
    other = {(_charts_cuda.nd_source(d), True) for d in _charts_cuda.ND_WIDTHS if d != dim}
    device.compile(set(kernels.units()) - other)

    def unexpected(*args, **kwargs):
        pytest.fail("A fit or transform requested a missing CUDA image")

    monkeypatch.setattr(driver, "Compiler", unexpected)
    x = np.random.default_rng(45).normal(size=(1031, 13)).astype(np.float32)
    fit = MERIDIAN(device="cuda", n_components=dim, n_neighbors=k, n_epochs=35).fit(x[:1024])
    ref = fit.embedding_.copy()
    assert fit._native_fit and np.isfinite(ref).all()
    q = fit.transform(x[1024:])
    assert np.isfinite(q).all() and q.shape == (7, dim)
    # The last partial workspace panel must address its own query coordinates.
    monkeypatch.setattr(_place, "_WORK_BYTES", 3 * 8 * ((7 * k + 1) // 2 + 2 * dim))
    np.testing.assert_allclose(fit.transform(x[1024:]), q, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(fit.embedding_, ref)


def test_fit_backend_exposes_active_runtime():
    """fit_backend_ reports 'native' or 'cpu' without altering fit_route_."""
    from meridian import MERIDIAN

    x = np.random.default_rng(0).normal(size=(120, 8)).astype(np.float32)
    m_cpu = MERIDIAN(device="cpu", n_epochs=20, seed=0).fit(x)
    assert m_cpu.fit_backend_ == "cpu"
    assert m_cpu.fit_route_ == {"rows": "all", "reason": None}
    m_gpu = MERIDIAN(device="cuda", n_epochs=20, seed=0).fit(x)
    if getattr(m_gpu, "_native_fit", False):
        assert m_gpu.fit_backend_ == "native"
        assert m_gpu.fit_route_ == {"rows": "all", "reason": None}


def test_optional_cublas_parity_and_fallback(monkeypatch):
    """Optional lazy libcublas matches native GEMM on wide matrices and falls back cleanly when absent."""
    from meridian._native import api, runtime

    dev = runtime.device("cuda:0")
    if dev is None:
        pytest.skip("No native CUDA device")
    rng = np.random.default_rng(19)
    a_np = rng.normal(size=(256, 2048)).astype(np.float32)
    b_np = rng.normal(size=(256, 2048)).astype(np.float32)

    def _run_mm():
        with runtime.execute(dev):
            a = api.as_tensor(a_np, device=dev.place)
            b = api.as_tensor(b_np, device=dev.place)
            return (a @ b.T).cpu().numpy()

    out_with = _run_mm()
    if runtime.has_cublas():
        assert isinstance(dev._cublas, tuple)
    old_cb = dev._cublas
    dev._cublas = False
    try:
        out_without = _run_mm()
    finally:
        dev._cublas = old_cb
    assert np.allclose(out_with, out_without, atol=1e-3, rtol=1e-4)
    assert dev.live == 0
    assert dev.pins == 0
