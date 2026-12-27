"""Typed strided views over a NumPy array or a stream-ordered device allocation."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes as ct
import math
import operator
import numpy as np
from .driver import checked, cu
from .numeric import types, broadcast
from .element import elements, _ELEMENT


_active = contextvars.ContextVar("gpu_work", default=None)


@contextlib.contextmanager
def using(gpu):
    token = _active.set(gpu)
    try:
        yield gpu
    finally:
        _active.reset(token)


def state(device=None):
    gpu = _active.get()
    if gpu is None:
        raise RuntimeError("No active CUDA stream")
    if device is not None and device.index not in (None, gpu.index):
        raise ValueError("Expected the active CUDA card")
    return gpu


class Place:
    __slots__ = ("type", "index")

    def __init__(self, spec="cpu", index=None):
        if isinstance(spec, Place):
            self.type = spec.type
            self.index = spec.index
            return
        if isinstance(spec, (int, np.integer)):
            spec, index = "cuda", int(spec)
        dev, sep, num = str(spec or "cpu").partition(":")
        if sep:
            index = int(num)
        if dev not in ("cpu", "cuda") or (index is not None and index < 0):
            raise ValueError(f"Invalid array location: {spec}")
        self.type, self.index = dev, index

    def __hash__(self):
        return hash((self.type, self.index))

    def __str__(self):
        return self.type + (f":{self.index}" if self.index is not None else "")

    def __repr__(self):
        return f"Place({str(self)!r})"

    def __eq__(self, other):
        return isinstance(other, Place) and self.type == other.type and self.index == other.index


HOST = Place()


def location(device):
    target = Place(device)
    return Place("cuda", state(target).index) if target.type == "cuda" else HOST


def shape_of(*shape):
    if len(shape) == 1 and isinstance(shape[0], (list, tuple, np.ndarray)):
        shape = shape[0]
    return tuple(map(operator.index, shape))


def row_steps(shape):
    result = []
    pitch = 1
    for width in reversed(shape):
        result.append(pitch)
        pitch *= max(1, width)
    return tuple(reversed(result))


def span(shape, strides):
    if len(shape) != len(strides) or any(n < 0 for n in (*shape, *strides)):
        raise ValueError("Invalid device extent or stride")
    if 0 in shape:
        return 0
    return 1 + sum((n - 1) * k for n, k in zip(shape, strides))


def axis_at(dim, n):
    k = operator.index(dim)
    if not -n <= k < n:
        raise IndexError(f"Axis {dim} does not exist in {n} dimensions")
    return k % n


def reshape_tuple(shape, count):
    shape = shape_of(*shape)
    if -1 in shape:
        left = -math.prod(shape)
        if left <= 0 or count % left:
            raise ValueError("Ambiguous inferred shape")
        shape = tuple(count // left if n == -1 else n for n in shape)
    if any(x < 0 for x in shape) or math.prod(shape) != count:
        raise ValueError("A reshape must keep the element count")
    return shape


def expand_key(key, shape):
    if not isinstance(key, tuple):
        key = (key,)

    def size(k):
        if k is None or k is Ellipsis:
            return 0
        if isinstance(k, View) and k.dtype.kind == "b":
            return k.ndim
        return 1

    gap = len(shape) - sum(map(size, key))
    if gap < 0 or sum(k is Ellipsis for k in key) > 1:
        raise IndexError("Invalid selection")
    out = []
    for k in key:
        if k is Ellipsis:
            out.extend([slice(None)] * gap)
            gap = 0
        else:
            out.append(k)
    return (*out, *([slice(None)] * gap))


class View:
    __array_priority__ = 1000
    __hash__ = object.__hash__
    _pin = None

    @classmethod
    def host(cls, a, pin=None):
        a = np.asarray(a)
        if a.dtype not in types:
            raise TypeError(f"Unsupported host type {a.dtype}")
        x = cls.__new__(cls)
        x.gpu = None
        x.device = HOST
        x.buffer = a
        x._pin = pin
        x.dtype = a.dtype
        x.shape = a.shape
        x.strides = tuple(s // a.itemsize for s in a.strides)
        x.offset = 0
        x._count = int(a.size)
        return x

    @staticmethod
    def layout(dev, shape, dtype, strides):
        steps = None if strides is None else tuple(strides)
        key = shape, np.dtype(dtype), steps
        form = dev.layouts.get(key)
        if form is None:
            if steps is None:
                steps = row_steps(shape)
            d = key[1]
            if d not in types:
                raise ValueError("Incompatible byte view")
            count = span(shape, steps)
            form = dev.layouts[key] = (shape, d, steps, count * d.itemsize, math.prod(shape))
        return form

    @classmethod
    def _bind(cls, allocation, form, offset):
        shape, d, strides, n, count = form
        if offset < 0 or offset % d.itemsize or (n and offset + n > allocation.size):
            raise ValueError("Incompatible byte view")
        x = cls.__new__(cls)
        x.gpu = allocation.state
        x.device = x.gpu.place
        x.buffer = allocation
        x.dtype = d
        x.shape = shape
        x.strides = strides
        x.offset = offset
        x._address = allocation.ptr + offset if n else 0
        x._count = count
        return x

    @classmethod
    def wrap(cls, allocation, shape, dtype, strides=None, offset=0):
        form = cls.layout(allocation.state, tuple(shape), dtype, strides)
        return cls._bind(allocation, form, offset)

    @classmethod
    def create(cls, *dims, dtype=None, device=None, stride=None):
        shape = shape_of(*dims)
        d = np.dtype(np.float32 if dtype is None else dtype)
        place = device if isinstance(device, Place) else Place(device)
        if place.type == "cuda":
            dev = state(place)
            form = cls.layout(dev, shape, d, stride)
            return cls._bind(dev.allocate(form[3]), form, 0)
        if stride is None:
            stride = row_steps(shape)
        n = span(shape, stride)
        return cls.host(np.ndarray(shape, d, buffer=np.empty(n, d), strides=tuple(s * d.itemsize for s in stride)))

    @classmethod
    def asarray(cls, data, device=None, dtype=None, copy=False):
        if isinstance(data, View):
            return data.to(device=device, dtype=dtype, copy=copy)
        if not isinstance(data, (np.ndarray, np.generic)) and dtype is None:
            k = np.asarray(data).dtype.kind
            if k == "f":
                dtype = "f4"
            if k == "c":
                dtype = "c8"
        a = np.asarray(data, dtype=dtype)
        # Dense count tiles are read as double by every normalization path.
        # Convert unsigned words directly: passing through a signed device
        # integer first would change counts at or above the sign bit.
        if dtype is None and a.dtype.kind == "u" and a.itemsize > 1:
            a = a.astype(np.float64)
        if not a.dtype.isnative:
            a = a.astype(a.dtype.newbyteorder("="))
        if any(s < 0 for s in a.strides):
            a = a.copy()
        if copy:
            a = a.copy()
        x = cls.host(a)
        return x if device is None else x.to(device)

    @property
    def is_cuda(self):
        return self.gpu is not None

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return self.ndim

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def element_size(self):
        return self.dtype.itemsize

    def numel(self):
        return self._count

    def storage_offset(self):
        return self.offset // self.element_size()

    def untyped_storage(self):
        return self

    def nbytes(self):
        return self.buffer.size if self.is_cuda else self.buffer.nbytes

    def get_device(self):
        return self.gpu.index if self.is_cuda else -1

    def data_ptr(self):
        if self.gpu is not None:
            return self._address
        return self.buffer.ctypes.data if self._count else 0

    def __len__(self):
        return self.shape[0]

    def __repr__(self):
        return f"Array({self.shape}, {self.dtype}, {self.device})"

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __array__(self, dtype=None, copy=None):
        if self.is_cuda:
            raise TypeError("Transfer a CUDA array to host explicitly")
        return (
            np.asarray(self.buffer, dtype=dtype)
            if copy is None
            else np.array(self.buffer, dtype=dtype, copy=copy)
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # A caller using the tensor framework on fitted *host* state can
        # view the same NumPy storage, without importing it in a native fit.
        import sys
        caller = sys.modules.get("torch")
        if caller is None:
            return NotImplemented

        def share(obj):
            if isinstance(obj, View):
                if obj.is_cuda:
                    raise TypeError("Transfer a CUDA array to host explicitly")
                return caller.from_numpy(obj.buffer)
            if isinstance(obj, (tuple, list)):
                return type(obj)(map(share, obj))
            if isinstance(obj, dict):
                return {k: share(v) for k, v in obj.items()}
            return obj

        if any(not issubclass(t, (View, caller.Tensor)) for t in types):
            return NotImplemented
        return func(*share(args), **share(kwargs or {}))

    def __reduce__(self):
        if self.is_cuda:
            raise TypeError("Serialize a host copy")
        return type(self).host, (self.buffer,)

    def __deepcopy__(self, memo):
        return self.clone()

    def detach(self):
        return self

    def is_complex(self):
        return self.dtype.kind == "c"

    def is_floating_point(self):
        return self.dtype.kind == "f"

    def is_contiguous(self):
        if not self.numel():
            return True
        expected = 1
        for n, t in zip(reversed(self.shape), reversed(self.strides)):
            if n > 1 and t != expected:
                return False
            expected *= n
        return True

    def new_empty(self, *s, **kw):
        return self.create(
            *s, dtype=kw.pop("dtype", self.dtype), device=kw.pop("device", self.device), **kw
        )

    def new_tensor(self, data, *, dtype=None, device=None):
        return self.asarray(
            data,
            device=self.device if device is None else device,
            dtype=self.dtype if dtype is None else dtype,
            copy=True,
        )

    def new_full(self, size, fill_value, **kw):
        return self.new_empty(size, **kw).fill_(fill_value)

    def new_zeros(self, *s, **kw):
        return self.new_empty(*s, **kw).zero_()

    def new_ones(self, *s, **kw):
        return self.new_empty(*s, **kw).fill_(1)

    def repeat(self, *size):
        repeats = shape_of(*size)
        if len(repeats) < self.ndim or min(repeats, default=0) < 0:
            raise ValueError("Invalid repetition")
        if not self.is_cuda:
            return self.host(np.tile(self.buffer, repeats))
        shape = (1,) * (len(repeats) - self.ndim) + self.shape
        out = self.reshape(*(k for n in shape for k in (1, n)))
        out = out.expand(*(k for pair in zip(repeats, shape) for k in pair))
        return out.reshape(*(r * n for r, n in zip(repeats, shape)))

    def contiguous(self):
        return self if self.is_contiguous() else self.clone()

    def clone(self, *, memory_format=None):
        return self.new_empty(self.shape).copy_(self)

    def fill_(self, value):
        if not self.numel():
            return self
        if self.is_cuda:
            if (
                not isinstance(value, View)
                and value == 0
                and self.is_contiguous()
                and not np.signbit(np.real(value))
            ):
                self.gpu.clear(self.data_ptr(), self.numel() * self.element_size())
            else:
                elements(self.gpu, self, "copy", value)
        else:
            self.buffer.fill(value.item() if isinstance(value, View) else value)
        return self

    def zero_(self):
        return self.fill_(0)

    def copy_(self, source, non_blocking=False):
        if not isinstance(source, View):
            source = self.asarray(source)
        if self is source:
            return self
        if not self.numel():
            return self
        if self.shape != source.shape:
            source = source.expand(self.shape)
        if not self.is_cuda and not source.is_cuda:
            np.copyto(self.buffer, source.buffer, casting="unsafe")
            return self
        q = self.gpu or source.gpu
        if self.is_cuda and source.is_cuda:
            if self.gpu is not source.gpu:
                raise ValueError("Cross-device copy not allowed")
            if self.buffer is source.buffer:
                if (
                    self.offset == source.offset
                    and self.dtype == source.dtype
                    and self.strides == source.strides
                ):
                    return self
                if (
                    self.offset + span(self.shape, self.strides) * self.element_size() > source.offset
                    and source.offset + span(source.shape, source.strides) * source.element_size()
                    > self.offset
                ):
                    source = source.clone()
            if self.is_contiguous() and source.is_contiguous() and self.dtype == source.dtype:
                q.copy(self.data_ptr(), source.data_ptr(), self.numel() * self.element_size())
            else:
                elements(q, self, "copy", source, mode=source.dtype)
            return self
        q.host_access()
        if not self.is_contiguous():
            return self.copy_(source.to(self.device, dtype=self.dtype))
        if self.dtype != source.dtype:
            source = source.to(self.dtype)
        source = source.contiguous()
        n = self.numel() * self.element_size()
        if self.is_cuda:
            if n <= 256 and source._pin is None:
                value = ct.create_string_buffer(source.buffer.tobytes(), 256)
                q.launch(_ELEMENT, "literal", (self, n, value), 1, 256)
                q.read += n
                return self
            checked(cu.cuMemcpyHtoDAsync(self.data_ptr(), source.data_ptr(), n, q.stream.handle))
            q.read += n
            pinned = source._pin
        else:
            checked(cu.cuMemcpyDtoHAsync(self.data_ptr(), source.data_ptr(), n, q.stream.handle))
            q.written += n
            pinned = self._pin
        # Only registered buffers with an independent external lifetime
        # (the host table manager) may be enqueued without waiting.
        if not non_blocking or pinned is None:
            piggy = (
                not self.is_cuda
                and source.is_cuda
                and q._has_deferred_index
                and q.planner is None
                and q._deferred_index_error is not None
                and q._deferred_index_host is not None
            )
            if piggy:
                checked(
                    cu.cuMemcpyDtoHAsync(
                        q._deferred_index_host.ctypes.data,
                        q._deferred_index_error.data_ptr(),
                        4,
                        q.stream.handle,
                    )
                )
                q._has_deferred_index = False
            q.stream.synchronize()
            if piggy:
                if int(q._deferred_index_host.item()):
                    q._deferred_index_error.zero_()
                    raise IndexError("Index out of range")
            elif not self.is_cuda and source.is_cuda and q._has_deferred_index:
                q.check_index_error()
        return self

    def to(self, *args, dtype=None, device=None, copy=False, non_blocking=False, **kw):
        for x in args:
            if isinstance(x, View):
                dtype, device = x.dtype, x.device
            elif (
                isinstance(x, (Place, str, int))
                and (not isinstance(x, str) or x.startswith(("cuda", "cpu")))
            ) or (hasattr(x, "type") and getattr(x, "type") in ("cuda", "cpu")):
                device = x
            else:
                dtype = x
        ty = self.dtype if dtype is None else np.dtype(dtype)
        place = self.device if device is None else location(device)
        if ty == self.dtype and place == self.device and not copy:
            return self
        return self.create(self.shape, dtype=ty, device=place).copy_(self, non_blocking)

    def cpu(self):
        return self.to(HOST)

    def cuda(self, device="cuda"):
        return self.to(device)

    def numpy(self):
        return np.asarray(self)

    def tolist(self):
        return self.cpu().buffer.tolist()

    def item(self):
        if self.numel() != 1:
            raise ValueError("Expected one value")
        return self.cpu().buffer.item()

    def __int__(self):
        return int(self.item())

    def __index__(self):
        return operator.index(self.item())

    def __float__(self):
        return float(self.item())

    def __bool__(self):
        return bool(self.item())

    def float(self):
        return self.to(np.float32)

    def double(self):
        return self.to(np.float64)

    def half(self):
        return self.to(np.float16)

    def long(self):
        return self.to(np.int64)

    def int(self):
        return self.to(np.int32)

    def short(self):
        return self.to(np.int16)

    def byte(self):
        return self.to(np.uint8)

    def bool(self):
        return self.to(np.bool_)

    def _alias(self, shape, stride, offset=0, dtype=None):
        d = self.dtype if dtype is None else np.dtype(dtype)
        if self.is_cuda:
            return self.wrap(self.buffer, shape, d, stride, self.offset + offset)
        if dtype is not None or offset:
            raise ValueError("Use host view")
        return self.host(
            np.lib.stride_tricks.as_strided(
                self.buffer, shape=shape, strides=tuple(s * d.itemsize for s in stride)
            ),
            self._pin,
        )

    def reshape(self, *size):
        shape = reshape_tuple(size, self.numel())
        if self.shape == shape:
            return self
        if not self.is_cuda:
            return self.host(self.buffer.reshape(shape), self._pin if self.is_contiguous() else None)
        return self.contiguous()._alias(shape, row_steps(shape))

    def view(self, *size):
        if len(size) == 1 and isinstance(size[0], (np.dtype, type)):
            d = np.dtype(size[0])
            b = self.element_size()
            t = d.itemsize
            if not self.is_cuda:
                return self.host(self.buffer.view(d), self._pin)
            if b == t:
                return self._alias(self.shape, self.strides, dtype=d)
            if (
                not self.ndim
                or self.strides[-1] != 1
                or self.shape[-1] * b % t
                or any(s * b % t for s in self.strides[:-1])
            ):
                raise ValueError("Incompatible view dtype")
            return self._alias(
                (*self.shape[:-1], self.shape[-1] * b // t),
                (*(s * b // t for s in self.strides[:-1]), 1),
                dtype=d,
            )
        if not self.is_contiguous() and shape_of(*size) != self.shape:
            # Insertion/removal of singleton axes is a view even with padding.
            shape = reshape_tuple(size, self.numel())
            if [n for n in self.shape if n != 1] != [n for n in shape if n != 1]:
                raise ValueError("View is not contiguous")
            it = iter(t for n, t in zip(self.shape, self.strides) if n != 1)
            return self._alias(shape, tuple(next(it) if n != 1 else 1 for n in shape))
        return self.reshape(*size)

    def view_as(self, x):
        return self.view(x.shape)

    def reshape_as(self, x):
        return self.reshape(x.shape)

    def flatten(self, start_dim=0, end_dim=-1):
        if not self.ndim:
            return self.reshape(1)
        lo, hi = axis_at(start_dim, self.ndim), axis_at(end_dim, self.ndim) + 1
        if lo >= hi:
            raise ValueError("Expected nonempty dimension range")
        return self.reshape(*self.shape[:lo], math.prod(self.shape[lo:hi]), *self.shape[hi:])

    def permute(self, *axes):
        dims = tuple(axis_at(a, self.ndim) for a in shape_of(*axes))
        if sorted(dims) != list(range(self.ndim)):
            raise ValueError("Invalid permutation")
        return self._alias(tuple(self.shape[i] for i in dims), tuple(self.strides[i] for i in dims))

    def transpose(self, dim0, dim1):
        axes = list(range(self.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return self.permute(axes)

    @property
    def T(self):
        return self.permute(tuple(reversed(range(self.ndim))))

    def unsqueeze(self, dim):
        a = axis_at(dim, self.ndim + 1)
        size = 1 if a == self.ndim else self.shape[a] * self.strides[a]
        return self._alias(
            (*self.shape[:a], 1, *self.shape[a:]), (*self.strides[:a], size, *self.strides[a:])
        )

    def squeeze(self, dim=None):
        a = axis_at(dim, self.ndim) if dim is not None else None
        take = [i for i, n in enumerate(self.shape) if n != 1 or (a is not None and a != i)]
        return self._alias(tuple(self.shape[i] for i in take), tuple(self.strides[i] for i in take))

    def expand(self, *shape):
        dims = shape_of(*shape)
        if len(dims) < self.ndim:
            raise ValueError("Cannot expand to fewer axes")
        orig = (1,) * (len(dims) - self.ndim) + self.shape
        shape = tuple(a if b == -1 else b for a, b in zip(orig, dims))
        return self._alias(shape, broadcast(shape, self))

    def expand_as(self, x):
        return self.expand(x.shape)

    @property
    def real(self):
        if self.dtype.kind != "c":
            return self
        if not self.is_cuda:
            return self.host(self.buffer.real, self._pin)
        return self._alias(self.shape, tuple(i * 2 for i in self.strides), dtype=np.float32)

    @property
    def imag(self):
        if self.dtype.kind != "c":
            raise TypeError("Not a complex array")
        if not self.is_cuda:
            return self.host(self.buffer.imag, self._pin)
        return self._alias(self.shape, tuple(i * 2 for i in self.strides), 4, np.float32)

    def diagonal(self, offset=0, dim1=0, dim2=1):
        a, b = axis_at(dim1, self.ndim), axis_at(dim2, self.ndim)
        if a == b:
            raise ValueError("Repeated diagonal dimension")
        if not self.is_cuda:
            y = self.buffer.diagonal(offset, a, b)
            y.setflags(write=True)
            return self.host(y, self._pin)
        rem = [j for j in range(self.ndim) if j not in (a, b)]
        start = max(0, -offset)
        col = max(0, offset)
        n = max(0, min(self.shape[a] - start, self.shape[b] - col))
        return self._alias(
            (*(self.shape[j] for j in rem), n),
            (*(self.strides[j] for j in rem), self.strides[a] + self.strides[b]),
            (start * self.strides[a] + col * self.strides[b]) * self.element_size(),
        )

    def fill_diagonal_(self, value):
        self.diagonal().fill_(value)
        return self

    def unbind(self, dim=0):
        axis = axis_at(dim, self.ndim)
        return tuple(self[(slice(None),) * axis + (j,)] for j in range(self.shape[axis]))

    def split(self, size, dim=0):
        a = axis_at(dim, self.ndim)
        pre = (slice(None),) * a
        if isinstance(size, (int, np.integer)):
            return tuple(self[pre + (slice(i, i + size),)] for i in range(0, self.shape[a], size))
        ids = [0] + np.cumsum(size).tolist()
        return tuple(self[pre + (slice(i, j),)] for i, j in zip(ids, ids[1:]))

    def _slice(self, key):
        dims = []
        steps = []
        offset = 0
        axis = 0
        host_key = []
        take = []
        for s in expand_key(key, self.shape):
            if s is None:
                dims.append(1)
                steps.append(0)
                host_key.append(None)
                continue
            n, inc = self.shape[axis], self.strides[axis]
            axis += 1
            if isinstance(s, slice):
                i, j, h = s.indices(n)
                if h < 0:
                    raise ValueError("Use flip for reversed axes")
                dims.append(len(range(i, j, h)))
                steps.append(h * inc)
                offset += i * inc
                host_key.append(s)
            else:
                i = operator.index(s)
                i = i + n if i < 0 else i
                if not 0 <= i < n:
                    raise IndexError(f"Index {i} out of bounds for size {n}")
                offset += i * inc
                take.append(len(host_key))
                host_key.append(slice(i, i + 1))
        if not self.is_cuda:
            a = self.buffer[tuple(host_key)] if host_key else self.buffer
            if take:
                a = a.squeeze(tuple(take))
            return self.host(a, self._pin)
        return self._alias(tuple(dims), tuple(steps), offset * self.element_size())
