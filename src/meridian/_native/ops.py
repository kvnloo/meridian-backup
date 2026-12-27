"""Basic arithmetic and promotion for the embedding's internal array expressions."""

from __future__ import annotations
import math
import numpy as np
from .buffer import View
from .index import Indexed, nonzero
from .element import elements


def value_type(x):
    if isinstance(x, View):
        return x.dtype
    if isinstance(x, (bool, np.bool_)):
        return np.dtype("?")
    if isinstance(x, (int, np.integer)):
        return np.dtype("i8")
    if isinstance(x, (float, np.floating)):
        return np.dtype("f4")
    if isinstance(x, (complex, np.complexfloating)):
        return np.dtype("c8")
    raise TypeError(f"Expected array or number, got {type(x).__name__}")


def promote(*args):
    # A scalar can change numeric category, but does not widen a tensor
    # already of that category. Scalars wrapped in arrays rank second.
    types = [value_type(a) for a in args]
    key = lambda d: "biifc".find("i" if d.kind == "u" else d.kind)
    k = max(map(key, types))
    good = [
        (int(isinstance(a, View)) + (1 if isinstance(a, View) and a.ndim else 0), d)
        for a, d in zip(args, types)
        if key(d) == k
    ]
    priority = max(t for t, _ in good)
    return np.result_type(*(v for t, v in good if t == priority))


_COMP = {"eq", "ne", "lt", "gt", "le", "ge", "finite", "nan"}
_FLOAT = {"div", "sin", "cos", "erfc", "exp", "log", "log2", "log1p", "sqrt", "rsqrt", "sinc", "recip"}
_FUNCTIONS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "neg": np.negative,
    "pow": np.power,
    "eq": np.equal,
    "ne": np.not_equal,
    "gt": np.greater,
    "lt": np.less,
    "le": np.less_equal,
    "ge": np.greater_equal,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.rint,
    "log2": np.log2,
    "sin": np.sin,
    "cos": np.cos,
    "erfc": np.vectorize(math.erfc, otypes=[np.float64]),
    "exp": np.exp,
    "expm1": np.expm1,
    "log": np.log,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: np.reciprocal(np.sqrt(x)),
    "sinc": np.sinc,
    "recip": np.reciprocal,
    "next": np.nextafter,
    "abs": np.abs,
    "finite": np.isfinite,
    "nan": np.isnan,
    "clamp": np.clip,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "floordiv": np.floor_divide,
    "mod": np.remainder,
    "trunc": lambda a, b: np.trunc(a / b),
    "rshift": np.right_shift,
    "lshift": np.left_shift,
    "and": np.bitwise_and,
    "or": np.bitwise_or,
    "xor": np.bitwise_xor,
    "inv": np.invert,
    "where": np.where,
}


_F4 = np.dtype("f4")
_BOOL = np.dtype("?")


def calculate(op, *args, out=None, extra=1.0):
    n_args = len(args)
    if n_args == 1:
        a = args[0]
        if type(a) is View and a.gpu is not None:
            mode = _F4 if (op in _FLOAT and a.dtype.kind not in "fc") else a.dtype
            dtype = _BOOL if op in _COMP else mode
            if out is None:
                out = a.new_empty(a.shape, dtype=dtype)
            elif a.shape != out.shape:
                raise ValueError(f"Expected result {a.shape}, got {out.shape}")
            elif out.gpu is not a.gpu:
                raise ValueError("All inputs must be on the same card")
            elif a.buffer is out.buffer and (a.offset != out.offset or a.strides != out.strides):
                a = a.clone()
            return elements(out.gpu, out, op, a, mode=mode, extra=extra)
    elif n_args == 2:
        a, b = args
        ta, tb = type(a), type(b)
        if ta is View and a.gpu is not None:
            if (tb is float or tb is int) and a.dtype.kind == "f":
                mode = a.dtype
                dtype = _BOOL if op in _COMP else mode
                if out is None:
                    out = a.new_empty(a.shape, dtype=dtype)
                elif a.shape != out.shape:
                    raise ValueError(f"Expected result {a.shape}, got {out.shape}")
                elif out.gpu is not a.gpu:
                    raise ValueError("All inputs must be on the same card")
                elif a.buffer is out.buffer and (a.offset != out.offset or a.strides != out.strides):
                    a = a.clone()
                return elements(out.gpu, out, op, a, b, mode=mode, extra=extra)
            if tb is View and b.gpu is a.gpu and a.dtype == b.dtype and a.shape == b.shape:
                mode = _F4 if (op in _FLOAT and a.dtype.kind not in "fc") else a.dtype
                dtype = _BOOL if op in _COMP else mode
                if out is None:
                    out = a.new_empty(a.shape, dtype=dtype)
                elif a.shape != out.shape:
                    raise ValueError(f"Expected result {a.shape}, got {out.shape}")
                elif out.gpu is not a.gpu:
                    raise ValueError("All inputs must be on the same card")
                else:
                    if a.buffer is out.buffer and (a.offset != out.offset or a.strides != out.strides):
                        a = a.clone()
                    if b.buffer is out.buffer and (b.offset != out.offset or b.strides != out.strides):
                        b = b.clone()
                return elements(out.gpu, out, op, a, b, mode=mode, extra=extra)
    values = [a for a in args if isinstance(a, View)]
    ref = out if out is not None else next((a for a in values if a.is_cuda), values[0])
    mode = promote(*(args[1:] if op == "where" else args))
    if op in _FLOAT and mode.kind not in "fc":
        mode = np.dtype("f4")
    dtype = np.dtype("?") if op in _COMP else mode
    shape = np.broadcast_shapes(*(a.shape for a in values))
    if out is not None and shape != out.shape:
        raise ValueError(f"Expected result {shape}, got {out.shape}")
    if ref.is_cuda:
        if out is None:
            out = ref.new_empty(shape, dtype=dtype)
        amended = []
        for v in args:
            if isinstance(v, View):
                if not v.is_cuda and not v.ndim:
                    v = v.item()
                elif v.gpu is not out.gpu:
                    raise ValueError("All inputs must be on the same card")
                elif v.buffer is out.buffer and (
                    v.offset != out.offset or v.strides != out.strides or v.shape != out.shape
                ):
                    v = v.clone()
            amended.append(v)
        return elements(out.gpu, out, op, *amended, mode=mode, extra=extra)

    def host_arg(a, ty):
        if isinstance(a, View):
            if a.is_cuda:
                raise ValueError("No implicit host copies")
            a = a.buffer
        return np.asarray(a, dtype=ty)

    vals = [host_arg(x, np.bool_ if j == 0 and op == "where" else mode) for j, x in enumerate(args)]
    with np.errstate(all="ignore"):
        if op == "addcmul":
            result = vals[0] + (extra * vals[1]) * vals[2]
        else:
            if op in ("add", "sub") and extra != 1:
                vals[1] = vals[1] * extra
            fn = _FUNCTIONS[op]
            # Ufunc output arguments handle overlapping views and avoid an
            # extra full operand for every in-place update of a field.
            if out is not None and isinstance(fn, np.ufunc):
                fn(*vals, out=out.buffer, casting="unsafe")
                return out
            result = fn(*vals)
    if out is None:
        return ref.host(np.asarray(result, dtype=dtype, order="C"))
    np.copyto(out.buffer, np.asarray(result), casting="unsafe")
    return out


def where(condition, x=None, y=None, *, out=None):
    if x is None and y is None:
        return nonzero(condition, as_tuple=True)
    return calculate("where", condition, x, y, out=out)


def equal(x, y):
    if x.shape != y.shape:
        return False
    if x.is_cuda:
        return bool((x == y).all())
    return bool(np.array_equal(x.buffer, y.buffer))


def clamp(x, min=None, max=None, *, out=None):
    if min is None and max is None:
        raise ValueError("Provide a clamp limit")
    if min is None:
        return calculate("minimum", x, max, out=out)
    if max is None:
        return calculate("maximum", x, min, out=out)
    return calculate("clamp", x, min, max, out=out)


def divide(a, b, *, rounding_mode=None, out=None):
    # CUDA tensor / host scalar multiplies by the scalar reciprocal
    # rounded once to the working precision. A tensor divisor, including
    # a device scalar, instead uses the hardware division instruction.
    if (
        rounding_mode is None
        and isinstance(a, View)
        and a.is_cuda
        and a.dtype.kind == "f"
        and (not isinstance(b, View) or (not b.is_cuda and not b.ndim))
    ):
        value = b.item() if isinstance(b, View) else b
        inv = 1.0 / float(value) if value else math.copysign(math.inf, float(value))
        return calculate("mul", a, inv, out=out)
    return calculate({None: "div", "floor": "floordiv", "trunc": "trunc"}[rounding_mode], a, b, out=out)


def binary(op):
    def f(x, y, *, out=None):
        return calculate(op, x, y, out=out)

    return f


def unary(op):
    def f(x, *, out=None):
        return calculate(op, x, out=out)

    return f


def reverse(op):
    def f(x, y):
        return calculate(op, y, x)

    return f


def in_place(op):
    def f(x, *args):
        return calculate(op, x, *args, out=x)

    return f


class Arithmetic(Indexed):
    __hash__ = object.__hash__

    def add(self, other, *, alpha=1):
        return calculate("add", self, other, extra=alpha)

    def add_(self, other, *, alpha=1):
        return calculate("add", self, other, extra=alpha, out=self)

    def sub(self, other, *, alpha=1):
        return calculate("sub", self, other, extra=alpha)

    def sub_(self, other, *, alpha=1):
        return calculate("sub", self, other, extra=alpha, out=self)

    def addcmul_(self, a, b, *, value=1):
        return calculate("addcmul", self, a, b, extra=value, out=self)

    def div_(self, v, *, rounding_mode=None):
        return divide(self, v, rounding_mode=rounding_mode, out=self)

    def clamp_(self, min=None, max=None):
        return clamp(self, min, max, out=self)

    def square(self):
        return self * self

    def square_(self):
        return self.mul_(self)

    def masked_fill_(self, mask, value):
        return where(mask, value, self, out=self)

    def masked_fill(self, mask, value):
        return where(mask, value, self)

    def logical_and_(self, y):
        return calculate("and", self.bool(), y.bool(), out=self)

    def logical_or_(self, y):
        return calculate("or", self.bool(), y.bool(), out=self)

    def logical_not_(self):
        return calculate("inv", self.bool(), out=self)

    def diff(self, n=1, dim=-1):
        x = self
        if n < 0:
            raise ValueError("Negative difference order")
        for _ in range(n):
            z = x.transpose(dim, 0)
            x = (z[1:] - z[:-1]).transpose(0, dim)
        return x

    def flip(self, dims):
        x = self
        for a in (dims,) if isinstance(dims, (int, np.integer)) else dims:
            ix = self.asarray(np.arange(self.shape[a] - 1, -1, -1, dtype=np.int64), device=self.device)
            x = x.index_select(a, ix)
        return x

    __pos__ = lambda self: self
    __add__ = __radd__ = add
    __sub__ = sub
    __iadd__ = add_
    __isub__ = sub_
    __rsub__ = reverse("sub")
    __neg__ = neg = unary("neg")
    neg_ = in_place("neg")
    __abs__ = abs = unary("abs")
    __mul__ = __rmul__ = mul = binary("mul")
    __imul__ = mul_ = in_place("mul")
    __truediv__ = div = divide
    __itruediv__ = div_

    def __rtruediv__(self, value):
        # In scalar / vector the tensor reference rounds the reciprocal
        # first. A one-ulp change can reorder neighboring Morton cells.
        if isinstance(value, View):
            return divide(value, self)
        inv = self.reciprocal()
        return inv if value == 1 else inv * value

    __floordiv__ = binary("floordiv")
    __rfloordiv__ = reverse("floordiv")
    __ifloordiv__ = in_place("floordiv")
    __mod__ = remainder = binary("mod")
    __rmod__ = reverse("mod")
    __imod__ = in_place("mod")
    __pow__ = pow = binary("pow")
    __rpow__ = reverse("pow")
    __ipow__ = pow_ = in_place("pow")
    __eq__ = eq = binary("eq")
    __ne__ = ne = binary("ne")
    __gt__ = gt = binary("gt")
    __lt__ = lt = binary("lt")
    __le__ = le = binary("le")
    __ge__ = ge = binary("ge")
    __or__ = __ror__ = binary("or")
    __and__ = __rand__ = binary("and")
    __xor__ = __rxor__ = binary("xor")
    __ior__ = bitwise_or_ = in_place("or")
    __iand__ = bitwise_and_ = in_place("and")
    __ixor__ = in_place("xor")
    __rlshift__ = reverse("lshift")
    __rrshift__ = reverse("rshift")
    __lshift__ = binary("lshift")
    __rshift__ = binary("rshift")
    __ilshift__ = in_place("lshift")
    __irshift__ = in_place("rshift")
    __invert__ = unary("inv")
    clamp = clamp
    clamp_min = maximum = binary("maximum")
    clamp_max = minimum = binary("minimum")
    clamp_min_ = in_place("maximum")
    clamp_max_ = in_place("minimum")
    sqrt = unary("sqrt")
    sqrt_ = in_place("sqrt")
    rsqrt = unary("rsqrt")
    log = unary("log")
    log1p = unary("log1p")
    log2 = unary("log2")
    exp = unary("exp")
    exp_ = in_place("exp")
    sin = unary("sin")
    cos = unary("cos")
    sinc = unary("sinc")
    round = unary("round")
    round_ = in_place("round")
    floor = unary("floor")
    floor_ = in_place("floor")
    ceil = unary("ceil")
    isfinite = unary("finite")
    isnan = unary("nan")
    reciprocal = unary("recip")
    reciprocal_ = in_place("recip")
