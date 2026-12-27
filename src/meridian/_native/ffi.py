"""The CUDA Driver ABI used by the native 2D path (Linux, 64 bit).

Declare explicit ctypes signatures, including pointer-sized outputs. Do not
initialize a context at package import; CPU checkpoint readers need no GPU.
The symbol suffixes select the public 64-bit memory and context interfaces.
"""

import ctypes as ct

P, D, I, U, Z = ct.c_void_p, ct.c_uint64, ct.c_int, ct.c_uint, ct.c_size_t

try:
    lib = ct.CDLL("libcuda.so.1")
except OSError:
    lib = None


def _bind(symbol, *param, out=(), last=False):
    global lib
    if lib is None:
        return None
    try:
        f = getattr(lib, symbol)
    except AttributeError:
        # A partial driver installation cannot execute this path. Leave
        # the CPU reader of a native checkpoint usable without a context.
        lib = None
        return None
    f.restype = I
    ptrs = tuple(ct.POINTER(t) for t in out)
    f.argtypes = param + ptrs if last else ptrs + param
    if not out:

        def invoke(*args):
            return (f(*args),)
    else:

        def invoke(*args):
            values = [t() for t in out]
            refs = [ct.byref(v) for v in values]
            status = f(*args, *refs) if last else f(*refs, *args)
            return (status, *(v.value or 0 for v in values))

    invoke.__name__ = symbol
    return invoke


class PoolProps(ct.Structure):
    """CUmemPoolProps_v1, including the two CUmemLocation int fields."""

    _fields_ = [
        ("alloc_type", I),
        ("handle_types", I),
        ("location_type", I),
        ("device", I),
        ("windows", P),
        ("limit", Z),
        ("usage", ct.c_ushort),
        ("reserved", ct.c_ubyte * 54),
    ]


SUCCESS = 0
OUT_OF_MEMORY = 2
NON_BLOCKING = 1
DISABLE_TIMING = 2
ALLOCATION_PINNED = 1
LOCATION_DEVICE = 1
RELEASE_THRESHOLD = 4
RESERVED_CURRENT, RESERVED_HIGH = 5, 6
MAX_SHARED_MEMORY_PER_BLOCK = 8
MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
MULTIPROCESSOR_COUNT = 16
MAX_THREADS_PER_MULTIPROCESSOR = 39
COMPUTE_CAPABILITY_MAJOR, COMPUTE_CAPABILITY_MINOR = 75, 76

cuInit = _bind("cuInit", U)
cuDeviceGet = _bind("cuDeviceGet", I, out=(I,))
cuDeviceGetCount = _bind("cuDeviceGetCount", out=(I,))
cuDeviceGetAttribute = _bind("cuDeviceGetAttribute", I, I, out=(I,))
cuDevicePrimaryCtxRetain = _bind("cuDevicePrimaryCtxRetain", I, out=(P,))
cuDevicePrimaryCtxRelease = _bind("cuDevicePrimaryCtxRelease_v2", I)
cuCtxGetDevice = _bind("cuCtxGetDevice", out=(I,))
cuCtxGetCurrent = _bind("cuCtxGetCurrent", out=(P,))
cuCtxPushCurrent = _bind("cuCtxPushCurrent_v2", P)
cuCtxPopCurrent = _bind("cuCtxPopCurrent_v2", out=(P,))
cuStreamCreate = _bind("cuStreamCreate", U, out=(P,))
cuStreamDestroy = _bind("cuStreamDestroy_v2", P)
cuStreamWaitEvent = _bind("cuStreamWaitEvent", P, P, U)
cuStreamSynchronize = _bind("cuStreamSynchronize", P)
cuEventCreate = _bind("cuEventCreate", U, out=(P,))
cuEventDestroy = _bind("cuEventDestroy_v2", P)
cuEventRecord = _bind("cuEventRecord", P, P)
cuEventSynchronize = _bind("cuEventSynchronize", P)
cuMemPoolCreate = _bind("cuMemPoolCreate", ct.POINTER(PoolProps), out=(P,))
cuMemPoolDestroy = _bind("cuMemPoolDestroy", P)
cuMemPoolSetAttribute = _bind("cuMemPoolSetAttribute", P, I, ct.POINTER(D))
cuMemPoolGetAttribute = _bind("cuMemPoolGetAttribute", P, I, out=(D,), last=True)
cuMemPoolTrimTo = _bind("cuMemPoolTrimTo", P, Z)
cuMemAllocFromPoolAsync = _bind("cuMemAllocFromPoolAsync", Z, P, P, out=(D,))
cuMemFreeAsync = _bind("cuMemFreeAsync", D, P)
cuMemGetInfo = _bind("cuMemGetInfo_v2", out=(Z, Z))
cuMemsetD8Async = _bind("cuMemsetD8Async", D, ct.c_ubyte, Z, P)
cuMemcpyHtoDAsync = _bind("cuMemcpyHtoDAsync_v2", D, P, Z, P)
cuMemcpyDtoHAsync = _bind("cuMemcpyDtoHAsync_v2", P, D, Z, P)
cuMemcpyDtoDAsync = _bind("cuMemcpyDtoDAsync_v2", D, D, Z, P)
cuMemHostRegister = _bind("cuMemHostRegister_v2", P, Z, U)
cuMemHostUnregister = _bind("cuMemHostUnregister", P)
cuMemHostGetDevicePointer = _bind("cuMemHostGetDevicePointer_v2", P, U, out=(D,))
cuModuleLoadData = _bind("cuModuleLoadData", P, out=(P,))
cuModuleGetFunction = _bind("cuModuleGetFunction", P, ct.c_char_p, out=(P,))
cuModuleUnload = _bind("cuModuleUnload", P)
cuLaunchKernel = _bind("cuLaunchKernel", P, U, U, U, U, U, U, U, P, P, P)
_raw_cuLaunchKernel = getattr(lib, "cuLaunchKernel", None) if lib is not None else None
cuFuncSetAttribute = _bind("cuFuncSetAttribute", P, I, I)

# A steady 2D step can be captured on the private non-blocking stream.
# Use the thread-local mode (not global synchronization).
THREAD_LOCAL = 1
cuStreamBeginCapture = _bind("cuStreamBeginCapture_v2", P, I)
cuStreamEndCapture = _bind("cuStreamEndCapture", P, out=(P,), last=True)
cuGraphInstantiate = _bind("cuGraphInstantiateWithFlags", P, D, out=(P,))
cuGraphDestroy = _bind("cuGraphDestroy", P)
cuGraphExecDestroy = _bind("cuGraphExecDestroy", P)
cuGraphLaunch = _bind("cuGraphLaunch", P, P)

# CUDA virtual memory management: a location is two consecutive C ints.
VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102
PROT_READWRITE = 3


class AllocationProp(ct.Structure):
    _fields_ = [("kind", I), ("handles", I), ("location", I), ("device", I),
                ("windows", P), ("flags", D)]


class Access(ct.Structure):
    _fields_ = [("location", I), ("device", I), ("flags", I)]


cuMemGetAllocationGranularity = _bind("cuMemGetAllocationGranularity", ct.POINTER(AllocationProp), I, out=(Z,))
cuMemAddressReserve = _bind("cuMemAddressReserve", Z, Z, D, D, out=(D,))
cuMemAddressFree = _bind("cuMemAddressFree", D, Z)
cuMemCreate = _bind("cuMemCreate", Z, ct.POINTER(AllocationProp), D, out=(D,))
cuMemRelease = _bind("cuMemRelease", D)
cuMemMap = _bind("cuMemMap", D, Z, Z, D, D)
cuMemUnmap = _bind("cuMemUnmap", D, Z)
cuMemSetAccess = _bind("cuMemSetAccess", D, Z, ct.POINTER(Access), Z)
