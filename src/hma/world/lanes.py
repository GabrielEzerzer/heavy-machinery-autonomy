"""Let the 32 threads of a warp share the work of one world and wait for each other."""

from typing import Any

import warp as wp

LANES = 32


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncwarp();
#endif
""")
def wait(): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def wait_block():
    """Wait for every warp of the block, in a kernel that has the block to itself."""
    ...


@wp.func_native("tile.data(i) = value;")
def put(tile: Any, i: int, value: Any):
    """Write to block memory without the barrier that comes with an assignment in Warp."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __any_sync(0xffffffffu, flag) != 0;
#else
return flag;
#endif
""")
def any_lane(flag: wp.bool) -> wp.bool: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
for (int step = 16; step > 0; step /= 2)
    value += __shfl_xor_sync(0xffffffffu, value, step);
#endif
return value;
""")
def summed(value: wp.float64) -> wp.float64:
    """The sum over the lanes."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __dmul_rn(a, b);
#else
return a * b;
#endif
""")
def rounded(a: wp.float64, b: wp.float64) -> wp.float64:
    """A product that is never fused into the sum it goes into."""
    ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ double slots[140];
if (write)
    slots[k] = value;
return slots[k];
#else
return value;
#endif
""")
def _slot(k: int, value: wp.float64, write: wp.bool) -> wp.float64: ...


@wp.func
def keep(k: int, value: wp.float64):
    """Leave a value where the other lanes of the block can read it after they have waited."""
    _slot(k, value, True)


@wp.func
def kept(k: int):
    return _slot(k, wp.float64(0.0), False)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ float slots[2816];
#else
static float slots[2816];
#endif
if (write)
    slots[k] = value;
return slots[k];
""")
def _slot_float(k: int, value: float, write: wp.bool) -> float: ...


@wp.func
def keep_float(k: int, value: float):
    _slot_float(k, value, True)


@wp.func
def kept_float(k: int):
    return _slot_float(k, 0.0, False)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __fmaf_rn(a, b, c);
#else
return a * b + c;
#endif
""")
def fused(a: float, b: float, c: float) -> float: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __fmul_rn(a, b);
#else
return a * b;
#endif
""")
def product(a: float, b: float) -> float: ...


@wp.func
def dot(a: wp.vec3, b: wp.vec3):
    """A scalar product whose rounding does not depend on what is around it."""
    return fused(a[2], b[2], fused(a[1], b[1], product(a[0], b[0])))


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ int counts[32];
int warp = threadIdx.x >> 5, warps = (blockDim.x + 31) >> 5;
unsigned raised = __ballot_sync(0xffffffffu, flag);
counts[warp] = __popc(raised);
__syncthreads();
int before = __popc(raised & ((1u << (threadIdx.x & 31)) - 1u)), total = 0;
for (int i = 0; i < warps; ++i) {
    if (i < warp)
        before += counts[i];
    total += counts[i];
}
__syncthreads();
return wp::vec2i(before, total);
#else
return wp::vec2i(0, flag ? 1 : 0);
#endif
""")
def tally(flag: wp.bool) -> wp.vec2i:
    """How many lanes before this one raise the flag, and how many of the whole block."""
    ...
