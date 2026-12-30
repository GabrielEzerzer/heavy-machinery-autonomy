"""Let the 32 threads of a warp share the work of one world and wait for each other between stages."""

import warp as wp


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncwarp();
#endif
""")
def wait(): ...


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
