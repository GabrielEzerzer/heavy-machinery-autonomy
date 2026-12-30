"""Factor and solve the machine's small matrices with one warp of threads a world.

The engine factors three close relatives in a step: the inertia matrix, the same with the active
constraints and the same with implicit damping. Each thread keeps one column in registers and one
more carries the right-hand side. The rows above the first changed column are the inertia
matrix's own, so they are read back. The operations on each entry and their order are those of
the engine's library factorization, bit for bit.
"""

from functools import cache

import warp as wp

_ELIMINATE = """
    float inverse[N], y[N];
    {
        float pivot[N];
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) U[k][k] = 0.0f;
        __syncwarp();
        if (lane < N) U[lane][lane] = v[lane];
        __syncwarp();
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) pivot[k] = U[k][k];
        float prefix[N];
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k)
            prefix[k] = k < first && lane > k && lane < N ? kept[k * N + lane] : 0.0f;
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) {
            float r = rsqrtf(pivot[k]);
            float diagonal = pivot[k] * r;
            inverse[k] = 1.0f / diagonal;
            float u = k < first ? prefix[k] : v[k] * r;
            if (lane == k) u = diagonal;
            if (lane == N) u = v[k] * inverse[k];
            if (lane >= k) U[k][lane] = u;
            __syncwarp();
            WP_PRAGMA_UNROLL
            for (int j = k + 1; j < N; ++j) {
                float t = U[k][j];
                v[j] = fmaf(-t, u, v[j]);
                pivot[j] = fmaf(-t, t, pivot[j]);
            }
        }
    }
"""

_KEEP = """
    WP_PRAGMA_UNROLL
    for (int k = 0; k < N; ++k) y[k] = U[k][N];
"""

_BACK = """
    float x = 0.0f;
    WP_PRAGMA_UNROLL
    for (int k = N - 1; k >= 0; --k) {
        float s = y[k] * inverse[k];
        if (lane == k) x = s;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < k; ++i) y[i] = fmaf(-U[i][k], s, y[i]);
    }
"""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ float memory[31 * 32];
return (wp::uint64)(&memory[0]);
#else
return 0;
#endif
""")
def _bench() -> wp.uint64:
    """The place on the chip where a factor is built. One solver uses it at a time."""
    ...


def _native(n, body):
    head = f"    constexpr int N = {n};\n    static_assert(N < 32);\n"
    head += "    typedef float Row[32];\n    Row* U = (Row*)bench;\n"
    return "#if defined(__CUDA_ARCH__)\n" + head + body + "\n#endif\n"


def _dense(source):
    """Load one column of a symmetric matrix from its sparse rows."""
    return f"""
    float v[N];
    const float* sparse = {source}.data + w * ({source}.strides[0] / sizeof(float));
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) {{
        int slot = lane < N && j <= lane ? elements.data[j * N + lane] : -1;
        v[j] = slot >= 0 && slot < {source}.shape[1] ? sparse[slot] : 0.0f;
    }}
"""


_SUMS = """
    auto add = [](wp::vec2 a, wp::vec2 b) { return wp::vec2(a[0] + b[0], a[1] + b[1]); };
    if (lane < N) {
        wp::vec2 sums = wp::warp_reduce(wp::vec2(x * x, g * x), add, (1u << N) - 1u);
        search.data[w * (search.strides[0] / sizeof(float)) + lane] = x * -1.0f;
        if (lane == 0) {
            *wp::address(dot, w) = sums[0];
            *wp::address(decrement, w) = sums[1];
        }
    }
"""


@cache
def factor(n):
    """Factor the inertia matrix."""
    body = (
        _dense("M")
        + """
    const int first = 0;
    const float* kept = nullptr;
    float* out = L.data + w * (L.strides[0] / sizeof(float));
"""
        + _ELIMINATE
        + """
    if (lane < N) {
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) out[k * N + lane] = k <= lane ? U[k][lane] : 0.0f;
    }
    (void)y;
    (void)inverse;
"""
    )

    @wp.func_native(_native(n, body))
    def run(
        bench: wp.uint64,
        w: int,
        lane: int,
        elements: wp.array[int],
        M: wp.array2d[float],
        L: wp.array2d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def factor_inertia(M: wp.array2d[float], elements: wp.array[int], L: wp.array2d[float]):
        w, lane = wp.tid()
        run(_bench(), w, lane, elements, M, L)

    return factor_inertia


@cache
def solve(n):
    """Solve with the kept factor of the inertia matrix."""
    body = (
        """
    const float* kept = L.data + w * (L.strides[0] / sizeof(float));
    if (lane < N) {
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) if (k <= lane) U[k][lane] = kept[k * N + lane];
        U[N - 1][0] = 0.0f;
    }
    __shared__ float R[N], Q[N];
    if (lane < N) {
        R[lane] = b.data[w * (b.strides[0] / sizeof(float)) + lane];
        Q[lane] = 1.0f / kept[lane * N + lane];
    }
    __syncwarp();
    float v[N], y[N], inverse[N];
    WP_PRAGMA_UNROLL
    for (int k = 0; k < N; ++k) { v[k] = R[k]; inverse[k] = Q[k]; }
    WP_PRAGMA_UNROLL
    for (int k = 0; k < N; ++k) {
        y[k] = v[k] * inverse[k];
        WP_PRAGMA_UNROLL
        for (int i = k + 1; i < N; ++i) v[i] = fmaf(-U[k][i], y[k], v[i]);
    }
"""
        + _BACK
        + """
    if (lane < N) out.data[w * (out.strides[0] / sizeof(float)) + lane] = x;
"""
    )

    @wp.func_native(_native(n, body))
    def run(
        bench: wp.uint64,
        w: int,
        lane: int,
        L: wp.array2d[float],
        b: wp.array2d[float],
        out: wp.array2d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def solve_inertia(L: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
        w, lane = wp.tid()
        run(_bench(), w, lane, L, b, out)

    return solve_inertia


@cache
def damped(n):
    """Factor the inertia matrix with a changed diagonal and solve."""
    body = (
        _dense("M")
        + """
    __shared__ int F[N];
    const float* kept = L.data + w * (L.strides[0] / sizeof(float));
    int place = lane < N ? elements.data[lane * N + lane] : 0;
    const float* old = before.data + w * (before.strides[0] / sizeof(float));
    if (lane < N) F[lane] = sparse[place] != old[place] ? lane : N;
    if (lane == N) {
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) v[k] = b.data[w * (b.strides[0] / sizeof(float)) + k];
    }
    __syncwarp();
    int first = N;
    WP_PRAGMA_UNROLL
    for (int k = 0; k < N; ++k) first = min(first, F[k]);
"""
        + _ELIMINATE
        + _KEEP
        + _BACK
        + """
    if (lane < N) out.data[w * (out.strides[0] / sizeof(float)) + lane] = x;
"""
    )

    @wp.func_native(_native(n, body))
    def run(
        bench: wp.uint64,
        w: int,
        lane: int,
        elements: wp.array[int],
        before: wp.array2d[float],
        L: wp.array2d[float],
        M: wp.array2d[float],
        b: wp.array2d[float],
        out: wp.array2d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def solve_damped(
        elements: wp.array[int],
        before: wp.array2d[float],
        L: wp.array2d[float],
        M: wp.array2d[float],
        b: wp.array2d[float],
        out: wp.array2d[float],
    ):
        w, lane = wp.tid()
        run(_bench(), w, lane, elements, before, L, M, b, out)

    return solve_damped


@cache
def descend(n, quadratic, after):
    """Factor the inertia matrix with the active constraints and find the Newton direction.

    After a line search a site that has already met one of the cheaper stopping tests is done
    whatever this direction would be, so it is left out.
    """
    body = (
        _dense("M")
        + """
    __shared__ int F[N];
    const float* kept = L.data + w * (L.strides[0] / sizeof(float));
    const float* rows = J.data + w * (J.strides[0] / sizeof(float));
    const int wide = J.strides[1] / sizeof(float);
    
    float g = 0.0f;
    if (lane < N) {
        g = gradient.data[w * (gradient.strides[0] / sizeof(float)) + lane];
        float sum[N];
        WP_PRAGMA_UNROLL
        for (int j = 0; j < N; ++j) sum[j] = 0.0f;
        bool touched = false;
        for (int r = 0; r < count; ++r) {
            float mine = rows[r * wide + lane];
            if (mine == 0.0f || *wp::address(state, w, r) != QUADRATIC) continue;
            touched = true;
            float d = *wp::address(D, w, r);
            WP_PRAGMA_UNROLL
            for (int j = 0; j < N; ++j) sum[j] = fmaf(rows[r * wide + j] * d, mine, sum[j]);
        }
        WP_PRAGMA_UNROLL
        for (int j = 0; j < N; ++j) v[j] = v[j] + sum[j];
        F[lane] = touched ? lane : N;
        U[1][lane] = g;
    }
    __syncwarp();
    int first = N;
    WP_PRAGMA_UNROLL
    for (int k = 0; k < N; ++k) first = min(first, F[k]);
    if (lane == N) {
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) v[k] = U[1][k];
    }
    __syncwarp();
""".replace("QUADRATIC", str(quadratic))
        + _ELIMINATE
        + _KEEP
        + _BACK
        + _SUMS
    )

    @wp.func_native(_native(n, body))
    def run(
        bench: wp.uint64,
        w: int,
        lane: int,
        count: int,
        elements: wp.array[int],
        L: wp.array2d[float],
        M: wp.array2d[float],
        J: wp.array3d[float],
        D: wp.array2d[float],
        state: wp.array2d[int],
        gradient: wp.array2d[float],
        search: wp.array2d[float],
        dot: wp.array[float],
        decrement: wp.array[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def direction(
        elements: wp.array[int],
        L: wp.array2d[float],
        rows: wp.array[int],
        M: wp.array2d[float],
        J: wp.array3d[float],
        D: wp.array2d[float],
        state: wp.array2d[int],
        done: wp.array[bool],
        gradient: wp.array2d[float],
        tolerance: wp.array[float],
        inertia_scale: wp.array[float],
        grad_dot: wp.array[float],
        improvement: wp.array[float],
        alpha: wp.array[float],
        search: wp.array2d[float],
        search_dot: wp.array[float],
        decrement: wp.array[float],
    ):
        w, lane = wp.tid()
        if done[w]:
            return
        if wp.static(after):
            limit = tolerance[w % tolerance.shape[0]]
            gain = inertia_scale[w] * improvement[w]
            slope = inertia_scale[w] * wp.sqrt(grad_dot[w])
            if alpha[w] == 0.0 or (gain > 0.0 and gain < limit) or slope < limit:
                return
        count = wp.min(rows[w], J.shape[1])
        run(
            _bench(),
            w,
            lane,
            count,
            elements,
            L,
            M,
            J,
            D,
            state,
            gradient,
            search,
            search_dot,
            decrement,
        )

    return direction


class Newton:
    """Put these solvers in place of the engine's when its launches are joined."""

    def __init__(self, model, data):
        self.model, self.data, self.after = model, data, False
        (tile,) = model.M_tiles
        self.n, self.elements = tile.size, tile.elemid
        if tile.size != model.nv or tile.adr.size != 1:
            raise ValueError("Expected one block that holds every degree of freedom")

    def table(self):
        return {
            "_tile_cholesky_factorize_block": self._factor,
            "_tile_cholesky_solve_block": self._solve,
            "_tile_cholesky_factorize_solve_block": self._damped,
            "_inertia_scale": self._scale,
            "_linesearch_iterative_kernel": self._search,
            "_update_gradient_zero_grad_dot": self._zero,
            "_update_gradient_JTDAJ_dense_tiled": self._hessian,
            "_update_gradient_cholesky": self._direction,
        }

    def _factor(self, args):
        return factor(self.n), [args[1], self.elements, args[4]]

    def _solve(self, args):
        return solve(self.n), [args[2], args[3], args[4]]

    def _damped(self, args):
        inputs = [self.elements, self.data.M, self.data.qLD, args[1], args[4], args[5]]
        return damped(self.n), inputs

    def _scale(self, args):
        self.scale, self.after = args[4], False
        self.alpha = self.improvement = wp.empty_like(args[4])

    def _search(self, args):
        self.improvement, self.alpha, self.after = args[-3], args[-2], True

    def _zero(self, args):
        self.dot = args[3]

    def _hessian(self, args):
        self.hessian = args
        return ()

    def _direction(self, args):
        from mujoco_warp._src.types import ConstraintState

        _, _, _, nefc, M, J, D, state, done, _ = self.hessian
        gradient, _, _, _, *out = args
        inputs = [self.elements, self.data.qLD, nefc, M, J, D, state, done, gradient]
        inputs += [self.model.opt.tolerance, self.scale, self.dot, self.improvement, self.alpha]
        kernel = descend(self.n, ConstraintState.QUADRATIC.value, self.after)
        return kernel, [*inputs, *out]
