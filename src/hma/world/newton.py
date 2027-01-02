"""Factor and solve the machine's small matrices with one warp of threads a world.

The engine factors three close relatives in a step: the inertia matrix, the same with the active
constraints and the same with implicit damping. Each thread keeps one column in registers and one
more carries the right-hand side. The rows above the first changed column are the inertia
matrix's own, so they are read back. The operations on each entry and their order are those of
the engine's library factorization, bit for bit.
"""

from functools import cache

import numpy as np
import warp as wp

_MATRIX = """
    const float* entries = M.data + w * (M.strides[0] / sizeof(float));
    WP_PRAGMA_UNROLL
    for (int j = 0; j <= N; ++j) U[j * 32 + lane] = 0.0f;
    __syncwarp();
    {
        int at[LINES];
        float value[LINES];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < LINES; ++i) {
            at[i] = places.data[min(i * 32 + lane, ENTRIES - 1)];
            value[i] = entries[min(i * 32 + lane, ENTRIES - 1)];
        }
        WP_PRAGMA_UNROLL
        for (int i = 0; i < LINES; ++i) U[at[i]] = value[i];
    }
"""

_RIGHT = """
    if (lane < N) U[lane * 32 + N] = b.data[w * (b.strides[0] / sizeof(float)) + lane];
"""

_COLUMN = """
    __syncwarp();
    float v[N];
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) v[j] = U[j * 32 + lane];
"""

_ELIMINATE = """
    float own = 0.0f;
    {
        float pivot[N];
        WP_PRAGMA_UNROLL
        for (int j = 0; j < N; ++j) pivot[j] = U[j * 33];
        __syncwarp();
        WP_PRAGMA_NO_UNROLL
        for (int k = 0; k < N; ++k) {
            float r = rsqrtf(pivot[0]);
            float diagonal = pivot[0] * r;
            float inverse = 1.0f / diagonal;
            float u = v[0] * r;
            if (lane == k) u = diagonal, own = inverse;
            if (lane == N) u = v[0] * inverse;
            if (lane >= k) U[k * 32 + lane] = u;
            KEEP
            __syncwarp();
            WP_PRAGMA_UNROLL
            for (int j = 1; j < N; ++j) {
                float t = U[k * 33 + j];
                v[j - 1] = fmaf(-t, u, v[j]);
                pivot[j - 1] = fmaf(-t, t, pivot[j]);
            }
        }
    }
"""

_BACK = """
    float x = 0.0f;
    {
        WP_PRAGMA_NO_UNROLL
        for (int k = N - 1; k >= 0; --k) {
            if (lane == k) X[k] = x = y * own;
            __syncwarp();
            if (lane < k) y = fmaf(-U[lane * 32 + k], X[k], y);
        }
    }
"""


def _native(n, body, entries=1):
    head = f"    constexpr int N = {n}, ENTRIES = {entries}, LINES = (ENTRIES + 31) / 32;\n"
    head += "    __shared__ float U[(N + 1) * 32], X[N];\n"
    return "#if defined(__CUDA_ARCH__)\n" + head + body + "\n#endif\n"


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
def factor(n, entries):
    """Factor the inertia matrix."""
    body = (
        "    float* out = L.data + w * (L.strides[0] / sizeof(float));"
        + _MATRIX
        + _COLUMN
        + _ELIMINATE.replace("KEEP", "if (lane < N) out[k * N + lane] = lane >= k ? u : 0.0f;")
        + "    (void)own;"
    )

    @wp.func_native(_native(n, body, entries))
    def run(
        w: int, lane: int, places: wp.array[int], M: wp.array2d[float], L: wp.array2d[float]
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def factor_inertia(M: wp.array2d[float], places: wp.array[int], L: wp.array2d[float]):
        w, lane = wp.tid()
        run(w, lane, places, M, L)

    return factor_inertia


@cache
def solve(n):
    """Solve with the kept factor of the inertia matrix."""
    body = (
        """
    const float* kept = L.data + w * (L.strides[0] / sizeof(float));
    float y = b.data[w * (b.strides[0] / sizeof(float)) + min(lane, N - 1)];
    {
        float column[N];
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) column[k] = kept[k * N + min(lane, N - 1)];
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) U[k * 32 + lane] = column[k];
    }
    float own = 1.0f / U[min(lane, N - 1) * 32 + lane];
    __syncwarp();
    WP_PRAGMA_NO_UNROLL
    for (int k = 0; k < N; ++k) {
        if (lane == k) X[k] = y = y * own;
        __syncwarp();
        if (lane > k) y = fmaf(-U[k * 32 + lane], X[k], y);
    }
    __syncwarp();
"""
        + _BACK
        + """
    if (lane < N) out.data[w * (out.strides[0] / sizeof(float)) + lane] = x;
"""
    )

    @wp.func_native(_native(n, body))
    def run(
        w: int, lane: int, L: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def solve_inertia(L: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
        w, lane = wp.tid()
        run(w, lane, L, b, out)

    return solve_inertia


@cache
def damped(n, entries):
    """Factor the inertia matrix with a changed diagonal and solve."""
    body = (
        _MATRIX
        + _RIGHT
        + _COLUMN
        + _ELIMINATE.replace("KEEP", "")
        + "    float y = U[min(lane, N - 1) * 32 + N];"
        + _BACK
        + """
    if (lane < N) out.data[w * (out.strides[0] / sizeof(float)) + lane] = x;
"""
    )

    @wp.func_native(_native(n, body, entries))
    def run(
        w: int,
        lane: int,
        places: wp.array[int],
        M: wp.array2d[float],
        b: wp.array2d[float],
        out: wp.array2d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def solve_damped(
        places: wp.array[int],
        M: wp.array2d[float],
        b: wp.array2d[float],
        out: wp.array2d[float],
    ):
        w, lane = wp.tid()
        run(w, lane, places, M, b, out)

    return solve_damped


@cache
def descend(n, entries, quadratic, after):
    """Factor the inertia matrix with the active constraints and find the Newton direction.

    After a line search a site that has already met one of the cheaper stopping tests is done
    whatever this direction would be, so it is left out.
    """
    body = (
        _MATRIX
        + _RIGHT
        + """
    const float* rows = J.data + w * (J.strides[0] / sizeof(float));
    const float* weights = D.data + w * (D.strides[0] / sizeof(float));
    const int* states = state.data + w * (state.strides[0] / sizeof(int));
    const int wide = J.strides[1] / sizeof(float), last = J.shape[1] - 1;
    __shared__ float R[8][32];
    float sum[N];
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) sum[j] = lane < N ? 0.0f : -0.0f;
    for (int from = 0; from < count; from += 8) {
        float mine[8], d = weights[min(from + lane % 8, last)];
        bool live = from + lane % 8 < count && states[min(from + lane % 8, last)] == QUADRATIC;
        WP_PRAGMA_UNROLL
        for (int r = 0; r < 8; ++r) mine[r] = rows[min(from + r, last) * wide + min(lane, N - 1)];
        WP_PRAGMA_UNROLL
        for (int r = 0; r < 8; ++r) R[r][lane] = mine[r];
        unsigned active = __ballot_sync(~0u, live) & 255u, left = 0u;
        __syncwarp();
        WP_PRAGMA_UNROLL
        for (int r = 0; r < 8; ++r) left |= mine[r] != 0.0f ? 1u << r : 0u;
        left = lane < N ? left & active : 0u;
        __shared__ float W[8];
        if (lane < 8) W[lane] = d;
        __syncwarp();
        while (__any_sync(~0u, left != 0u)) {
            if (left) {
                int r = __ffs(left) - 1;
                float own = R[r][lane], weight = W[r];
                WP_PRAGMA_UNROLL
                for (int j = 0; j < N; ++j) sum[j] = fmaf(R[r][j] * weight, own, sum[j]);
                left &= left - 1u;
            }
        }
        __syncwarp();
    }
""".replace("QUADRATIC", str(quadratic))
        + _COLUMN
        + """
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) v[j] = v[j] + sum[j];
    __syncwarp();
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) U[j * 32 + lane] = v[j];
    __syncwarp();
"""
        + _ELIMINATE.replace("KEEP", "")
        + "    float y = U[min(lane, N - 1) * 32 + N];"
        + _BACK
        + "    float g = b.data[w * (b.strides[0] / sizeof(float)) + min(lane, N - 1)];"
        + _SUMS
    )

    @wp.func_native(_native(n, body, entries))
    def run(
        w: int,
        lane: int,
        count: int,
        places: wp.array[int],
        M: wp.array2d[float],
        J: wp.array3d[float],
        D: wp.array2d[float],
        state: wp.array2d[int],
        b: wp.array2d[float],
        search: wp.array2d[float],
        dot: wp.array[float],
        decrement: wp.array[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def direction(
        places: wp.array[int],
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
        run(w, lane, count, places, M, J, D, state, gradient, search, search_dot, decrement)

    return direction


class Newton:
    """Put these solvers in place of the engine's when its launches are joined."""

    def __init__(self, model, data):
        self.model, self.data, self.after = model, data, False
        (tile,) = model.M_tiles
        self.n, self.entries = tile.size, data.M.shape[1]
        if tile.size != model.nv or tile.adr.size != 1:
            raise ValueError("Expected one block that holds every degree of freedom")
        elements = tile.elemid.numpy().reshape(self.n, self.n)
        places = np.zeros(self.entries, np.int32)
        for row, column in zip(*np.triu_indices(self.n), strict=True):
            if 0 <= elements[row, column] < self.entries:
                places[elements[row, column]] = row * 32 + column
        self.places = wp.array(places, dtype=int, device=tile.elemid.device)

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
        return factor(self.n, self.entries), [args[1], self.places, args[4]]

    def _solve(self, args):
        return solve(self.n), [args[2], args[3], args[4]]

    def _damped(self, args):
        inputs = [self.places, args[1], args[4], args[5]]
        return damped(self.n, self.entries), inputs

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
        inputs = [self.places, nefc, M, J, D, state, done, gradient]
        inputs += [self.model.opt.tolerance, self.scale, self.dot, self.improvement, self.alpha]
        kernel = descend(self.n, self.entries, ConstraintState.QUADRATIC.value, self.after)
        return kernel, [*inputs, *out]
