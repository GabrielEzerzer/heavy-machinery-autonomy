"""Solve the machine's constraints with one warp of threads a world.

The engine spends a dozen small kernels between the forces and the first search direction. Here one
loads the inertia matrix once and does the work of them all. It factors three close relatives in a
step: the inertia matrix, the same with the active constraints and the same with implicit damping.
Each thread keeps one column in registers and one more carries the right-hand side. A joined kernel
runs once a step, so most of its time goes to fetching instructions. That is why the steps are short
loops. The operations on each number and their order are those of the engine, bit for bit.
"""

from functools import cache

import numpy as np
import warp as wp
from mujoco_warp._src.solver import _use_incremental
from mujoco_warp._src.types import MJ_MINVAL, ConstraintState

from hma.world.fuse import native

_MATRIX = """
    WP_PRAGMA_UNROLL
    for (int j = 0; j <= N; ++j) U[j * 32 + lane] = 0.0f;
    {
        int at[LINES];
        float value[LINES];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < LINES; ++i) {
            at[i] = places.data[min(i * 32 + lane, ENTRIES - 1)];
            value[i] = M.data[w * ENTRIES + min(i * 32 + lane, ENTRIES - 1)];
        }
        __syncwarp();
        WP_PRAGMA_UNROLL
        for (int i = 0; i < LINES; ++i) {
            U[at[i]] = value[i];
            U[(at[i] & 31) * 32 + (at[i] >> 5)] = value[i];
        }
    }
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
    WP_PRAGMA_NO_UNROLL
    for (int k = N - 1; k >= 0; --k) {
        if (lane == k) X[k] = x = y * own;
        __syncwarp();
        if (lane < k) y = fmaf(-U[lane * 32 + k], X[k], y);
    }
"""

_FACTOR = (
    _MATRIX
    + _COLUMN
    + _ELIMINATE.replace(
        "KEEP", "if (lane < N) L.data[(w * N + k) * N + lane] = lane >= k ? u : 0.0f;"
    )
    + "    (void)own;"
)

_SOLVE = (
    """
    float y = b.data[w * N + min(lane, N - 1)];
    {
        float column[N];
        WP_PRAGMA_UNROLL
        for (int k = 0; k < N; ++k) column[k] = L.data[(w * N + k) * N + min(lane, N - 1)];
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
    if (lane < N) out.data[w * N + lane] = x;
"""
)

_DAMPED = (
    _MATRIX
    + """
    __syncwarp();
    if (lane < N) {
        U[lane * 33] = fmaf(step.data[0], damping.data[lane], U[lane * 33]);
        U[lane * 32 + N] = b.data[w * N + lane];
    }
"""
    + _COLUMN
    + _ELIMINATE.replace("KEEP", "")
    + "    float y = U[min(lane, N - 1) * 32 + N];"
    + _BACK
    + """
    if (lane < N) speed.data[w * N + lane] = fmaf(x, step.data[0], speed.data[w * N + lane]);
"""
)

_TIMES = (
    """
    if (skip.shape[0] && skip.data[w]) return;
"""
    + _MATRIX
    + """
    X[lane] = vector.data[w * N + min(lane, N - 1)];
"""
    + _COLUMN
    + """
    float product = 0.0f;
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) product = fmaf(v[j], X[j], product);
    if (lane < N) out.data[w * N + lane] = product;
"""
)

_BLOCK = """
        float mine[8], d = D.data[w * WIDE + min(from + lane % 8, ROWS - 1)];
        WP_PRAGMA_UNROLL
        for (int r = 0; r < 8; ++r)
            mine[r] = J.data[(w * TALL + min(from + r, ROWS - 1)) * PAD + min(lane, N - 1)];
        WP_PRAGMA_UNROLL
        for (int r = 0; r < 8; ++r) {
            if (from + r >= count) mine[r] = 0.0f;
            R[r * 32 + lane] = mine[r];
        }
        if (lane < 8) W[lane] = d;
        __syncwarp();
"""

_FORCES = """
        {
            const int row = from + lane, cell = w * ROWS + min(row, ROWS - 1);
            const bool real = lane < 8 && row < count;
            float pull;
            PULL
            const bool square = real && (row < ne.data[w] || !(pull >= 0.0f));
            const float push = square ? __fmul_rn(-d, pull) : 0.0f;
            if (real) {
                force.data[cell] = push;
                state.data[w * WIDE + row] = square ? QUADRATIC : SATISFIED;
            }
            if (lane < 8) H[lane] = push;
            active = __ballot_sync(~0u, square);
            __syncwarp();
            WP_PRAGMA_UNROLL
            for (int r = 0; r < 8; ++r) held = fmaf(mine[r], H[r], held);
        }
"""

_SQUARE = """
        {
            unsigned left = 0u;
            WP_PRAGMA_UNROLL
            for (int r = 0; r < 8; ++r) left |= mine[r] != 0.0f ? 1u << r : 0u;
            left = lane < N ? left & active : 0u;
            while (__any_sync(~0u, left != 0u)) {
                if (left) {
                    const int r = __ffs(left) - 1;
                    const float own = R[r * 32 + lane], weight = W[r];
                    WP_PRAGMA_UNROLL
                    for (int j = 0; j < N; ++j) sum[j] = fmaf(R[r * 32 + j] * weight, own, sum[j]);
                    left &= left - 1u;
                }
            }
            __syncwarp();
        }
"""

_GRADIENT = """
    const float g = __fadd_rn(__fadd_rn(ma, -smooth.data[at]), -held);
    if (lane == 0) {
        dot.data[w] = 0.0f;
        decrement.data[w] = 0.0f;
        size.data[w] = 1.0f;
        unchanged.data[w] = false;
    }
    __syncwarp();
    if (lane < N) {
        constraint.data[at] = held;
        gradient.data[w * gradient.shape[1] + lane] = g;
        atomicAdd(dot.data + w, __fmul_rn(g, g));
    }
    __syncwarp();
"""

_DIRECTION = (
    """
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) {
        float entry = column[j] + sum[j];
        if (lane < N) U[j * 32 + lane] = entry;
    }
    if (lane < N) U[lane * 32 + N] = g;
"""
    + _COLUMN
    + _ELIMINATE.replace("KEEP", "")
    + "    float y = U[min(lane, N - 1) * 32 + N];"
    + _BACK
    + """
    auto add = [](wp::vec2 a, wp::vec2 b) { return wp::vec2(a[0] + b[0], a[1] + b[1]); };
    if (lane < N) {
        wp::vec2 sums = wp::warp_reduce(wp::vec2(x * x, g * x), add, (1u << N) - 1u);
        search.data[at] = x * -1.0f;
        if (lane == 0) {
            length.data[w] = sums[0];
            decrement.data[w] = sums[1];
        }
    }
"""
)

_ROWS = """
    __shared__ float R[8 * 32], W[8], H[8];
    const int at = w * N + min(lane, N - 1), count = min(nefc.data[w], ROWS);
    float held = 0.0f, sum[N];
    unsigned active;
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) sum[j] = 0.0f;
"""

_CARRY = """
    float column[N];
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) column[j] = U[j * 32 + lane];
"""

_START = (
    _ROWS
    + _MATRIX
    + """
    const float q = count > 0 ? warm.data[at] : easy.data[at];
    X[lane] = q;
    __syncwarp();
"""
    + _CARRY
    + """
    float ma = 0.0f, trace = 0.0f;
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) {
        ma = fmaf(column[j], X[j], ma);
        trace = trace + U[j * 33];
    }
    if (lane < N) {
        acceleration.data[at] = q;
        momentum.data[at] = ma;
    }
    if (lane == 0) scale.data[w] = 1.0f / max(SMALLEST, trace);
    WP_PRAGMA_NO_UNROLL
    for (int from = 0; from < count; from += 8) {
"""
    + _BLOCK
    + _FORCES.replace(
        "PULL",
        """pull = 0.0f;
            WP_PRAGMA_UNROLL
            for (int j = 0; j < N; ++j) pull = fmaf(R[lane % 8 * 32 + j], X[j], pull);
            pull = __fadd_rn(pull, -target.data[cell]);
            if (real) residual.data[cell] = pull;""",
    )
    + _SQUARE
    + """
    }
"""
    + _GRADIENT
    + _DIRECTION
    + """
    X[lane] = x * -1.0f;
    __syncwarp();
    float turned = 0.0f;
    WP_PRAGMA_UNROLL
    for (int j = 0; j < N; ++j) turned = fmaf(column[j], X[j], turned);
    if (lane < N) out.data[at] = turned;
"""
)

_AGAIN = (
    """
    if (done.data[w]) return;
"""
    + _ROWS
    + """
    const float ma = momentum.data[at];
    unsigned long long squares = 0ull;
    WP_PRAGMA_NO_UNROLL
    for (int from = 0; from < count; from += 8) {
"""
    + _BLOCK
    + _FORCES.replace("PULL", "pull = residual.data[cell];")
    + """
        squares |= (unsigned long long)active << from;
    }
"""
    + _GRADIENT
    + """
    const float limit = tolerance.data[w % tolerance.shape[0]];
    const float gain = scale.data[w] * improvement.data[w];
    const float slope = scale.data[w] * sqrtf(dot.data[w]);
    if (alpha.data[w] == 0.0f || (gain > 0.0f && gain < limit) || slope < limit) return;
"""
    + _MATRIX
    + """
    __syncwarp();
"""
    + _CARRY
    + """
    WP_PRAGMA_NO_UNROLL
    for (int from = 0; from < count; from += 8) {
        active = (unsigned)(squares >> from) & 255u;
"""
    + _BLOCK
    + _SQUARE
    + """
    }
"""
    + _DIRECTION
)

_I, _F, _B = wp.array[int], wp.array[float], wp.array[bool]
_F2, _I2, _F3 = wp.array2d[float], wp.array2d[int], wp.array3d[float]
_LOOP = dict(
    places=_I,
    M=_F2,
    nefc=_I,
    ne=_I,
    J=_F3,
    D=_F2,
    smooth=_F2,
    residual=_F2,
    momentum=_F2,
    scale=_F,
    force=_F2,
    state=_I2,
    constraint=_F2,
    dot=_F,
    decrement=_F,
    size=_F,
    unchanged=_B,
    gradient=_F2,
    search=_F2,
    length=_F,
)


@cache
def _kernel(name, sizes):
    """One of the solvers below for a matrix of this size."""
    code, kinds, reads = dict(
        factor_inertia=(_FACTOR, dict(places=_I, M=_F2, L=_F2), "places M"),
        solve_inertia=(_SOLVE, dict(L=_F2, b=_F2, out=_F2), "L b"),
        solve_damped=(
            _DAMPED,
            dict(places=_I, M=_F2, b=_F2, damping=_F2, step=_F, speed=_F2),
            "places M b damping step",
        ),
        times_inertia=(
            _TIMES,
            dict(places=_I, M=_F2, vector=_F2, skip=_B, out=_F2),
            "places M vector skip",
        ),
        first_direction=(
            _START,
            _LOOP | dict(warm=_F2, easy=_F2, target=_F2, acceleration=_F2, out=_F2),
            "places M nefc ne J D smooth warm easy target",
        ),
        next_direction=(
            _AGAIN,
            _LOOP | dict(done=_B, tolerance=_F, improvement=_F, alpha=_F),
            "places M nefc ne J D smooth residual momentum scale done tolerance improvement alpha",
        ),
    )[name]
    head = "".join(f"    constexpr int {label} = {value};\n" for label, value in sizes)
    head += f"    constexpr float SMALLEST = {float(np.float32(MJ_MINVAL)).hex()}f;\n"
    head += "    constexpr int LINES = (ENTRIES + 31) / 32;\n"
    head += "    __shared__ float U[(N + 1) * 32], X[32];\n"
    return native(name, kinds, head + code, reads.split())


class Newton:
    """Put these solvers in place of the engine's when its launches are joined.

    The engine's launches up to the first search direction are noted and left out. One kernel does
    them all where the engine would multiply that direction by the inertia matrix. After a line
    search a site that has already met one of the cheaper stopping tests is done whatever its next
    direction would be, so that one is left out. A recorded step reads places each time it runs, so
    whoever keeps the recording keeps that array too.
    """

    def __init__(self, model, data):
        self.model, self.data, self.notes, self.start = model, data, {}, False
        (tile,) = model.M_tiles
        n, entries, efc = tile.size, data.M.shape[1], data.efc
        if n != model.nv or tile.adr.size != 1:
            raise ValueError("Expected one block that holds every degree of freedom")
        if _use_incremental(model) or model.is_sparse or model.dof_frictionloss.numpy().any():
            raise ValueError("Expected dense constraints without friction")
        elements = tile.elemid.numpy().reshape(n, n)
        places = np.zeros(entries, np.int32)
        for row, column in zip(*np.triu_indices(n), strict=True):
            if 0 <= elements[row, column] < entries:
                places[elements[row, column]] = row * 32 + column
        self.places = wp.array(places, dtype=int, device=tile.elemid.device)
        self.sizes = (
            ("N", n),
            ("ENTRIES", entries),
            ("ROWS", data.njmax),
            ("WIDE", efc.D.shape[1]),
            ("TALL", efc.J.shape[1]),
            ("PAD", efc.J.shape[2]),
            ("QUADRATIC", ConstraintState.QUADRATIC.value),
            ("SATISFIED", ConstraintState.SATISFIED.value),
        )

    def table(self):
        return {
            "_tile_cholesky_factorize_block": self._factor,
            "_tile_cholesky_solve_block": self._solve,
            "_tile_cholesky_factorize_solve_block": self._note("damped"),
            "_next_velocity": self._damped,
            "copy": self._copied,
            "_solve_init_dof": self._begin,
            "_linesearch_iterative_kernel": self._searched,
            "mul_m_kernel": self._times,
            "_update_gradient_cholesky": self._direction,
            **{
                name: self._note(name)
                for name in (
                    "_compute_damping_deriv",
                    "_euler_damp_qfrc",
                    "_inertia_scale",
                    "_solve_init_jaref_kernel",
                    "_update_constraint_efc",
                    "_update_constraint_init_qfrc_constraint_dense",
                    "_update_gradient_zero_grad_dot",
                    "_update_gradient_grad",
                    "_update_gradient_JTDAJ_dense_tiled",
                )
            },
        }

    def _kernel(self, name):
        return _kernel(name, self.sizes)

    def _note(self, name):
        def note(args):
            self.notes[name] = args
            return ()

        return note

    def _factor(self, args):
        return self._kernel("factor_inertia"), [self.places, args[1], args[4]]

    def _solve(self, args):
        return self._kernel("solve_inertia"), [args[2], args[3], args[4]]

    def _copied(self, args):
        """Leave out the copy of the inertia matrix that the engine adds the damping to."""
        damps = "_compute_damping_deriv" in self.notes
        return () if damps and args[1].ptr == self.data.M.ptr else None

    def _damped(self, args):
        """Solve with implicit damping and add the acceleration to the velocity."""
        m, d = self.model, self.data
        if args[2].ptr != self.notes["damped"][5].ptr or args[1].ptr != d.qvel.ptr:
            raise ValueError("Expected the velocity to follow from the damped acceleration")
        known = [self.notes["damped"][4], m.dof_damping, m.opt.timestep, d.qvel]
        return self._kernel("solve_damped"), [self.places, d.M, *known]

    def _begin(self, args):
        self.notes, self.start = {"_solve_init_dof": args}, True
        return ()

    def _searched(self, args):
        if self.start:
            raise ValueError("Expected a product with the search direction before the line search")
        self.improvement, self.alpha = args[-3], args[-2]

    def _times(self, args):
        *_, M, vector, skip, out = args
        if self.start and out.ptr == self.data.efc.Ma.ptr:
            return ()
        if self.start and "_update_gradient_cholesky" in self.notes:
            self.start = False
            _, warm, easy, acceleration, _ = self.notes["_solve_init_dof"]
            target = self.notes["_solve_init_jaref_kernel"][6]
            return self._kernel("first_direction"), [
                *self._loop(),
                *(warm, easy, target, acceleration, out),
            ]
        return self._kernel("times_inertia"), [self.places, M, vector, skip, out]

    def _direction(self, args):
        self.notes["_update_gradient_cholesky"] = args
        if self.start:
            return ()
        done = self.notes["_update_constraint_efc"][14]
        more = [done, self.model.opt.tolerance, self.improvement, self.alpha]
        return self._kernel("next_direction"), [*self._loop(), *more]

    def _loop(self):
        """The arguments that both directions share."""
        notes, d = self.notes, self.data
        smooth, constraint, momentum, _, _, gradient, dot = notes["_update_gradient_grad"]
        _, _, _, _, decrement, size, unchanged = notes["_update_gradient_zero_grad_dot"]
        residual, _, _, force, state = notes["_update_constraint_efc"][12:17]
        search, length, _ = notes["_update_gradient_cholesky"][-3:]
        scale = notes["_inertia_scale"][4]
        rows = [self.places, d.M, d.nefc, d.ne, d.efc.J, d.efc.D, smooth, residual, momentum]
        rows += [scale, force, state, constraint, dot, decrement, size, unchanged, gradient]
        return [*rows, search, length]
