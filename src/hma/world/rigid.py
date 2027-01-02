"""Move the machine's steel with one warp of threads a world.

The engine walks any tree of bodies, one small kernel a quantity, and hands every result on through
memory. Here each thread keeps one body and, in the later half, one degree of freedom. It works out
its own chain of joints in registers, and only sums over the whole machine pass through on-chip
memory. Every operation and its rounding are those of the engine, written out as fused or separate
on purpose, so every array the engine fills holds the same bits. Another kind of model is refused.
"""

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.types import vec10

REPLACED = (
    "_compute_body_matrices _compute_body_inertial_frames _subtree_com _subtree_com_world _cinert"
    " _cdof _crb_subtree _M _comvel_root _comvel_branch _spring_damper_dof_passive _gravity_force"
    " _qfrc_passive_kernel _cacc_world _cacc_branch _cfrc _cfrc_subtree _cfrc_world _qfrc_bias"
).split()

_FREE, _HINGE = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
_BODY = "body_pos body_quat body_ipos body_iquat body_mass body_subtreemass body_inertia"
_INPUTS = "qpos qvel mocap_pos mocap_quat".split()
_OUTPUTS = (
    "xpos xquat xanchor xaxis xmat xipos ximat subtree_com cinert cdof crb M cvel cdof_dot"
    " qfrc_spring qfrc_damper qfrc_gravcomp qfrc_passive cacc cfrc_int qfrc_bias"
).split()

_MATHS = """
#define F(a, b, c) fmaf(a, b, c)
#define MUL(a, b) __fmul_rn(a, b)
#define ADD(a, b) __fadd_rn(a, b)
#define LESS(a, b, c, d) fmaf(a, b, -__fmul_rn(c, d))
    auto turn = [](const float* u, const float* v, float* r) {
        float w = F(u[3], -v[3], F(u[2], -v[2], LESS(u[0], v[0], u[1], v[1])));
        float x = F(u[3], -v[2], F(u[2], v[3], F(u[0], v[1], MUL(u[1], v[0]))));
        float y = F(u[3], v[1], F(u[2], v[0], LESS(u[0], v[2], u[1], v[3])));
        float z = F(u[3], v[0], F(u[2], -v[1], F(u[0], v[3], MUL(u[1], v[2]))));
        r[0] = w; r[1] = x; r[2] = y; r[3] = z;
    };
    auto unit = [](float* q, bool base) {
        float s = base ? F(q[0], q[0], MUL(q[1], q[1])) : F(q[1], q[1], MUL(q[0], q[0]));
        float l = sqrtf(F(q[3], q[3], F(q[2], q[2], s)));
        if (l > 0.0f) {
            s = 1.0f / l;
            for (int i = 0; i < 4; ++i) q[i] = MUL(q[i], s);
        }
    };
    auto rotate = [](const float* v, const float* q, int form, float* r) {
        float d = F(v[2], q[3], F(v[0], q[1], MUL(v[1], q[2])));
        float s = form == 1 ? F(q[2], q[2], MUL(q[1], q[1])) : F(q[1], q[1], MUL(q[2], q[2]));
        float k = F(q[0], q[0], -F(q[3], q[3], s));
        float w = ADD(q[0], q[0]);
        float c[3] = {LESS(v[2], q[2], v[1], q[3]), LESS(v[0], q[3], v[2], q[1]),
                      LESS(v[1], q[1], v[0], q[2])};
        for (int i = 0; i < 3; ++i) {
            float u = q[i + 1], a = MUL(d, u);
            r[i] = F(w, c[i], form == 0 ? F(a, 2.0f, MUL(v[i], k)) : F(v[i], k, F(d, u, a)));
        }
    };
    auto matrix = [](const float* q, float* m) {
        float a = MUL(q[1], q[1]);
        m[0] = F(-q[3], q[3], F(-q[2], q[2], F(q[0], q[0], a)));
        m[4] = F(-q[3], q[3], F(q[2], q[2], F(q[0], q[0], -a)));
        m[8] = F(q[3], q[3], F(-q[2], q[2], F(q[0], q[0], -a)));
        float s = MUL(q[0], q[3]), t = MUL(q[0], q[2]), u = MUL(q[0], q[1]);
        m[1] = F(q[1], q[2], -s); m[3] = F(q[1], q[2], s);
        m[2] = F(q[1], q[3], t); m[6] = F(q[1], q[3], -t);
        m[5] = F(q[2], q[3], -u); m[7] = F(q[2], q[3], u);
        m[1] = ADD(m[1], m[1]); m[3] = ADD(m[3], m[3]); m[2] = ADD(m[2], m[2]);
        m[6] = ADD(m[6], m[6]); m[5] = ADD(m[5], m[5]); m[7] = ADD(m[7], m[7]);
    };
    auto cross = [](const float* a, const float* b, float* r) {
        r[0] = LESS(a[1], b[2], a[2], b[1]);
        r[1] = LESS(a[2], b[0], a[0], b[2]);
        r[2] = LESS(a[0], b[1], a[1], b[0]);
    };
    auto inertial = [](const float* i, const float* v, bool moving, float* r) {
        float s = moving ? F(i[3], v[0], MUL(i[1], v[1])) : F(v[1], i[1], MUL(v[0], i[3]));
        r[0] = F(i[7], v[5], F(i[8], -v[4], F(i[4], v[2], F(i[0], v[0], MUL(i[3], v[1])))));
        r[1] = F(-v[5], i[6], F(i[8], v[3], F(v[2], i[5], s)));
        r[2] = F(v[4], i[6], F(i[7], -v[3], F(v[2], i[2], F(v[0], i[4], MUL(v[1], i[5])))));
        r[3] = F(v[3], i[9], LESS(v[1], i[8], v[2], i[7]));
        r[4] = F(v[4], i[9], LESS(v[2], i[6], v[0], i[8]));
        r[5] = F(v[5], i[9], LESS(v[0], i[7], v[1], i[6]));
    };
"""

_STEP = """
    __shared__ float Q[V], P[B][6], W[B][4];
    const int b = lane, size = b == 1 ? JOINTS : b > 1 && b < ARM ? ARM - b : 1;
    const bool body = b < B, steel = b > 0 && b <= JOINTS, arm = b < ARM, dof = b < V;
    float numbers[25];
    WP_PRAGMA_UNROLL
    for (int i = 0; i < 25; ++i) numbers[i] = OWN[i][lane];
    const float *ipos = numbers + 7, *iquat = numbers + 10, *inertia = numbers + 16;
    const float mass = numbers[14], whole = numbers[15], *hinge = numbers + 19;
    float p[3] = {0.0f, 0.0f, 0.0f}, q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float pos[3] = {numbers[0], numbers[1], numbers[2]};
    float quat[4] = {numbers[3], numbers[4], numbers[5], numbers[6]}, bend[4];
    float anchor[3], axis[3], before[4], m[9], n[9], own[10], com[3], mine[6];
    const float speed = dof ? QVEL[lane] : 0.0f;
    if (b > JOINTS && body && HELD) {
        for (int i = 0; i < 3; ++i) pos[i] = MOCAP_POS[(b - JOINTS - 1) * 3 + i];
        for (int i = 0; i < 4; ++i) quat[i] = MOCAP_QUAT[(b - JOINTS - 1) * 4 + i];
    }
    if (steel) {
        float h = (QPOS[b + 5] - numbers[22]) * 0.5f, z = sinf(h);
        bend[0] = cosf(h);
        for (int i = 0; i < 3; ++i) {
            bend[i + 1] = MUL(hinge[i], z);
            p[i] = anchor[i] = QPOS[i];
            axis[i] = hinge[i];
        }
        for (int i = 0; i < 4; ++i) { W[b][i] = bend[i]; q[i] = QPOS[i + 3]; }
        unit(q, true);
    }
    if (dof) Q[lane] = speed;
    __syncwarp();
    auto step = [&](const float* x, const float* a, const float* t, bool bent) {
        float r[3];
        rotate(x, q, 0, r);
        for (int i = 0; i < 3; ++i) p[i] = ADD(r[i], p[i]);
        turn(q, a, before);
        if (bent) {
            for (int i = 0; i < 3; ++i) p[i] = ADD(p[i], 0.0f);
            turn(before, t, q);
        } else {
            for (int i = 0; i < 4; ++i) q[i] = before[i];
        }
        unit(q, false);
    };
    WP_PRAGMA_UNROLL
    for (int s = 2; s < ARM - 1; ++s)
        if (arm && b > s) {
            float t[4] = {W[s][0], W[s][1], W[s][2], W[s][3]};
            step(POS[s], QUAT[s], t, true);
        }
    if (body) {
        float r[3], t[4];
        if (b > 1) step(pos, quat, bend, steel);
        if (b > 1 && steel) {
            rotate(hinge, before, 1, axis);
            for (int i = 0; i < 3; ++i) anchor[i] = p[i];
        }
        matrix(q, m);
        rotate(ipos, q, 2, r);
        turn(q, iquat, t);
        matrix(t, n);
        for (int i = 0; i < 3; ++i) {
            r[i] = ADD(p[i], r[i]);
            XIPOS[b * 3 + i] = com[i] = r[i];
            XPOS[b * 3 + i] = p[i];
            if (steel) { XANCHOR[b * 3 + i - 3] = anchor[i]; XAXIS[b * 3 + i - 3] = axis[i]; }
        }
        for (int i = 0; i < 4; ++i) XQUAT[b * 4 + i] = q[i];
        for (int i = 0; i < 9; ++i) { XMAT[b * 9 + i] = m[i]; XIMAT[b * 9 + i] = n[i]; }
    }
    __syncwarp();
    float centre[3] = {com[0], com[1], com[2]};
    {
        float sum[3];
        for (int i = 0; i < 3; ++i) sum[i] = b > JOINTS ? F(mass, centre[i], 0.0f) : 0.0f;
        WP_PRAGMA_UNROLL
        for (int k = 1; k <= JOINTS; ++k)
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 3; ++i) {
                float x = XIPOS[k * 3 + i];
                if (k >= b && k < b + size) sum[i] = F(MASS[k], x, sum[i]);
            }
        if (body && b > 0)
            for (int i = 0; i < 3; ++i) {
                com[i] = whole < 1e-15f ? centre[i] : sum[i] / whole;
                SUBTREE_COM[b * 3 + i] = com[i];
            }
    }
    __syncwarp();
    if (b == 0) {
        for (int i = 0; i < 3; ++i) com[i] = MUL(centre[i], mass);
        WP_PRAGMA_UNROLL
        for (int k = 1; k < B; k = k == 1 ? JOINTS + 1 : k + 1)
            for (int i = 0; i < 3; ++i) com[i] = F(WHOLE[k], SUBTREE_COM[k * 3 + i], com[i]);
        for (int i = 0; i < 3; ++i) { com[i] = com[i] / whole; SUBTREE_COM[i] = com[i]; }
    }
    if (body) {
        float d[3];
        for (int i = 0; i < 3; ++i) {
            if (steel) com[i] = SUBTREE_COM[3 + i];
            d[i] = ADD(centre[i], -com[i]);
        }
        auto row = [&](int u, int v) {
            return F(MUL(inertia[2], n[u * 3 + 2]), n[v * 3 + 2],
                     F(MUL(inertia[0], n[u * 3]), n[v * 3],
                       MUL(MUL(inertia[1], n[u * 3 + 1]), n[v * 3 + 1])));
        };
        float yy = MUL(d[1], d[1]), zz = MUL(d[2], d[2]);
        float gx = MUL(d[0], mass), gy = MUL(d[1], mass);
        own[0] = F(ADD(yy, zz), mass, row(0, 0));
        own[1] = F(mass, F(d[0], d[0], zz), row(1, 1));
        own[2] = F(mass, F(d[0], d[0], yy), row(2, 2));
        own[3] = F(d[1], -gx, row(0, 1));
        own[4] = F(d[2], -gx, row(0, 2));
        own[5] = F(d[2], -gy, row(1, 2));
        own[6] = gx; own[7] = gy; own[8] = MUL(d[2], mass); own[9] = mass;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) CINERT[b * 10 + i] = own[i];
    }
    if (steel) {
        float o[3];
        for (int i = 0; i < 3; ++i) o[i] = ADD(com[i], -anchor[i]);
        cross(axis, o, mine + 3);
        for (int i = 0; i < 3; ++i) mine[i] = axis[i];
        if (b == 1) {
            for (int v = 0; v < 3; ++v) {
                float a[3] = {m[v], m[v + 3], m[v + 6]}, c[3];
                cross(a, o, c);
                for (int i = 0; i < 3; ++i) {
                    CDOF[v * 6 + i] = 0.0f; CDOF[v * 6 + i + 3] = i == v ? 1.0f : 0.0f;
                    CDOF[v * 6 + i + 18] = a[i]; CDOF[v * 6 + i + 21] = c[i];
                }
            }
        } else {
            for (int i = 0; i < 6; ++i) CDOF[b * 6 + i + 24] = mine[i];
        }
    }
    __syncwarp();
    {
        float sum[10];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) sum[i] = own[i];
        WP_PRAGMA_UNROLL
        for (int k = 2; k <= JOINTS; ++k)
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 10; ++i) {
                float x = CINERT[k * 10 + i];
                if (k > b && k < b + size) sum[i] = ADD(sum[i], x);
            }
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) if (body) CRB[b * 10 + i] = sum[i];
    }
    float v[6], u[6], a[6];
    WP_PRAGMA_UNROLL
    for (int i = 0; i < 6; ++i) { v[i] = 0.0f; u[i] = 0.0f; a[i] = ACC[i]; }
    auto join = [&](const float* c, float w, bool turns, float* out) {
        float t[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (turns) {
            float x[3], y[3];
            cross(u, c, t); cross(u + 3, c, x); cross(u, c + 3, y);
            for (int i = 0; i < 3; ++i) t[i + 3] = ADD(x[i], y[i]);
        }
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) {
            v[i] = F(c[i], w, v[i]);
            a[i] = F(t[i], w, a[i]);
            if (out) out[i] = t[i];
        }
    };
    if (steel) {
        WP_PRAGMA_UNROLL
        for (int s = 0; s < ARM + 3; ++s) {
            float c[6], w = Q[s];
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) c[i] = CDOF[s * 6 + i];
            if (s == 3 || s > 5) {
                WP_PRAGMA_UNROLL
                for (int i = 0; i < 6; ++i) if (s < 6 || (arm && b > s - 4)) u[i] = v[i];
            }
            if (s < 6) {
                float t[6];
                join(c, w, s > 2, t);
                WP_PRAGMA_UNROLL
                for (int i = 0; i < 6; ++i) if (b == 1) CDOF_DOT[s * 6 + i] = t[i];
            } else if (arm && b > s - 4) {
                join(c, w, true, nullptr);
            }
        }
        if (b > 1) {
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) u[i] = v[i];
            join(mine, Q[b + 4], true, CDOF_DOT + b * 6 + 24);
        }
    }
    float f[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (body) {
        if (b > 0) {
            float h[6], x[3], y[3], z[3];
            inertial(own, a, false, f);
            inertial(own, v, true, h);
            cross(v, h, x); cross(v + 3, h + 3, y); cross(v, h + 3, z);
            for (int i = 0; i < 3; ++i) {
                f[i] = ADD(f[i], ADD(x[i], y[i]));
                f[i + 3] = ADD(f[i + 3], z[i]);
            }
        }
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) {
            P[b][i] = f[i];
            CVEL[b * 6 + i] = v[i];
            CACC[b * 6 + i] = a[i];
        }
    }
    __syncwarp();
    WP_PRAGMA_UNROLL
    for (int k = 2; k <= JOINTS; ++k)
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) {
            float x = P[k][i];
            if (k > b && k < b + size) f[i] = ADD(f[i], x);
        }
    WP_PRAGMA_UNROLL
    for (int i = 0; i < 6; ++i) if (body && b > 0) CFRC_INT[b * 6 + i] = f[i];
    __syncwarp();
    if (b == 0) {
        float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        WP_PRAGMA_UNROLL
        for (int k = 1; k < B; k = k == 1 ? JOINTS + 1 : k + 1)
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) sum[i] = ADD(sum[i], CFRC_INT[k * 6 + i]);
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) CFRC_INT[i] = sum[i];
    }
    if (dof) {
        const int e = lane, k = e < 6 ? 1 : e - 4, last = e < ARM + 4 ? e : 6;
        const int full = ARM + 4, over = e - full;
        const int place = over < 0 ? e * (e + 1) / 2 : full * (full + 1) / 2 + 7 * over;
        float c[6], whole[10], r[6], bias = 0.0f;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) c[i] = CDOF[e * 6 + i];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) bias = F(c[i], CFRC_INT[k * 6 + i], bias);
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) whole[i] = CRB[k * 10 + i];
        inertial(whole, c, false, r);
        float s = 0.0f;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) s = F(c[i], r[i], s);
        MASSES[place + last] = ADD(s, numbers[23]);
        WP_PRAGMA_UNROLL
        for (int j = 0; j < ARM + 3; ++j) {
            s = 0.0f;
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) s = F(CDOF[j * 6 + i], r[i], s);
            if (j < last) MASSES[place + j] = s;
        }
        float drag = numbers[24] != 0.0f ? MUL(-speed, numbers[24]) : 0.0f;
        QFRC_BIAS[e] = bias;
        QFRC_SPRING[e] = 0.0f; QFRC_DAMPER[e] = drag; QFRC_GRAVCOMP[e] = 0.0f;
        QFRC_PASSIVE[e] = ADD(ADD(0.0f, drag), 0.0f);
    }
    __syncwarp();
    SEND
#undef F
#undef MUL
#undef ADD
#undef LESS
"""


def _table(name, values, space="__constant__"):
    values = np.asarray(values, np.float32)
    words = [f"{float(v).hex()}f" for v in values.ravel()]
    shape = "".join(f"[{n}]" for n in values.shape)
    if values.ndim == 2:
        width = values.shape[1]
        words = ["{" + ", ".join(words[i : i + width]) + "}" for i in range(0, len(words), width)]
    return f"    static {space} const float {name}{shape} = {{{', '.join(words)}}};\n"


def _check(model, gpu):
    """Refuse any machine but the one the kernel is written for.

    A free base carries an arm of hinges and then rollers, one joint a body. Other bodies stand in
    the world and do not move with it.
    """
    m, bodies = model, range(model.nbody)
    path, dofs = [[]], [[]]
    for b in bodies[1:]:
        parent, first = m.body_parentid[b], m.body_dofadr[b]
        path.append([*path[parent], b])
        dofs.append([*dofs[parent], *range(first, first + m.body_dofnum[b])])
    arm, joints, free = 1 + max(map(len, path)), m.njnt, m.nbody - m.njnt - 1
    below = [[k for k in bodies if b in path[k]] for b in bodies]
    tree = [list(range(1, joints + 1)), *(list(range(b, arm)) for b in range(2, arm))]
    held = list(range(free)) if m.nmocap else [-1] * free
    rows = [dofs[b][: d + 1] if b == 1 else dofs[b] for d, b in enumerate(m.dof_bodyid)]
    starts = np.cumsum([0, *map(len, rows)])
    unused = (
        "jnt_pos jnt_stiffness jnt_stiffnesspoly dof_dampingpoly body_gravcomp"
        " actuator_armature actuator_damping actuator_dampingpoly"
    )
    fits = (
        max(m.nbody, m.nv) <= 32
        and m.ntendon == m.nflex == m.nplugin == m.opt.disableflags == 0
        and m.opt.density == m.opt.viscosity == 0
        and not any(getattr(m, name).any() for name in unused.split())
        and m.body_jntnum.tolist() == [0, *[1] * joints, *[0] * free]
        and m.jnt_type.tolist() == [_FREE, *[_HINGE] * (joints - 1)]
        and below[1:arm] == tree
        and all(path[b] == [1, b] for b in range(arm, joints + 1))
        and all(path[b] == [b] for b in range(joints + 1, m.nbody))
        and m.body_mocapid.tolist() == [*[-1] * (joints + 1), *held]
        and (gpu.M_rownnz.numpy() == [len(r) for r in rows]).all()
        and (gpu.M_rowadr.numpy() == starts[:-1]).all()
    )
    if not fits:
        raise ValueError("Expected the tracked machine the rigid step was written for")
    return arm


def _lanes(values):
    """One row of 32 a number, so that every thread reads its own from one line."""
    values = values.reshape(len(values), -1)
    return np.pad(values, ((0, 32 - len(values)), (0, 0))).T


def _row(array):
    return array.strides[0] // 4


def _code(model, gpu, data):
    arm = _check(model, gpu)

    def one(name):
        return getattr(gpu, name).numpy()[0].astype(np.float32)

    start = np.zeros(model.nbody, np.float32)
    start[2 : model.njnt + 1] = one("qpos0")[7:]
    axis = np.zeros((model.nbody, 3), np.float32)
    axis[1 : model.njnt + 1] = one("jnt_axis")
    columns = [one(name) for name in _BODY.split()] + [axis, start]
    columns += [one("dof_armature"), one("dof_damping")]
    own = np.concatenate([_lanes(c) for c in columns])
    code = f"    constexpr int B = {model.nbody}, V = {model.nv}, JOINTS = {model.njnt};\n"
    code += f"    constexpr int ARM = {arm};\n"
    code += f"    constexpr bool HELD = {str(model.nmocap > 0).lower()};\n"
    for name, values in dict(
        POS=one("body_pos"),
        QUAT=one("body_quat"),
        MASS=one("body_mass"),
        WHOLE=one("body_subtreemass"),
        ACC=np.r_[np.zeros(3, np.float32), -gpu.opt.gravity.numpy()[0]],
    ).items():
        code += _table(name, values)
    code += _table("OWN", own, "__device__")
    sizes = {name: _row(getattr(data, name)) for name in _INPUTS + _OUTPUTS}
    code += f"    __shared__ float held[{sum(sizes[name] for name in _OUTPUTS)}];\n"
    take, send, at = [], [], 0
    for name, size in sizes.items():
        label = "MASSES" if name == "M" else name.upper()
        where = f"(float*)((char*){name}.data + w * {name}.strides[0])"
        if name in _INPUTS:
            code += f"    const float* {label} = {where};\n"
            continue
        code += f"    float *{label} = held + {at}, *{label}_OUT = {where};\n"
        first = {"xpos": 3, "xquat": 4}.get(name, 0)
        for i in range(0, size, 32):
            test = [f"lane >= {first}"] * (i < first) + [f"lane < {size - i}"] * (size < i + 32)
            test = f"if ({' && '.join(test)}) " if test else ""
            send.append(f"    {test}{label}_OUT[{i} + lane] = line[{len(take)}];\n")
            take.append(f"    {test}line[{len(take)}] = {label}[{i} + lane];\n")
        at += size
    send = "".join([f"    float line[{len(take)}];\n", *take, *send])
    code += _MATHS + _STEP.replace("    SEND\n", send)
    return "#if defined(__CUDA_ARCH__)\n" + code + "\n#endif\n"


def build(model, gpu, data):
    """One kernel and its arguments, in place of the launches named in REPLACED."""

    @wp.func_native(_code(model, gpu, data))
    def run(
        w: int,
        lane: int,
        qpos: wp.array2d[float],
        qvel: wp.array2d[float],
        mocap_pos: wp.array2d[wp.vec3],
        mocap_quat: wp.array2d[wp.quat],
        xpos: wp.array2d[wp.vec3],
        xquat: wp.array2d[wp.quat],
        xanchor: wp.array2d[wp.vec3],
        xaxis: wp.array2d[wp.vec3],
        xmat: wp.array2d[wp.mat33],
        xipos: wp.array2d[wp.vec3],
        ximat: wp.array2d[wp.mat33],
        subtree_com: wp.array2d[wp.vec3],
        cinert: wp.array2d[vec10],
        cdof: wp.array2d[wp.spatial_vector],
        crb: wp.array2d[vec10],
        M: wp.array2d[float],
        cvel: wp.array2d[wp.spatial_vector],
        cdof_dot: wp.array2d[wp.spatial_vector],
        qfrc_spring: wp.array2d[float],
        qfrc_damper: wp.array2d[float],
        qfrc_gravcomp: wp.array2d[float],
        qfrc_passive: wp.array2d[float],
        cacc: wp.array2d[wp.spatial_vector],
        cfrc_int: wp.array2d[wp.spatial_vector],
        qfrc_bias: wp.array2d[float],
    ): ...

    @wp.kernel(module="unique", enable_backward=False)
    def move_steel(
        qpos: wp.array2d[float],
        qvel: wp.array2d[float],
        mocap_pos: wp.array2d[wp.vec3],
        mocap_quat: wp.array2d[wp.quat],
        xpos: wp.array2d[wp.vec3],
        xquat: wp.array2d[wp.quat],
        xanchor: wp.array2d[wp.vec3],
        xaxis: wp.array2d[wp.vec3],
        xmat: wp.array2d[wp.mat33],
        xipos: wp.array2d[wp.vec3],
        ximat: wp.array2d[wp.mat33],
        subtree_com: wp.array2d[wp.vec3],
        cinert: wp.array2d[vec10],
        cdof: wp.array2d[wp.spatial_vector],
        crb: wp.array2d[vec10],
        M: wp.array2d[float],
        cvel: wp.array2d[wp.spatial_vector],
        cdof_dot: wp.array2d[wp.spatial_vector],
        qfrc_spring: wp.array2d[float],
        qfrc_damper: wp.array2d[float],
        qfrc_gravcomp: wp.array2d[float],
        qfrc_passive: wp.array2d[float],
        cacc: wp.array2d[wp.spatial_vector],
        cfrc_int: wp.array2d[wp.spatial_vector],
        qfrc_bias: wp.array2d[float],
    ):
        w, lane = wp.tid()
        run(
            w,
            lane,
            qpos,
            qvel,
            mocap_pos,
            mocap_quat,
            xpos,
            xquat,
            xanchor,
            xaxis,
            xmat,
            xipos,
            ximat,
            subtree_com,
            cinert,
            cdof,
            crb,
            M,
            cvel,
            cdof_dot,
            qfrc_spring,
            qfrc_damper,
            qfrc_gravcomp,
            qfrc_passive,
            cacc,
            cfrc_int,
            qfrc_bias,
        )

    run.reads = _INPUTS
    return move_steel, [getattr(data, name) for name in _INPUTS + _OUTPUTS]


def table(model, gpu, data):
    """What to launch in place of the engine's kernels when they are joined."""
    step = build(model, gpu, data)
    return {**dict.fromkeys(REPLACED, lambda _: ()), "_kinematics_branch": lambda _: step}
