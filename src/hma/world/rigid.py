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
    __shared__ float X[B][3], C[B][3], I[B][10], K[B][10], S[V][6], Q[V], P[B][6], T[B][6];
    const int b = lane;
    const bool body = lane < B, dof = lane < V;
    float p[3] = {0.0f, 0.0f, 0.0f}, q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float anchor[3], axis[3], m[9], n[9], own[10];
    if (dof) Q[lane] = QVEL[lane];
    if (body) {
        for (int s = 0; s < DEPTH; ++s) {
            const int k = PATH[b][s];
            if (k < 0) break;
            const int j = JOINT[k];
            if (j == 0) {
                for (int i = 0; i < 3; ++i) {
                    p[i] = anchor[i] = QPOS[i];
                    axis[i] = AXIS[0][i];
                }
                for (int i = 0; i < 4; ++i) q[i] = QPOS[i + 3];
                unit(q, true);
                continue;
            }
            const int held = MOCAP[k];
            float r[3], t[4], a[4], x[3];
            for (int i = 0; i < 3; ++i) x[i] = held < 0 ? POS[k][i] : MOCAP_POS[held * 3 + i];
            for (int i = 0; i < 4; ++i) a[i] = held < 0 ? QUAT[k][i] : MOCAP_QUAT[held * 4 + i];
            rotate(x, q, 0, r);
            for (int i = 0; i < 3; ++i) p[i] = ADD(r[i], p[i]);
            turn(q, a, t);
            if (j > 0) {
                rotate(AXIS[j], t, 1, axis);
                float h = (QPOS[j + 6] - START[j]) * 0.5f, z = sinf(h);
                a[0] = cosf(h);
                for (int i = 0; i < 3; ++i) {
                    a[i + 1] = MUL(AXIS[j][i], z);
                    anchor[i] = ADD(p[i], 0.0f);
                    p[i] = anchor[i];
                }
                turn(t, a, q);
            } else {
                for (int i = 0; i < 4; ++i) q[i] = t[i];
            }
            unit(q, false);
        }
        float r[3], t[4];
        matrix(q, m);
        rotate(IPOS[b], q, 2, r);
        turn(q, IQUAT[b], t);
        matrix(t, n);
        const int j = JOINT[b];
        for (int i = 0; i < 3; ++i) {
            r[i] = ADD(p[i], r[i]);
            X[b][i] = r[i];
            XIPOS[b * 3 + i] = r[i];
            if (b > 0) XPOS[b * 3 + i] = p[i];
            if (j >= 0) { XANCHOR[j * 3 + i] = anchor[i]; XAXIS[j * 3 + i] = axis[i]; }
        }
        if (b > 0) {
            for (int i = 0; i < 4; ++i) XQUAT[b * 4 + i] = q[i];
        }
        for (int i = 0; i < 9; ++i) { XMAT[b * 9 + i] = m[i]; XIMAT[b * 9 + i] = n[i]; }
    }
    __syncwarp();
    float com[3] = {0.0f, 0.0f, 0.0f};
    if (body && b > 0) {
        for (int k = b; k < b + SIZE[b]; ++k)
            for (int i = 0; i < 3; ++i) com[i] = F(MASS[k], X[k][i], com[i]);
        for (int i = 0; i < 3; ++i) {
            com[i] = WHOLE[b] < 1e-15f ? X[b][i] : com[i] / WHOLE[b];
            C[b][i] = com[i];
        }
    }
    __syncwarp();
    if (b == 0) {
        for (int i = 0; i < 3; ++i) com[i] = MUL(X[0][i], MASS[0]);
        for (int k = 1; k < B; k += SIZE[k])
            for (int i = 0; i < 3; ++i) com[i] = F(WHOLE[k], C[k][i], com[i]);
        for (int i = 0; i < 3; ++i) { com[i] = com[i] / WHOLE[0]; }
    }
    if (body) {
        float d[3], g = MASS[b];
        for (int i = 0; i < 3; ++i) {
            SUBTREE_COM[b * 3 + i] = com[i];
            if (ROOT[b] != b) com[i] = C[ROOT[b]][i];
            d[i] = ADD(X[b][i], -com[i]);
        }
        auto row = [&](int u, int v) {
            return F(MUL(INERTIA[b][2], n[u * 3 + 2]), n[v * 3 + 2],
                     F(MUL(INERTIA[b][0], n[u * 3]), n[v * 3],
                       MUL(MUL(INERTIA[b][1], n[u * 3 + 1]), n[v * 3 + 1])));
        };
        float yy = MUL(d[1], d[1]), zz = MUL(d[2], d[2]), gx = MUL(d[0], g), gy = MUL(d[1], g);
        own[0] = F(ADD(yy, zz), g, row(0, 0));
        own[1] = F(g, F(d[0], d[0], zz), row(1, 1));
        own[2] = F(g, F(d[0], d[0], yy), row(2, 2));
        own[3] = F(d[1], -gx, row(0, 1));
        own[4] = F(d[2], -gx, row(0, 2));
        own[5] = F(d[2], -gy, row(1, 2));
        own[6] = gx; own[7] = gy; own[8] = MUL(d[2], g); own[9] = g;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) { I[b][i] = own[i]; CINERT[b * 10 + i] = own[i]; }
        const int j = JOINT[b];
        if (j >= 0) {
            float o[3], c[3];
            for (int i = 0; i < 3; ++i) o[i] = ADD(com[i], -anchor[i]);
            if (j == 0) {
                for (int v = 0; v < 3; ++v) {
                    float a[3] = {m[v], m[v + 3], m[v + 6]};
                    cross(a, o, c);
                    for (int i = 0; i < 3; ++i) {
                        S[v][i] = 0.0f; S[v][i + 3] = i == v ? 1.0f : 0.0f;
                        S[v + 3][i] = a[i]; S[v + 3][i + 3] = c[i];
                    }
                }
            } else {
                cross(axis, o, c);
                for (int i = 0; i < 3; ++i) { S[j + 5][i] = axis[i]; S[j + 5][i + 3] = c[i]; }
            }
        }
    }
    __syncwarp();
    if (body) {
        float sum[10];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) sum[i] = own[i];
        if (b > 0)
            for (int k = b + 1; k < b + SIZE[b]; ++k)
                WP_PRAGMA_UNROLL
                for (int i = 0; i < 10; ++i) sum[i] = ADD(sum[i], I[k][i]);
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) { K[b][i] = sum[i]; CRB[b * 10 + i] = sum[i]; }

        float v[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, u[6], a[6];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) { u[i] = 0.0f; a[i] = ACC[i]; }
        for (int s = 0; s < CHAIN[b]; ++s) {
            const int e = s < 6 ? s : (b < ARM ? s : b + 4);
            float c[6], t[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) c[i] = S[e][i];
            if (s == 3 || s > 5) {
                WP_PRAGMA_UNROLL
                for (int i = 0; i < 6; ++i) u[i] = v[i];
            }
            if (s > 2) {
                float x[3], y[3];
                cross(u, c, t); cross(u + 3, c, x); cross(u, c + 3, y);
                for (int i = 0; i < 3; ++i) t[i + 3] = ADD(x[i], y[i]);
            }
            float w = Q[e];
            bool mine = b == 1 || s == CHAIN[b] - 1;
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) {
                v[i] = F(c[i], w, v[i]);
                a[i] = F(t[i], w, a[i]);
                if (mine) CDOF_DOT[e * 6 + i] = t[i];
            }
        }
        float f[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
    if (body && b > 0) {
        float sum[6];
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) sum[i] = P[b][i];
        for (int k = b + 1; k < b + SIZE[b]; ++k)
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) sum[i] = ADD(sum[i], P[k][i]);
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) { T[b][i] = sum[i]; CFRC_INT[b * 6 + i] = sum[i]; }
    }
    __syncwarp();
    if (b == 0) {
        float sum[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 1; k < B; k += SIZE[k])
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) sum[i] = ADD(sum[i], T[k][i]);
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) CFRC_INT[i] = sum[i];
    }
    if (dof) {
        const int e = lane, k = e < 6 ? 1 : e - 4, last = COUNT[e] - 1;
        float c[6], i10[10], r[6], bias = 0.0f;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) { c[i] = S[e][i]; CDOF[e * 6 + i] = c[i]; }
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 6; ++i) bias = F(c[i], T[k][i], bias);
        QFRC_BIAS[e] = bias;
        WP_PRAGMA_UNROLL
        for (int i = 0; i < 10; ++i) i10[i] = K[k][i];
        inertial(i10, c, false, r);
        for (int j = 0; j <= last; ++j) {
            const int o = j < last ? j : e;
            float s = 0.0f;
            WP_PRAGMA_UNROLL
            for (int i = 0; i < 6; ++i) s = F(S[o][i], r[i], s);
            MASSES[PLACE[e] + j] = j < last ? s : ADD(s, ARMATURE[e]);
        }
        float speed = Q[e], drag = DAMPING[e] != 0.0f ? MUL(-speed, DAMPING[e]) : 0.0f;
        QFRC_SPRING[e] = 0.0f; QFRC_DAMPER[e] = drag; QFRC_GRAVCOMP[e] = 0.0f;
        QFRC_PASSIVE[e] = ADD(ADD(0.0f, drag), 0.0f);
    }
#undef F
#undef MUL
#undef ADD
#undef LESS
"""


def _table(name, values):
    values = np.asarray(values)
    kind = "int" if values.dtype.kind in "iu" else "float"
    words = [str(int(v)) if kind == "int" else f"{float(v).hex()}f" for v in values.ravel()]
    shape = "".join(f"[{n}]" for n in values.shape)
    if values.ndim == 2:
        width = values.shape[1]
        words = ["{" + ", ".join(words[i : i + width]) + "}" for i in range(0, len(words), width)]
    return f"    static __constant__ const {kind} {name}{shape} = {{{', '.join(words)}}};\n"


def _shape(model):
    """The tree the kernel is written for: a base, an arm and wheels, each on one joint."""
    m = model
    bodies = range(m.nbody)
    joint = np.where(m.body_jntnum > 0, m.body_jntadr, -1)
    path, dofs = [[]], [[]]
    for b in bodies[1:]:
        parent, first = m.body_parentid[b], m.body_dofadr[b]
        path.append([*path[parent], b])
        dofs.append([*dofs[parent], *range(first, first + m.body_dofnum[b])])
    below = [[k for k in bodies if b in path[k] or b == 0] for b in bodies]
    arm = 1 + max(map(len, path))
    unused = (
        "jnt_pos jnt_stiffness jnt_stiffnesspoly dof_dampingpoly body_gravcomp"
        " actuator_armature actuator_damping actuator_dampingpoly"
    )
    fits = (
        max(m.nbody, m.nv) <= 32
        and m.ntendon == m.nflex == m.nplugin == m.opt.disableflags == 0
        and m.opt.density == m.opt.viscosity == 0
        and not any(getattr(m, name).any() for name in unused.split())
        and joint.tolist() == [-1, *range(m.njnt), *[-1] * (m.nbody - m.njnt - 1)]
        and m.jnt_type.tolist() == [_FREE, *[_HINGE] * (m.njnt - 1)]
        and all(k == list(range(b, b + len(k))) for b, k in enumerate(below))
        and path[arm - 1] == list(range(1, arm))
        and all(path[b] == [1, b] for b in range(arm, m.njnt + 1))
        and dofs[1] == list(range(6))
        and all(dofs[b] == [*range(len(dofs[b]) - 1), b + 4] for b in range(2, m.njnt + 1))
    )
    if not fits:
        raise ValueError("Expected the tracked machine the rigid step was written for")
    return joint, path, [len(k) for k in below], arm, [len(k) for k in dofs]


def _code(model, gpu):
    joint, path, size, arm, chain = _shape(model)
    depth = max(map(len, path))

    def one(name):
        return getattr(gpu, name).numpy()[0]

    start = np.zeros(model.njnt, np.float32)
    start[1:] = one("qpos0")[7:]
    rows = [chain[b] if b > 1 else d + 1 for d, b in enumerate(model.dof_bodyid)]
    if (gpu.M_rownnz.numpy() != rows).any():
        raise ValueError("Expected a full row of the inertia matrix for every joint")
    tables = dict(
        PATH=[[*p, *[-1] * (depth - len(p))] for p in path],
        JOINT=joint,
        SIZE=size,
        MOCAP=model.body_mocapid,
        ROOT=model.body_rootid,
        CHAIN=chain,
        POS=one("body_pos"),
        QUAT=one("body_quat"),
        IPOS=one("body_ipos"),
        IQUAT=one("body_iquat"),
        MASS=one("body_mass"),
        WHOLE=one("body_subtreemass"),
        INERTIA=one("body_inertia"),
        AXIS=one("jnt_axis"),
        START=start,
        ACC=np.r_[np.zeros(3, np.float32), -gpu.opt.gravity.numpy()[0]],
        COUNT=rows,
        PLACE=gpu.M_rowadr.numpy(),
        ARMATURE=one("dof_armature"),
        DAMPING=one("dof_damping"),
    )
    code = f"    constexpr int B = {model.nbody}, V = {model.nv}, DEPTH = {depth}, ARM = {arm};\n"
    for name in _INPUTS + _OUTPUTS:
        label = "MASSES" if name == "M" else name.upper()
        code += f"    float* {label} = (float*)((char*){name}.data + w * {name}.strides[0]);\n"
    code += "".join(_table(k, v) for k, v in tables.items()) + _MATHS + _STEP
    return "#if defined(__CUDA_ARCH__)\n" + code + "\n#endif\n"


def build(model, gpu, data):
    """One kernel and its arguments, in place of the launches named in REPLACED."""

    @wp.func_native(_code(model, gpu))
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
