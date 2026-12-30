"""Raw depth of the cab camera, drawn by OpenGL from buffers this module owns.

It gives the bits that MuJoCo's renderer leaves in its depth buffer. The same triangles go through
the same matrices, rounded in the same order, so only work without effect on depth is left out:
lighting, colour, textures, parts outside the view and sending unchanged shapes again.
"""

import ctypes
import math

import mujoco as mj
import numpy as np
from numba import njit
from OpenGL import GL

_VERTEX = """#version 430
layout(location=0) in vec2 across;
layout(location=1) in float up;
layout(location=2) in mat4 place;
void main() { gl_Position = place * vec4(across, up, 1); }
"""
_FRAGMENT = "#version 430\nvoid main() {}\n"
_CHUNK = 20
_KEEP_M = 0.01
_COMMAND = np.dtype([(k, np.uint32) for k in ("count", "instances", "first", "vertex", "base")])
_STREAM = GL.GL_MAP_WRITE_BIT | GL.GL_MAP_PERSISTENT_BIT | GL.GL_MAP_COHERENT_BIT
_RETURN = GL.GL_MAP_READ_BIT | GL.GL_MAP_PERSISTENT_BIT | GL.GL_MAP_COHERENT_BIT
_F = np.float32


def _round_shapes(slices, stacks):
    """Unit sphere and closed cylinder as (triangles, quads), wound like MuJoCo's own."""

    def cos(a):
        return _F(math.cos(float(a)))

    def sin(a):
        return _F(math.sin(float(a)))

    turn = [_F(2 * math.pi * j / slices) for j in range(slices + 1)]
    half = stacks // 2
    pairs = list(zip(turn[:-1], turn[1:], strict=True))

    def disk(sign):
        def at(a, r):
            return cos(a) * r, sin(a) * r, sign

        cap = [at(a, _F(1) / _F(half)) for a in turn]
        triangles = [(p, q, (0, 0, sign)) for p, q in zip(cap[:-1], cap[1:], strict=True)]
        quads = []
        for i in range(half - 1):
            inner, outer = _F(i + 1) / _F(half), _F(i + 2) / _F(half)
            quads += [(at(a, outer), at(b, outer), at(b, inner), at(a, inner)) for a, b in pairs]
        return [t[::sign] for t in triangles], [q[::sign] for q in quads]

    def ball(a, e):
        return cos(a) * cos(e), sin(a) * cos(e), sin(e)

    caps, belts = [], []
    for sign in (-1, 1):
        rise = [_F(0.5 * math.pi * sign * i / half) for i in range(half)]
        caps += [(ball(a, rise[-1]), ball(b, rise[-1]), (0, 0, sign))[::sign] for a, b in pairs]
        for low, high in zip(rise[:-1], rise[1:], strict=True):
            belts += [
                (ball(a, low), ball(b, low), ball(b, high), ball(a, high))[::sign] for a, b in pairs
            ]
    rise = [_F(2 * i) / _F(stacks) - _F(1) for i in range(stacks + 1)]
    wall = [
        ((cos(a), sin(a), low), (cos(b), sin(b), low), (cos(b), sin(b), high), (cos(a), sin(a), high))
        for low, high in zip(rise[:-1], rise[1:], strict=True)
        for a, b in pairs
    ]
    bottom, top = disk(-1), disk(1)
    return (caps, belts), (bottom[0] + top[0], bottom[1] + wall + top[1])


def _box(cells):
    """Unit box as quads, wound like MuJoCo's own."""
    quads = []
    for i in range(cells):
        for j in range(cells):
            a, b, c, d = (2 / cells * k - 1 for k in (i, i + 1, j, j + 1))
            front = (a, c), (b, c), (b, d), (a, d)
            back = (a, d), (b, d), (b, c), (a, c)
            quads += [[(p, q, 1) for p, q in front], [(p, q, -1) for p, q in back]]
            quads += [[(1, p, q) for p, q in front], [(-1, p, q) for p, q in back]]
            quads += [[(p, -1, q) for p, q in front], [(p, 1, q) for p, q in back]]
    return [], quads


def _corners(shapes):
    return np.array(shapes, _F).reshape(-1, 3)


@njit(cache=True, nogil=True)
def _place(view, lens, order, pos, mat, size, out):
    """Projection * view * translation * rotation * scale in the driver's order of rounding."""
    m = np.empty((4, 4), np.float32)
    for k in range(len(order)):
        i = order[k]
        for r in range(4):
            for c in range(3):
                m[c, r] = (
                    (view[0, r] * mat[i, c] + view[1, r] * mat[i, 3 + c]) + view[2, r] * mat[i, 6 + c]
                ) * size[i, c]
            m[3, r] = (
                (view[0, r] * pos[i, 0] + view[1, r] * pos[i, 1]) + view[2, r] * pos[i, 2]
            ) + view[3, r]
        for c in range(4):
            out[k, c, 0] = lens[0] * m[c, 0]
            out[k, c, 1] = lens[1] * m[c, 1]
            out[k, c, 2] = lens[2] * m[c, 2] + lens[3] * m[c, 3]
            out[k, c, 3] = -m[c, 2]


@njit(cache=True, nogil=True)
def _parts(pos, reach, shape, eye, axes, edge, order, used):
    """List the parts that may be in view, grouped by shape. used counts them for each shape."""
    used[:] = 0
    seen = np.empty(len(pos), np.bool_)
    for i in range(len(pos)):
        x, y, z = pos[i, 0] - eye[0], pos[i, 1] - eye[1], pos[i, 2] - eye[2]
        side = abs(axes[0, 0] * x + axes[0, 1] * y + axes[0, 2] * z)
        up = abs(axes[1, 0] * x + axes[1, 1] * y + axes[1, 2] * z)
        away = axes[2, 0] * x + axes[2, 1] * y + axes[2, 2] * z
        far = reach[i] + _KEEP_M
        seen[i] = not (
            away < -far
            or side * edge[0] - away * edge[1] > far
            or up * edge[2] - away * edge[3] > far
        )
        used[shape[i]] += seen[i]
    start = np.cumsum(used) - used
    for i in range(len(pos)):
        if seen[i]:
            order[start[shape[i]]] = i
            start[shape[i]] += 1
    return used.sum()


@njit(cache=True, nogil=True)
def _hidden(low, high, eye, planes):
    """Whether a box lies wholly outside one side of the view."""
    for p in planes:
        best = 0.0
        for k in range(3):
            best += p[k] * ((high[k] if p[k] > 0 else low[k]) - eye[k])
        if best < -_KEEP_M:
            return True
    return False


@njit(cache=True, nogil=True, fastmath={"nnan", "nsz"})
def _span(row):
    low = high = row[0]
    for h in row:
        low, high = min(low, h), max(high, h)
    return low, high


@njit(cache=True, nogil=True)
def _finite(row):
    good = True
    for h in row:
        good &= h - h == 0
    return good


@njit(cache=True, nogil=True)
def _fill(row, floor, size, out):
    scale = np.float32(size)
    for j in range(len(row)):
        out[j] = np.float32((max(np.float64(row[j]), floor) - floor) / size) * scale


@njit(cache=True, nogil=True)
def _soil(height, floor, ceiling, grid, eye, planes, z, shown):
    """Write the heights of the soil in view, rounded as MuJoCo does. False if any is not finite.

    shown flags the chunks to draw, then the four sides.
    """
    n = len(height)
    across = (n - 2) // _CHUNK + 1
    low, high = np.empty((across, across)), np.empty((across, across))
    top = ceiling
    for a in range(across):
        for b in range(across):
            j0, j1 = b * _CHUNK, min(n, (b + 1) * _CHUNK + 1)
            low[a, b], high[a, b] = np.inf, -np.inf
            for i in range(a * _CHUNK, min(n, (a + 1) * _CHUNK + 1)):
                if not _finite(height[i, j0:j1]):
                    return False
                lo, hi = _span(height[i, j0:j1])
                low[a, b], high[a, b] = min(low[a, b], lo), max(high[a, b], hi)
            top = max(top, high[a, b])
    size = top - floor
    for a in range(across):
        x0, x1 = grid[a * _CHUNK], grid[min(n - 1, (a + 1) * _CHUNK)]
        for b in range(across):
            j0, j1 = b * _CHUNK, min(n, (b + 1) * _CHUNK + 1)
            box = (x0, grid[j0], max(low[a, b], floor)), (x1, grid[j1 - 1], max(high[a, b], floor))
            shown[a * across + b] = not _hidden(box[0], box[1], eye, planes)
            if shown[a * across + b]:
                for i in range(a * _CHUNK, min(n, (a + 1) * _CHUNK + 1)):
                    _fill(height[i, j0:j1], floor, size, z[i * n + j0 : i * n + j1])
    edge, side = grid[n - 1], across * across
    for k, (x0, x1, y0, y1) in enumerate(
        ((-edge, -edge, -edge, edge), (edge, edge, -edge, edge),
         (-edge, edge, -edge, -edge), (-edge, edge, edge, edge))
    ):
        shown[side + k] = not _hidden((x0, y0, floor - 1), (x1, y1, top), eye, planes)
        if shown[side + k] and k < 2:
            i = k * (n - 1)
            _fill(height[i], floor, size, z[i * n : i * n + n])
        elif shown[side + k]:
            j = (k - 2) * (n - 1)
            for i in range(n):
                _fill(height[i, j : j + 1], floor, size, z[i * n + j : i * n + j + 1])
    return True


def _field(n, radius, depth, cells):
    """Corners across the soil, then its rim and floor, with indices of the top and the sides."""
    grid = _F(radius) * (np.arange(n, dtype=_F) / (_F(0.5) * _F(n - 1)) - _F(1))
    tile = _F(radius) * (np.arange(cells + 1, dtype=_F) / (_F(0.5) * _F(cells)) - _F(1))
    ends = np.full(n, _F(radius))
    across = [np.stack(np.meshgrid(grid, grid, indexing="ij"), -1).reshape(-1, 2)]
    across += [np.stack(pair, -1) for pair in ((-ends, grid), (ends, grid), (grid, -ends), (grid, ends))]
    across += [np.stack(np.meshgrid(tile, tile, indexing="ij"), -1).reshape(-1, 2)]
    top, starts = [], []
    for a in range(0, n - 1, _CHUNK):
        for b in range(0, n - 1, _CHUNK):
            x, y = np.meshgrid(
                np.arange(a, min(n - 1, a + _CHUNK)), np.arange(b, min(n - 1, b + _CHUNK)), indexing="ij"
            )
            here = (x * n + y).ravel()
            ahead, right = here + 1, here + n
            starts.append(6 * here.size)
            top.append(np.stack([ahead, here, ahead + n, here, right, ahead + n], -1).ravel())
    k = np.arange(n - 1)
    rim = [n * n + side * n + k for side in range(4)]
    surface = [k, (n - 1) * n + k, k * n, k * n + n - 1]
    step = [1, 1, n, n]
    quads = []
    for side, back in enumerate((True, False, False, True)):
        low, high, d = rim[side], surface[side], step[side]
        quads.append(
            np.stack([low + 1, low, high, high + d] if back else [low, low + 1, high + d, high], -1)
        )
    x, y = (v.ravel() for v in np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij"))
    here = n * n + 4 * n + x * (cells + 1) + y
    quads.append(np.stack([here, here + 1, here + cells + 2, here + cells + 1], -1))
    return (
        grid.astype(float),
        np.concatenate(across),
        np.concatenate(top),
        np.array(starts),
        np.concatenate(quads).ravel(),
        -_F(depth),
    )


def _shader():
    program = GL.glCreateProgram()
    for kind, text in ((GL.GL_VERTEX_SHADER, _VERTEX), (GL.GL_FRAGMENT_SHADER, _FRAGMENT)):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, text)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(f"Could not compile the depth shader: {GL.glGetShaderInfoLog(shader)}")
        GL.glAttachShader(program, shader)
    GL.glLinkProgram(program)
    if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
        raise RuntimeError(f"Could not link the depth shader: {GL.glGetProgramInfoLog(program)}")
    return program


def _store(data):
    """A buffer on the card that never changes."""
    name = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, name)
    GL.glBufferStorage(GL.GL_COPY_WRITE_BUFFER, data.nbytes, data, 0)
    return name


def _mapped(size, flags):
    """A buffer that both sides can reach while it is drawn from, and its bytes."""
    name = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, name)
    GL.glBufferStorage(GL.GL_COPY_WRITE_BUFFER, size, None, flags)
    start = GL.glMapBufferRange(GL.GL_COPY_WRITE_BUFFER, 0, size, flags)
    if not start:
        raise RuntimeError("Could not map a depth buffer")
    return name, np.ctypeslib.as_array((ctypes.c_ubyte * size).from_address(start))


def _commands(counts, firsts, vertices, bases):
    out = np.zeros(len(counts), _COMMAND)
    out["count"], out["first"], out["vertex"], out["base"] = counts, firsts, vertices, bases
    return out


def _look(eye):
    """MuJoCo's view matrix, by columns, in its own order of rounding."""

    def unit(v):
        return v * (_F(1) / np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))

    def cross(a, b):
        return np.array(
            [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], _F
        )

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    at, ahead = np.array(eye.pos, _F), unit(np.array(eye.forward, _F))
    right = unit(cross(ahead, np.array(eye.up, _F)))
    up = unit(cross(right, ahead))
    view = np.zeros((4, 4), _F)
    view[:3, 0], view[:3, 1], view[:3, 2] = right, up, -ahead
    view[3] = -dot(right, at), -dot(up, at), dot(ahead, at), 1
    return view


def _lens(eye, width, height):
    """The four numbers of the driver's reversed projection matrix."""
    near, far = _F(eye.frustum_near), _F(eye.frustum_far)
    top, bottom = _F(eye.frustum_top), _F(eye.frustum_bottom)
    half = _F(0.5) * _F(width) / _F(height) * (top - bottom)
    deep, shift = -(far + near) / (far - near), -_F(2) * far * near / (far - near)
    return np.array(
        [
            _F(2) * near / (half + half),
            _F(2) * near / (top - bottom),
            _F(-0.5) * deep + _F(0.5) * _F(-1),
            _F(-0.5) * shift,
        ],
        _F,
    )


class _Slot:
    """What one exposure sends to the card and gets back, kept until it is read."""


class Raster:
    """Draws the depth of one model for a pinhole eye. Each slot holds one exposure in flight."""

    def __init__(self, model, scene, eye, floor, ceiling, width, height, extra):
        self.width, self.height = width, height
        self.floor, self.ceiling = floor, ceiling
        self.lens = _lens(eye, width, height)
        self.edge = []
        for tan in (1 / float(self.lens[0]), 1 / float(self.lens[1])):
            self.edge += [1 / math.hypot(1, tan), tan / math.hypot(1, tan)]
        self.edge = np.array(self.edge)
        self._list(model, scene, extra)
        soil = model.hfield("soil").id
        self.n = model.hfield_nrow[soil]
        sides = model.hfield_size[soil]
        self.grid, across, top, chunks, rim, self.under = _field(
            self.n, sides[0], sides[3], model.vis.quality.numquads
        )
        self.corners = len(across)
        self.soil_top = _commands(chunks, np.cumsum(chunks) - chunks, 0, 0)
        side = 4 * (self.n - 1)
        self.soil_rim = _commands(
            [side] * 4 + [len(rim) - 4 * side], side * np.arange(5) + len(top), 0, 0
        )
        self.program = _shader()
        self.shapes, self.across = _store(self.vertices), _store(across)
        self.faces = _store(self.indices.astype(np.uint32))
        self.soil_faces = _store(np.concatenate([top, rim]).astype(np.uint32))
        del self.vertices, self.indices
        self.slots = []
        GL.glUseProgram(self.program)
        GL.glClipControl(GL.GL_LOWER_LEFT, GL.GL_ZERO_TO_ONE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_GEQUAL)
        GL.glClearDepth(0)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_MULTISAMPLE)
        GL.glViewport(0, 0, width, height)

    def _list(self, model, scene, extra):
        """Collect the opaque parts of a drawn scene, and the triangles and quads of each shape."""
        kind = mj.mjtGeom
        parts = [g for g in scene.geoms[: scene.ngeom] if g.rgba[3] >= 0.995]
        parts = [g for g in parts if g.type != kind.mjGEOM_HFIELD]
        ball, tube = _round_shapes(model.vis.quality.numslices, model.vis.quality.numstacks)
        solids = {
            kind.mjGEOM_SPHERE: ball,
            kind.mjGEOM_CYLINDER: tube,
            kind.mjGEOM_BOX: _box(model.vis.quality.numquads),
        }
        vertices, indices, runs = [model.mesh_vert.astype(_F)], [], {}
        placed, drawn = model.nmeshvert, 0

        def run(index, base):
            nonlocal drawn
            indices.append(index)
            drawn += len(index)
            return len(index), drawn - len(index), base

        shape = []
        meshes = sorted({g.dataid // 2 for g in parts if g.type == kind.mjGEOM_MESH})
        for mesh in meshes:
            start = model.mesh_faceadr[mesh]
            faces = model.mesh_face[start : start + model.mesh_facenum[mesh]].ravel()
            runs[kind.mjGEOM_MESH, mesh] = run(faces, model.mesh_vertadr[mesh]), (0, 0, 0)
        for name, solid in solids.items():
            pair = []
            for corners in map(_corners, solid):
                vertices.append(corners)
                pair.append(run(np.arange(len(corners)), placed))
                placed += len(corners)
            runs[name, 0] = tuple(pair)
        keys = list(runs)
        for g in parts:
            if g.objtype != mj.mjtObj.mjOBJ_GEOM or g.type not in (*solids, kind.mjGEOM_MESH):
                raise ValueError(f"Cannot draw the depth of a {kind(g.type).name}")
            if g.type == kind.mjGEOM_MESH and g.dataid % 2:
                raise ValueError("Cannot draw the depth of a convex hull")
            mesh = g.type == kind.mjGEOM_MESH
            shape.append(keys.index((kind(g.type), g.dataid // 2 if mesh else 0)))
        self.ball, self.tube = keys.index((kind.mjGEOM_SPHERE, 0)), keys.index((kind.mjGEOM_CYLINDER, 0))
        self.ids = np.array([g.objid for g in parts])
        count = len(parts) + extra
        self.fixed = len(parts)
        self.shape = np.full(count, self.ball)
        self.shape[: self.fixed] = shape
        self.size, self.reach = np.ones((count, 3), _F), np.zeros(count)
        for i, g in enumerate(parts):
            if g.type == kind.mjGEOM_MESH:
                at = model.mesh_vertadr[g.dataid // 2]
                corners = model.mesh_vert[at : at + model.mesh_vertnum[g.dataid // 2]]
                self.reach[i] = np.linalg.norm(corners, axis=1).max()
            else:
                self.size[i] = g.size
                self.reach[i] = np.linalg.norm(g.size)
        self.pos = np.zeros((count, 3), _F)
        self.mat = np.tile(np.eye(3, dtype=_F).ravel(), (count, 1))
        self.vertices, self.indices = np.concatenate(vertices), np.concatenate(indices)
        self.runs = [_commands(*zip(*(r[k] for r in runs.values()), strict=True), 0) for k in (0, 1)]
        self.sky = np.any(model.tex_type == mj.mjtTexture.mjTEXTURE_SKYBOX)
        self.used, self.order = np.zeros(len(keys), np.int64), np.zeros(count, np.int64)

    def _open(self):
        """Lay out matrices, soil heights and commands in one mapped buffer, and the depth it gives."""
        s = _Slot()
        sizes = dict(
            place=(np.float32, (len(self.shape) + 2, 4, 4)),
            up=(np.float32, (self.corners,)),
            parts=(_COMMAND, (2, len(self.used))),
            sky=(_COMMAND, (2,)),
            top=(_COMMAND, (len(self.soil_top),)),
            rim=(_COMMAND, (5,)),
        )
        at, end = {}, 0
        for name, (kind, shape) in sizes.items():
            at[name] = end
            end += int(np.prod(shape)) * np.dtype(kind).itemsize
        s.buffer, raw = _mapped(end, _STREAM)
        s.at = at
        for name, (kind, shape) in sizes.items():
            size = int(np.prod(shape)) * np.dtype(kind).itemsize
            setattr(s, name, raw[at[name] : at[name] + size].view(kind).reshape(shape))
        s.up[self.n**2 :] = self.under
        s.parts[:] = self.runs
        s.sky[:] = [r[self.tube] for r in self.runs]
        s.sky["instances"], s.sky["base"] = 1, 1
        s.top[:], s.rim[:] = self.soil_top, self.soil_rim
        s.rim["instances"][4] = 1
        s.arrays = []
        for faces, across, stride, up, offset, step in (
            (self.faces, self.shapes, 12, self.shapes, 8, 12),
            (self.soil_faces, self.across, 8, s.buffer, at["up"], 4),
        ):
            array = GL.glGenVertexArrays(1)
            GL.glBindVertexArray(array)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, faces)
            for where, name, count, pace, start in ((0, across, 2, stride, 0), (1, up, 1, step, offset)):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, name)
                GL.glEnableVertexAttribArray(where)
                GL.glVertexAttribPointer(
                    where, count, GL.GL_FLOAT, False, pace, ctypes.c_void_p(start)
                )
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, s.buffer)
            for c in range(4):
                GL.glEnableVertexAttribArray(2 + c)
                GL.glVertexAttribPointer(
                    2 + c, 4, GL.GL_FLOAT, False, 64, ctypes.c_void_p(at["place"] + 16 * c)
                )
                GL.glVertexAttribDivisor(2 + c, 1)
            s.arrays.append(array)
        s.target, image = GL.glGenFramebuffers(1), GL.glGenRenderbuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, s.target)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, image)
        GL.glRenderbufferStorage(
            GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT32F, self.width, self.height
        )
        GL.glFramebufferRenderbuffer(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, image
        )
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Could not make a depth buffer")
        s.result, raw = _mapped(4 * self.width * self.height, _RETURN)
        s.depth = raw.view(np.float32).reshape(self.height, self.width)
        s.shown = np.zeros(len(self.soil_top) + 4, np.int64)
        s.fence = None
        self.slots.append(s)

    def draw(self, slot, eye, data, height, grains, load):
        """Start one exposure: grains are (x, y, z, radius), load is (position, rotation, size)."""
        while len(self.slots) <= slot:
            self._open()
        s, fixed = self.slots[slot], self.fixed
        view = _look(eye)
        axes = view[:3, :3].T.astype(float) * [[1], [1], [-1]]
        at = np.array(eye.pos, float)
        (a, b), (c, d) = self.edge[:2], self.edge[2:]
        planes = np.stack(
            [b * axes[2] + a * axes[0], b * axes[2] - a * axes[0],
             d * axes[2] + c * axes[1], d * axes[2] - c * axes[1], axes[2]]
        )
        if not _soil(height, self.floor, self.ceiling, self.grid, at, planes, s.up, s.shown):
            return False
        s.top["instances"], s.rim["instances"][:4] = s.shown[:-4], s.shown[-4:]
        self.pos[:fixed], self.mat[:fixed] = data.geom_xpos[self.ids], data.geom_xmat[self.ids]
        count = fixed + len(grains)
        self.pos[fixed:count], self.mat[fixed:count] = grains[:, :3], np.eye(3).ravel()
        self.size[fixed:count] = grains[:, 3:]
        self.reach[fixed:count] = grains[:, 3]
        if load is not None:
            self.pos[count], self.mat[count], self.size[count] = load
            self.reach[count] = np.linalg.norm(load[2])
            count += 1
        _parts(self.pos[:count], self.reach, self.shape, at, axes, self.edge, self.order, self.used)
        _place(
            view, self.lens, np.arange(2),
            np.array([[0, 0, self.floor], at], _F), np.tile(np.eye(3, dtype=_F).ravel(), (2, 1)),
            np.array([[1, 1, 1], [_F(eye.frustum_far) * _F(0.7)] * 3], _F), s.place[:2],
        )
        total = self.used.sum()
        _place(view, self.lens, self.order[:total], self.pos, self.mat, self.size, s.place[2 : 2 + total])
        s.parts["instances"] = self.used
        s.parts["base"] = 2 + np.cumsum(self.used) - self.used

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, s.target)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, s.buffer)
        GL.glBindVertexArray(s.arrays[0])
        size = _COMMAND.itemsize

        def draw(kind, start, commands):
            GL.glMultiDrawElementsIndirect(
                kind, GL.GL_UNSIGNED_INT, ctypes.c_void_p(start), commands, size
            )

        shapes = len(self.used)
        draw(GL.GL_TRIANGLES, s.at["parts"], shapes)
        draw(GL.GL_QUADS, s.at["parts"] + size * shapes, shapes)
        if self.sky:
            GL.glCullFace(GL.GL_FRONT)
            draw(GL.GL_TRIANGLES, s.at["sky"], 1)
            draw(GL.GL_QUADS, s.at["sky"] + size, 1)
            GL.glCullFace(GL.GL_BACK)
        GL.glBindVertexArray(s.arrays[1])
        draw(GL.GL_TRIANGLES, s.at["top"], len(s.top))
        draw(GL.GL_QUADS, s.at["rim"], 5)
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, s.result)
        GL.glReadPixels(
            0, 0, self.width, self.height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, ctypes.c_void_p(0)
        )
        s.fence = GL.glFenceSync(GL.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        GL.glFlush()
        return True

    def read(self, slot):
        """Wait for an exposure. Its rows run from the bottom and are overwritten by the next one."""
        s = self.slots[slot]
        done = GL.glClientWaitSync(s.fence, GL.GL_SYNC_FLUSH_COMMANDS_BIT, 10**10)
        GL.glDeleteSync(s.fence)
        s.fence = None
        if done not in (GL.GL_ALREADY_SIGNALED, GL.GL_CONDITION_SATISFIED):
            raise RuntimeError("The depth image was not drawn in time")
        return s.depth
