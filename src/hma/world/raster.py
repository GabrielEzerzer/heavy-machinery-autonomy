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
from OpenGL.raw.GL.VERSION.GL_1_1 import glReadPixels
from OpenGL.raw.GL.VERSION.GL_4_3 import glMultiDrawElementsIndirect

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
        (
            (cos(a), sin(a), low),
            (cos(b), sin(b), low),
            (cos(b), sin(b), high),
            (cos(a), sin(a), high),
        )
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


@njit(cache=True, nogil=True)
def _look(at, forward, up):
    """MuJoCo's view matrix by columns, in its order of rounding."""

    def unit(v):
        return v * (np.float32(1) / np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))

    def cross(a, b):
        out = np.empty(3, np.float32)
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            out[k] = a[i] * b[j] - a[j] * b[i]
        return out

    ahead = unit(forward)
    right = unit(cross(ahead, up))
    view = np.zeros((4, 4), np.float32)
    for k, v in enumerate((right, unit(cross(right, ahead)), -ahead)):
        view[:3, k] = v
        view[3, k] = -(v[0] * at[0] + v[1] * at[1] + v[2] * at[2])
    view[3, 3] = 1
    return view


@njit(cache=True, nogil=True)
def _planes(view, edge):
    """Inward normals of the four sides of the view, then of the plane through the eye."""
    out = np.empty((5, 3))
    for k in range(3):
        away = -view[k, 2]
        for side in range(2):
            out[2 * side, k] = edge[side, 1] * away + edge[side, 0] * view[k, side]
            out[2 * side + 1, k] = edge[side, 1] * away - edge[side, 0] * view[k, side]
        out[4, k] = away
    return out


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


@njit(cache=True, nogil=True)
def _parts(pos, reach, shape, eye, planes, order, used):
    """List the parts that may be in view, grouped by shape. used counts them for each shape."""
    used[:] = 0
    seen = np.empty(len(pos), np.bool_)
    for i in range(len(pos)):
        seen[i] = True
        for p in planes:
            inside = 0.0
            for k in range(3):
                inside += p[k] * (pos[i, k] - eye[k])
            seen[i] &= inside > -reach[i] - _KEEP_M
        used[shape[i]] += seen[i]
    start = np.cumsum(used) - used
    for i in range(len(pos)):
        if seen[i]:
            order[start[shape[i]]] = i
            start[shape[i]] += 1
    return used.sum()


@njit(cache=True, nogil=True)
def _place(view, lens, order, pos, mat, size, out):
    """Projection * view * translation * rotation * scale in the driver's order of rounding."""
    m = np.empty((4, 4), np.float32)
    for k in range(len(order)):
        i = order[k]
        x, turn = pos[i], mat[i]
        for r in range(4):
            v = view[0, r], view[1, r], view[2, r]
            for c in range(3):
                across = (v[0] * turn[c] + v[1] * turn[3 + c]) + v[2] * turn[6 + c]
                m[c, r] = across * size[i, c]
            m[3, r] = ((v[0] * x[0] + v[1] * x[1]) + v[2] * x[2]) + view[3, r]
        for c in range(4):
            out[k, c, 0] = lens[0] * m[c, 0]
            out[k, c, 1] = lens[1] * m[c, 1]
            out[k, c, 2] = lens[2] * m[c, 2] + lens[3] * m[c, 3]
            out[k, c, 3] = -m[c, 2]


@njit(cache=True, nogil=True, fastmath={"nnan", "nsz"})
def _reach(rows):
    low = high = rows[0, 0]
    for row in rows:
        for h in row:
            low, high = min(low, h), max(high, h)
    return low, high


@njit(cache=True, nogil=True)
def _soil(data, size, floor, under, grid, eye, planes, z, shown):
    """Write the heights of the soil in view, and flag its chunks and then its sides to draw."""
    n = len(data)
    chunks = (n - 2) // _CHUNK + 1
    top = 0.0
    for a in range(chunks):
        r0, r1 = a * _CHUNK, min(n, (a + 1) * _CHUNK + 1)
        for b in range(chunks):
            c0, c1 = b * _CHUNK, min(n, (b + 1) * _CHUNK + 1)
            low, high = _reach(data[r0:r1, c0:c1])
            top = max(top, high)
            near = grid[c0], grid[r0], floor + low * size
            seen = not _hidden(near, (grid[c1 - 1], grid[r1 - 1], floor + high * size), eye, planes)
            shown[a * chunks + b] = seen
            if seen:
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        z[r * n + c] = data[r, c] * size
    edge = grid[n - 1]
    for k in range(4):
        far = edge if k % 2 else -edge
        near = (far, -edge, floor + under) if k < 2 else (-edge, far, floor + under)
        upto = (far, edge, floor + top * size) if k < 2 else (edge, far, floor + top * size)
        seen = not _hidden(near, upto, eye, planes)
        shown[chunks * chunks + k] = seen
        if seen:
            for i in range(n):
                r, c = (i, k % 2 * (n - 1)) if k < 2 else (k % 2 * (n - 1), i)
                z[r * n + c] = data[r, c] * size


def _field(n, radius, tiles):
    """Corners of the soil in the plane, its rim and its underside, then the indices to draw them.

    The top is cut into square chunks, whose index counts come last.
    """
    grid = _F(radius) * (np.arange(n, dtype=_F) / (_F(0.5) * _F(n - 1)) - _F(1))
    tile = _F(radius) * (np.arange(tiles + 1, dtype=_F) / (_F(0.5) * _F(tiles)) - _F(1))
    end = np.full(n, _F(radius))
    sides = (-end, grid), (end, grid), (grid, -end), (grid, end)
    corners = np.meshgrid(grid, grid), *sides, np.meshgrid(tile, tile)
    plan = np.concatenate([np.stack(p, -1).reshape(-1, 2) for p in corners])

    def cells(rows, columns, width):
        return np.add.outer(np.asarray(rows) * width, columns).ravel()

    cuts = [range(a, min(n - 1, a + _CHUNK)) for a in range(0, n - 1, _CHUNK)]
    top = []
    for rows in cuts:
        for columns in cuts:
            b = cells(rows, columns, n)
            a = b + n
            top.append(np.stack([a, b, a + 1, b, b + 1, a + 1], -1).ravel())
    k = np.arange(n - 1)
    quads = []
    for side, (first, step) in enumerate(((0, n), (n - 1, n), (0, 1), (n * (n - 1), 1))):
        low, high = n * (n + side) + k, first + step * k
        turned = low + 1, low, high, high + step
        quads.append(np.stack(turned if side in (0, 3) else (*turned[1::-1], *turned[:1:-1]), -1))
    b = n * (n + 4) + cells(range(tiles), range(tiles), tiles + 1)
    a = b + tiles + 1
    quads.append(np.stack([b, a, a + 1, b + 1], -1))
    counts = [len(t) for t in top]
    return grid.astype(float), plan, np.concatenate([*top, np.concatenate(quads).ravel()]), counts


def _shader():
    program = GL.glCreateProgram()
    for kind, text in ((GL.GL_VERTEX_SHADER, _VERTEX), (GL.GL_FRAGMENT_SHADER, _FRAGMENT)):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, text)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(
                f"Could not compile the depth shader: {GL.glGetShaderInfoLog(shader)}"
            )
        GL.glAttachShader(program, shader)
    GL.glLinkProgram(program)
    if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
        raise RuntimeError(f"Could not link the shaders: {GL.glGetProgramInfoLog(program)}")
    return program


def _store(data):
    """A buffer on the card that never changes."""
    name = GL.glGenBuffers(1)
    GL.glBindBuffer(GL.GL_COPY_WRITE_BUFFER, name)
    GL.glBufferStorage(GL.GL_COPY_WRITE_BUFFER, data.nbytes, data, 0)
    return name


def _mapped(size, target, flags):
    """A buffer that both sides reach while it is in use, and its bytes.

    The driver places it by its first target, and reads from the wrong place are 80 times slower.
    """
    name = GL.glGenBuffers(1)
    GL.glBindBuffer(target, name)
    GL.glBufferStorage(target, size, None, flags)
    start = GL.glMapBufferRange(target, 0, size, flags)
    if not start:
        raise RuntimeError("Could not map a depth buffer")
    return name, np.ctypeslib.as_array((ctypes.c_ubyte * size).from_address(start))


@njit(cache=True, nogil=True)
def metres(depth, near, far):
    """Distance along the axis of an image whose rows run up from the bottom, turned upright."""
    rows, columns = depth.shape
    out = np.empty((rows, columns))
    for i in range(rows):
        for j in range(columns):
            out[i, j] = near * far / (near + depth[rows - 1 - i, j] * (far - near))
    return out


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
    """What one exposure sends to the card and gets back, kept until the next one."""


class Raster:
    """Draws the depth that one eye sees of a model. Each slot holds one exposure in flight.

    The parts, their colours and their sizes are read once, from a scene without loose soil that
    has room for the grains to come.
    """

    def __init__(self, model, scene, width, height):
        self.width, self.height = width, height
        if (GL.glGetIntegerv(GL.GL_MAJOR_VERSION), GL.glGetIntegerv(GL.GL_MINOR_VERSION)) < (4, 5):
            raise RuntimeError("Depth images need OpenGL 4.5")
        eye = mj.mjv_averageCamera(*scene.camera)
        self.lens, self.far = _lens(eye, width, height), _F(eye.frustum_far) * _F(0.7)
        self.edge = np.array([[v / math.hypot(1, v), 1 / math.hypot(1, v)] for v in self.lens[:2]])
        self._list(model, scene)
        self._ground(model, scene)
        self.slots = []
        GL.glUseProgram(_shader())
        GL.glClipControl(GL.GL_LOWER_LEFT, GL.GL_ZERO_TO_ONE)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_GEQUAL)
        GL.glClearDepth(0)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glViewport(0, 0, width, height)

    def _list(self, model, scene):
        """Collect the opaque parts and send the triangles and quads of each shape once."""
        kind, quality = mj.mjtGeom, model.vis.quality
        parts = [
            g
            for g in scene.geoms[: scene.ngeom]
            if g.rgba[3] >= 0.995 and g.type != kind.mjGEOM_HFIELD
        ]
        ball, tube = _round_shapes(quality.numslices, quality.numstacks)
        solids = [
            (kind.mjGEOM_SPHERE, ball),
            (kind.mjGEOM_CYLINDER, tube),
            (kind.mjGEOM_BOX, _box(quality.numquads)),
        ]
        corners, indices, runs, keys = [model.mesh_vert.astype(_F)], [], ([], []), []
        placed, sent = model.nmeshvert, 0
        for shape, faces in solids:
            keys.append((shape, -1))
            for run, face in zip(runs, faces, strict=True):
                face, index = np.unique(
                    np.array(face, _F).reshape(-1, 3), axis=0, return_inverse=True
                )
                run.append((index.size, 0, sent, placed, 0))
                corners.append(face)
                indices.append(index.ravel())
                placed, sent = placed + len(face), sent + index.size
        for part in parts:
            key = part.type, part.dataid
            if key not in keys and (part.type != kind.mjGEOM_MESH or part.dataid % 2):
                raise ValueError(f"Cannot draw the depth of {kind(part.type).name}")
            if key not in keys:
                mesh = part.dataid // 2
                start = model.mesh_faceadr[mesh]
                face = model.mesh_face[start : start + model.mesh_facenum[mesh]].ravel()
                keys.append(key)
                runs[0].append((len(face), 0, sent, model.mesh_vertadr[mesh], 0))
                runs[1].append((0, 0, 0, 0, 0))
                indices.append(face)
                sent += len(face)
        self.runs = np.array(runs[0] + runs[1], _COMMAND).reshape(2, -1)
        self.corners = _store(np.concatenate(corners))
        self.indices = _store(np.concatenate(indices).astype(np.uint32))
        self.sky = np.any(model.tex_type == mj.mjtTexture.mjTEXTURE_SKYBOX)

        room = len(parts) + scene.maxgeom - scene.ngeom
        self.fixed, self.ids = len(parts), np.array([g.objid for g in parts])
        self.shape = np.zeros(room, int)
        self.shape[: self.fixed] = [keys.index((g.type, g.dataid)) for g in parts]
        self.pos, self.size, self.reach = (
            np.zeros((room, 3), _F),
            np.ones((room, 3), _F),
            np.zeros(room),
        )
        self.mat = np.tile(np.eye(3, dtype=_F).ravel(), (room, 1))
        for i, g in enumerate(parts):
            if g.type == kind.mjGEOM_MESH:
                start = model.mesh_vertadr[g.dataid // 2]
                points = model.mesh_vert[start : start + model.mesh_vertnum[g.dataid // 2]]
                self.reach[i] = np.linalg.norm(points, axis=1).max()
            else:
                self.size[i], self.reach[i] = g.size, np.linalg.norm(g.size)
        self.order, self.used = np.zeros(room, int), np.zeros(len(keys), int)

    def _ground(self, model, scene):
        """Send the plan of the soil once. Only its heights change."""
        (soil,) = (g for g in scene.geoms[: scene.ngeom] if g.type == mj.mjtGeom.mjGEOM_HFIELD)
        self.bed, self.soil = soil.objid, soil.dataid
        self.n = int(model.hfield_nrow[self.soil])
        radius, _, _, under = model.hfield_size[self.soil]
        self.under = -_F(under)
        self.grid, plan, indices, counts = _field(self.n, radius, model.vis.quality.numquads)
        side = 4 * (self.n - 1)
        starts = np.cumsum([0, *counts, *[side] * 4])
        counts += [side] * 4 + [len(indices) - starts[-1]]
        self.patches = np.zeros(len(counts), _COMMAND)
        self.patches["count"], self.patches["first"] = counts, starts
        self.patches["instances"][-1] = 1
        self.plan, self.heights = _store(plan), len(plan)
        self.soil_indices = _store(indices.astype(np.uint32))
        self.home = np.zeros((2, 3), _F), np.tile(np.eye(3, dtype=_F).ravel(), (2, 1))
        self.home += (np.array([[1] * 3, [self.far] * 3], _F),)

    def _open(self):
        """Lay out one exposure's matrices, heights and commands in a buffer the card reads."""
        s = _Slot()
        size, shapes, start = _COMMAND.itemsize, len(self.used), 64 * (len(self.shape) + 2)
        commands = start + 4 * self.heights
        end = commands + size * (2 * shapes + 2 + len(self.patches))
        s.buffer, raw = _mapped(end, GL.GL_ARRAY_BUFFER, _STREAM)
        s.place = raw[:start].view(_F).reshape(-1, 4, 4)
        s.up = raw[start:commands].view(_F)
        s.up[self.n**2 :] = self.under
        orders = raw[commands:].view(_COMMAND)
        s.parts = orders[: 2 * shapes].reshape(2, shapes)
        s.patches = orders[2 * shapes + 2 :]
        s.parts[:], s.patches[:] = self.runs, self.patches
        orders[2 * shapes : 2 * shapes + 2] = self.runs[:, 1]
        orders["instances"][2 * shapes : 2 * shapes + 2] = 1
        orders["base"][2 * shapes : 2 * shapes + 2] = 1
        sky, rim = 2 * shapes, 2 * shapes + len(self.patches) - 3
        first = 0, shapes, sky, sky + 1, sky + 2, rim
        s.first = [ctypes.c_void_p(commands + size * k) for k in first]
        s.solid = self._array(s, self.indices, (self.corners, 12, 0), (self.corners, 12, 8))
        s.ground = self._array(s, self.soil_indices, (self.plan, 8, 0), (s.buffer, 4, start))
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
        s.result, raw = _mapped(4 * self.width * self.height, GL.GL_PIXEL_PACK_BUFFER, _RETURN)
        s.depth = raw.view(_F).reshape(self.height, self.width)
        s.shown = np.zeros(len(self.patches) - 1, np.uint32)
        self.slots.append(s)

    def _array(self, slot, indices, across, up):
        """Bind plan, height and matrix of each corner to the shader's inputs."""
        array = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(array)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, indices)
        columns = [(slot.buffer, 64, 16 * c) for c in range(4)]
        for k, (buffer, stride, start) in enumerate((across, up, *columns)):
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer)
            GL.glEnableVertexAttribArray(k)
            GL.glVertexAttribPointer(
                k, (2, 1, 4, 4, 4, 4)[k], GL.GL_FLOAT, False, stride, ctypes.c_void_p(start)
            )
            GL.glVertexAttribDivisor(k, k > 1)
        return array

    def draw(self, slot, eye, model, data, grains, load):
        """Start one exposure and return at once.

        Grains are rows of position and radius. The load is a size, a centre and a rotation.
        """
        while len(self.slots) <= slot:
            self._open()
        s, fixed = self.slots[slot], self.fixed
        view = _look(np.array(eye.pos, _F), np.array(eye.forward, _F), np.array(eye.up, _F))
        at, planes = np.array(eye.pos, float), _planes(view, self.edge)
        start = model.hfield_adr[self.soil]
        heights = model.hfield_data[start : start + self.n**2].reshape(self.n, self.n)
        self.home[0][:] = data.geom_xpos[self.bed], eye.pos
        self.home[1][0] = data.geom_xmat[self.bed]
        size, floor = _F(model.hfield_size[self.soil, 2]), float(data.geom_xpos[self.bed, 2])
        _soil(heights, size, floor, float(self.under), self.grid, at, planes, s.up, s.shown)
        s.patches["instances"][:-1] = s.shown
        self.pos[:fixed], self.mat[:fixed] = data.geom_xpos[self.ids], data.geom_xmat[self.ids]
        count = fixed + len(grains)
        self.mat[fixed:count] = np.eye(3).ravel()
        self.pos[fixed:count], self.size[fixed:count] = grains[:, :3], grains[:, 3:]
        self.reach[fixed:count] = grains[:, 3]
        if load is not None and count < len(self.pos):
            self.size[count], self.pos[count], self.mat[count] = load
            self.reach[count] = max(load[0])
            count += 1
        total = _parts(self.pos[:count], self.reach, self.shape, at, planes, self.order, self.used)
        _place(view, self.lens, np.arange(2), *self.home, s.place)
        _place(view, self.lens, self.order[:total], self.pos, self.mat, self.size, s.place[2:])
        s.parts["instances"] = self.used
        s.parts["base"] = 2 + np.cumsum(self.used) - self.used
        self._send(s)

    def _send(self, s):
        shapes, size = len(self.used), _COMMAND.itemsize
        parts, quads, sky, sky_quads, soil, rim = s.first
        triangle, quad, index = GL.GL_TRIANGLES, GL.GL_QUADS, GL.GL_UNSIGNED_INT
        draw = glMultiDrawElementsIndirect
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, s.target)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glBindBuffer(GL.GL_DRAW_INDIRECT_BUFFER, s.buffer)
        GL.glBindVertexArray(s.solid)
        draw(triangle, index, parts, shapes, size)
        draw(quad, index, quads, shapes, size)
        if self.sky:
            GL.glCullFace(GL.GL_FRONT)
            draw(triangle, index, sky, 1, size)
            draw(quad, index, sky_quads, 1, size)
            GL.glCullFace(GL.GL_BACK)
        GL.glBindVertexArray(s.ground)
        draw(triangle, index, soil, len(self.patches) - 5, size)
        draw(quad, index, rim, 5, size)
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, s.result)
        glReadPixels(
            0, 0, self.width, self.height, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, ctypes.c_void_p(0)
        )
        s.fence = GL.glFenceSync(GL.GL_SYNC_GPU_COMMANDS_COMPLETE, 0)
        GL.glFlush()

    def read(self, slot):
        """Wait for an exposure. Its rows run up from the bottom, until the slot is drawn again."""
        s = self.slots[slot]
        done = GL.glClientWaitSync(s.fence, GL.GL_SYNC_FLUSH_COMMANDS_BIT, 10**10)
        GL.glDeleteSync(s.fence)
        if done not in (GL.GL_ALREADY_SIGNALED, GL.GL_CONDITION_SATISFIED):
            raise RuntimeError("The depth image was not drawn in time")
        return s.depth
