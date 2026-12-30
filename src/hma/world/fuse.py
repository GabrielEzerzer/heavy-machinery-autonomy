"""Join launches that each touch one world into a single kernel with one block of threads a world.

Between two launches the card starts and drains a kernel. A step of the machine has over a hundred,
most over in a microsecond. Here a block of threads a world does the work of them all. Stages that
touch different arrays run side by side, one that needs another's result waits for it. The bodies
are the original ones and still pass everything through memory, so every operation, its order
within a thread and its rounding stay as they were. A tiled kernel wider than a warp waits for
its whole block, so it keeps its own launch unless whole steps are joined. Then it takes every
thread of the block, a condition's body always runs and must leave the worlds alone that it is
not for, and a loop ends in each world by itself. Arrays named as constant are read from the
card's constant memory.
"""

import ast
import textwrap
import threading
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import warp as wp

WARP = 32
_OPTIONS = "fuse_fp", "fast_math"
_trees = {}
_recording = threading.RLock()


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__syncthreads();
#endif
""")
def _wait(): ...


def _tree(owner):
    """The syntax tree of a kernel or function, parsed once."""
    source = owner.adj.source
    if source not in _trees:
        _trees[source] = ast.parse(textwrap.dedent(source)).body[0]
    return _trees[source]


def _scope(function):
    scope = dict(function.__globals__)
    if function.__closure__:
        cells = zip(function.__code__.co_freevars, function.__closure__, strict=True)
        scope.update((name, cell.cell_contents) for name, cell in cells)
    return scope


def _written(owner, func, seen=()):
    """The parameters a body stores into, itself or through the functions it calls."""
    if owner in seen or not getattr(owner, "adj", None):
        return set()
    tree, scope = _tree(owner), _scope(func)
    names = [a.arg for a in tree.args.args]
    alias = {name: name for name in names}

    def base(node):
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        return alias.get(node.id) if isinstance(node, ast.Name) else None

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript):
                    found.add(base(target))
                elif isinstance(target, ast.Name) and isinstance(node, ast.Assign):
                    whole = base(node.value) if isinstance(node.value, ast.Subscript) else None
                    if whole and target.id not in names:
                        alias[target.id] = whole
        elif isinstance(node, ast.Call):
            try:
                callee = eval(compile(ast.Expression(node.func), "<call>", "eval"), scope)
            except (NameError, AttributeError):
                callee = None
            if isinstance(callee, wp.Function) and callee.native_snippet:
                found.update(base(value) for value in node.args)
            elif isinstance(callee, wp.Function) and not callee.is_builtin():
                callee = next(iter(callee.user_overloads.values()), callee)
                inner = _written(callee, callee.func, (*seen, owner))
                order = [a.arg for a in _tree(callee).args.args] if inner else []
                for name, value in [
                    *zip(order, node.args, strict=False),
                    *((k.arg, k.value) for k in node.keywords),
                ]:
                    if name in inner:
                        found.add(base(value))
            elif not isinstance(callee, wp.Function) or callee.key.startswith(("atomic", "tile_s")):
                found.update(base(value) for value in node.args)
    return found - {None}


class _Body(ast.NodeTransformer):
    """Take the thread index as arguments and read constant arrays through a function."""

    def __init__(self, constant):
        self.constant, self.tids = constant, []

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "wp.tid":
            target = node.targets[0]
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            self.tids = [name.id for name in names]
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)

    def visit_Subscript(self, node):
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr == "shape":
            name = getattr(value.value, "id", None)
            if name in self.constant and isinstance(node.slice, ast.Constant):
                return ast.Constant(self.constant[name].shape[node.slice.value])
        node = self.generic_visit(node)
        name = getattr(node.value, "id", None)
        if name in self.constant and isinstance(node.ctx, ast.Load):
            index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if len(index) == self.constant[name].ndim:
                return ast.Call(ast.Name(f"{name}_at", ast.Load()), index, [])
        return node


def _table(array, data, key, module):
    """A function that reads an array the model never changes from the card's constant memory."""
    words = np.ascontiguousarray(data)
    words = np.frombuffer(words.tobytes().ljust(-(-words.nbytes // 4) * 4, b"\0"), np.uint32)
    names = [f"i{k}" for k in range(array.ndim)]
    flat = names[0]
    for name, extent in zip(names[1:], array.shape[1:], strict=True):
        flat = f"({flat}) * {extent} + {name}"
    kind = wp._src.codegen.Var.type_to_ctype(array.dtype)
    values = ", ".join(f"{word}u" for word in words)
    snippet = f"""
#if defined(__CUDA_ARCH__)
static __constant__ unsigned int words[] = {{{values}}};
#else
static const unsigned int words[] = {{{values}}};
#endif
return reinterpret_cast<const {kind}*>(words)[{flat}];
"""
    scope = {}
    source = f"def {key}({', '.join(names)}): ..."
    exec(source, scope)
    source = "@wp.func_native('')\n" + source
    scope[key].__annotations__ = {**dict.fromkeys(names, int), "return": array.dtype}
    return wp.Function(scope[key], key, "", module=module, native_snippet=snippet, source=source)


@dataclass
class _Stage:
    name: str
    size: int
    kind: str
    parts: tuple
    reads: list = field(default_factory=list)
    writes: list = field(default_factory=list)

    def __post_init__(self):
        self.warps = -(-self.size // WARP)

    def after(self, other):
        """Whether this stage has to wait for an earlier one."""
        return any(
            a < d and c < b
            for mine, theirs in ((self.reads, other.writes), (self.writes, other.reads))
            for a, b in mine
            for c, d in theirs
        ) or any(a < d and c < b for a, b in self.writes for c, d in other.writes)


def _arrays(value):
    """The arrays an argument gives a kernel, also those inside a struct."""
    if isinstance(value, wp.array):
        return [value] if value.ptr else []
    if hasattr(value, "_cls"):
        return [a for name in value._cls.vars for a in _arrays(getattr(value, name))]
    return []


def _span(array):
    return array.ptr, array.ptr + array.capacity


def _here(mine, other):
    """Call the first in this thread and the second in any other, which may be working too."""
    thread = threading.get_ident()

    def call(*args, **more):
        return (mine if threading.get_ident() == thread else other)(*args, **more)

    return call


class Fused:
    """Record the launches this thread makes inside the context and run them as one."""

    def __init__(self, count, skip=(), constants=(), warps=1, replace=None, apart=(), whole=False):
        self.count, self.skip, self.warps = count, frozenset(skip), warps
        self.constants, self.replace, self.apart = constants, replace or {}, frozenset(apart)
        self.whole = whole
        self._stages, self._kept, self._options, self._inner = [], [], None, False

    def __enter__(self):
        _recording.acquire()
        self._saved = wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if
        self._memory = wp.array.zero_, wp.array.fill_
        self._record()
        return self

    def __exit__(self, kind, *_):
        try:
            self._restore()
            if kind is None and self._stages:
                self._emit()
        finally:
            self._stages, self._kept = [], []
            _recording.release()

    def _record(self):
        mine = self._launch, self._launch_tiled, self._copy, self._while, self._if
        wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if = (
            _here(*pair) for pair in zip(mine, self._saved, strict=True)
        )
        zero, fill = self._memory
        wp.array.zero_ = _here(lambda array: self._fill(array, None), zero)
        wp.array.fill_ = _here(lambda array, value: self._fill(array, value), fill)

    def _restore(self):
        wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if = self._saved
        wp.array.zero_, wp.array.fill_ = self._memory

    def _launch(self, kernel, dim, inputs=(), outputs=(), block_dim=None, tiled=False, **_):
        name = kernel.func.__qualname__.split(".")[0]
        dim = tuple(dim) if hasattr(dim, "__len__") else (dim,)
        if name in self.skip or 0 in dim:
            return
        args = [*inputs, *outputs]
        same = dim[0] == self.count
        other = self.replace.get(name, lambda _: None)(args) if same else None
        if other == ():
            return
        block = block_dim or 256
        wide = tiled and not other and (block > WARP or len(dim) > 1)
        joined = self.whole and len(dim) == 1 and block <= self.warps * WARP
        if name in self.apart or not same or wide and not joined:
            self._run()
            self._saved[tiled](kernel, dim=dim, inputs=inputs, outputs=outputs, block_dim=block)
            return
        if other:
            (kernel, args), dim, tiled = other, (self.count,), True
        self._kept.append(args)
        if kernel.is_generic:
            kernel = kernel.add_overload(kernel.infer_argument_types(args))
        merged = {**kernel.module.options, **kernel.options}
        options = {k: merged[k] for k in _OPTIONS if merged.get(k) is not None}
        if self._options not in (None, options):
            self._run()
        self._options = options
        written = _written(kernel, kernel.func)
        size = self.warps * WARP if wide else WARP if tiled else _size(dim[1:])
        stage = _Stage(name, size, "call", (kernel, dim[1:], args, tiled))
        for (label, _), value in zip(kernel.adj.arg_types.items(), args, strict=True):
            spans = [_span(array) for array in _arrays(value)]
            (stage.writes if label in written else stage.reads).extend(spans)
        stage.reads += stage.writes
        self._stages.append(stage)

    def _launch_tiled(self, kernel, dim, inputs=(), outputs=(), block_dim=None, **_):
        self._launch(kernel, dim, inputs, outputs, block_dim, tiled=True)

    def _flat(self, array):
        self._kept.append(array)
        if not array.is_contiguous or array.shape[0] != self.count:
            raise ValueError("Expected a contiguous array with one row a world")
        return array.reshape((self.count, array.size // self.count))

    def _copy(self, dest, src, **_):
        if src.size:
            a, b = self._flat(dest), self._flat(src)
            self._stages.append(_Stage("copy", a.shape[1], "copy", (a, b), [_span(b)], [_span(a)]))

    def _fill(self, array, value):
        if array.size and array.shape[0] != self.count:
            stage = _Stage("fill", 1, "fill", (), [], [_span(array)])
            if any(stage.after(other) for other in self._stages):
                self._run()
            self._memory[0](array) if value is None else self._memory[1](array, value)
        elif array.size:
            flat = self._flat(array)
            self._stages.append(
                _Stage("fill", flat.shape[1], "fill", (flat, value), [], [_span(flat)])
            )
        return array

    def _if(self, condition, **branches):
        """Leave a condition and what depends on it as they are, unless whole steps are joined."""
        if self.whole:
            branches["on_true"]()
            return
        self._run()
        self._restore()
        try:
            wp.capture_if(condition, **branches)
        finally:
            self._record()

    def _while(self, condition, while_body, **arguments):
        """Run the first pass with the rest, then leave the number of further ones to the card.

        The engine starts every solve with all sites unsolved, so the first pass always runs.
        """
        while_body(**arguments)
        if self.whole:
            self._loop(partial(while_body, **arguments), arguments["ctx"].done)
            return
        self._run()
        self._restore()
        try:
            wp.capture_while(condition, partial(self._within, while_body), **arguments)
        finally:
            self._record()

    def _loop(self, body, done):
        """Repeat a body in each world until that world is done."""
        before, self._stages, self._inner = self._stages, [], True
        body()
        inside, self._stages, self._inner = self._stages, before, False
        end = _Stage("done", 1, "read", (), [_span(done)])
        first = next(iter(self._groups(inside)))
        if any(end.after(stage) for stage, _, _ in first):
            raise ValueError("Expected a loop that ends no world before its first wait")
        reads = [_span(done), *(x for s in inside for x in s.reads)]
        writes = [x for s in inside for x in s.writes]
        stage = _Stage("loop", self.warps * WARP, "loop", (inside, done), reads, writes)
        self._stages.append(stage)

    def _within(self, body, **arguments):
        """Join the launches of a body that runs inside a condition."""
        shared = self.count, self.skip, self.constants, self.warps, self.replace, self.apart
        with Fused(*shared):
            body(**arguments)

    def _run(self):
        """Launch what is recorded so far as one kernel."""
        if not self._stages:
            return
        if self._inner:
            raise ValueError("Expected a loop whose launches can all be joined")
        self._restore()
        try:
            self._emit()
        finally:
            self._record()
        self._stages, self._options = [], None

    def _groups(self, stages):
        """Split the stages into groups with no order inside, each within the warps of a block."""
        left = list(stages)
        while left:
            group, later, free = [], [], self.warps
            for stage in left:
                held = any(stage.after(other) for other in (*later, *(s for s, _, _ in group)))
                if held or not free:
                    later.append(stage)
                    continue
                warps = min(free, stage.warps)
                group.append((stage, self.warps - free, warps))
                free -= warps
            yield group
            left = later

    def _emit(self):
        module = wp.Module("fused", None)
        names, values, kinds, functions, tables = {}, [], [], {}, {}

        def bind(value, kind):
            if isinstance(value, wp.array):
                key = value.ptr, value.shape, value.strides, value.dtype
            elif isinstance(value, (int, float, bool)):
                key = str(kind), type(value), repr(value)
            else:
                key = id(value)
            if key not in names:
                names[key] = f"a{len(names)}"
                values.append(value)
                kinds.append(kind)
            return names[key]

        def function(kernel, args):
            fixed = {}
            for (label, _), value in zip(kernel.adj.arg_types.items(), args, strict=True):
                if isinstance(value, wp.array) and value.ptr in self.constants and value.size:
                    fixed[label] = value
            key = kernel, tuple((label, a.ptr) for label, a in fixed.items())
            if key in functions:
                return functions[key]
            body = _Body(fixed)
            tree = ast.parse(textwrap.dedent(kernel.adj.source)).body[0]
            tree.decorator_list, tree.returns, tree.args.args, tree.args.defaults = [], None, [], []
            tree.body = [body.visit(node) for node in tree.body]
            used = {n.id for node in tree.body for n in ast.walk(node) if isinstance(n, ast.Name)}
            known = {k: t for k, t in kernel.adj.arg_types.items() if k in used}
            tree.args.args = [ast.arg(name) for name in (*body.tids, *known)]
            source = ast.unparse(ast.fix_missing_locations(tree))
            scope = _scope(kernel.func)
            for label, array in fixed.items():
                if f"{label}_at" in used:
                    where = array.ptr, array.shape
                    if where not in tables:
                        tables[where] = _table(
                            array, self.constants[array.ptr], f"constant_{len(tables)}", module
                        )
                    scope[f"{label}_at"] = tables[where]
            exec(compile(source, "<fused>", "exec"), scope)
            label = f"{kernel.func.__qualname__.split('.')[0].strip('_')}_{len(functions)}"
            made = wp.Function(
                scope[tree.name],
                label,
                "",
                module=module,
                source=source,
                overloaded_annotations={**dict.fromkeys(body.tids, int), **known},
                skip_reverse_codegen=True,
            )
            functions[key] = made, len(body.tids), list(known)
            return functions[key]

        def share(stage, first, warps, call):
            lanes, size = warps * WARP, stage.size
            local = f"lane - {first * WARP}" if first else "lane"
            if size == 1:
                return [f"if lane == {first * WARP}:", "    " + call.replace("$k", "0")]
            if size <= lanes:
                low = f"lane >= {first * WARP} and " if first else ""
                return [
                    f"if {low}lane < {first * WARP + size}:",
                    "    " + call.replace("$k", f"({local})"),
                ]
            each = f"for k in range({local}, {size}, {lanes}):"
            inside = [each, "    " + call.replace("$k", "k")]
            if warps == self.warps:
                return inside
            low, high = first * WARP, (first + warps) * WARP
            return [f"if lane >= {low} and lane < {high}:", *("    " + line for line in inside)]

        def play(stages):
            lines = []
            for group in self._groups(stages):
                for stage, first, warps in group:
                    if stage.kind == "loop":
                        inside, done = stage.parts
                        lines.append(f"while not {bind(done, wp.array(dtype=done.dtype))}[w]:")
                        lines += ["    " + line for line in play(inside)]
                        continue
                    if stage.kind == "call":
                        kernel, dim, args, tiled = stage.parts
                        made, tids, known = function(kernel, args)
                        given = dict(zip(kernel.adj.arg_types, args, strict=True))
                        bound = [bind(given[label], kernel.adj.arg_types[label]) for label in known]
                        size, index = 1, []
                        for extent in reversed(dim):
                            inner = f"$k // {size}" if size > 1 else "$k"
                            whole = extent * size == _size(dim)
                            index.insert(0, inner if whole else f"({inner}) % {extent}")
                            size *= extent
                        if tiled and stage.size > WARP:
                            index = ["w", "lane"][:tids]
                            lines.append(f"{made.key}({', '.join(index + bound)})")
                            continue
                        if tiled:
                            index = ["w", *(["0"] * len(dim)), f"lane - {first * WARP}"][:tids]
                            call = f"{made.key}({', '.join(index + bound)})"
                            low, high = first * WARP, (first + 1) * WARP
                            lines += [f"if lane >= {low} and lane < {high}:", "    " + call]
                            continue
                        call = f"{made.key}({', '.join(['w', *index][:tids] + bound)})"
                    elif stage.kind == "copy":
                        a, b = (bind(x, wp.array2d(dtype=x.dtype)) for x in stage.parts)
                        call = f"{a}[w, $k] = {b}[w, $k]"
                    else:
                        array, value = stage.parts
                        value = array.dtype() if value is None else value
                        name = bind(array, wp.array2d(dtype=array.dtype))
                        call = f"{name}[w, $k] = {bind(value, array.dtype)}"
                    lines += share(stage, first, warps, call)
                lines.append("_wait()")
            return lines

        lines = ["w, lane = wp.tid()", *play(self._stages)]
        body = textwrap.indent("\n".join(lines), "    ")
        source = f"def fused({', '.join(names.values())}):\n{body}"
        scope = {"wp": wp, "_wait": _wait, **{f.key: f for f, _, _ in functions.values()}}
        exec(source, scope)
        scope["fused"].__annotations__ = dict(zip(names.values(), kinds, strict=True))
        unroll = 16 if self.whole else 1
        module.options.update(self._options or {}, enable_backward=False, max_unroll=unroll)
        kernel = wp.Kernel(
            scope["fused"],
            key="fused",
            module=module,
            source=source,
            options={"enable_backward": False, "grid_stride": False},
        )
        wp.launch_tiled(kernel, dim=self.count, inputs=values, block_dim=self.warps * WARP)


def _size(dim):
    size = 1
    for extent in dim:
        size *= extent
    return size
