"""Join launches that each touch one world into a single kernel with one block of threads a world.

Between two launches the card starts and drains a kernel. A step of the machine has over a hundred,
most over in a microsecond. Here a block of threads a world does the work of them all. Stages that
touch different arrays run side by side, one that needs another's result waits for it. The bodies
are the original ones and still pass everything through memory, so every operation, its order
within a thread and its rounding stay as they were. A tiled kernel wider than a warp waits for
its whole block, so it keeps its own launch. Arrays named as constant are read from the
card's constant memory.

Given a second stream, what neither feeds the launches kept apart nor waits for them runs on that
stream beside them. What each launch reads and writes decides this, so every one still sees the
memory it would have seen in a row. Several steps recorded together are cut after every solve, so
that the end of one step can also run beside the soil of the next.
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
_trees, _stores = {}, {}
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
    if not seen and owner in _stores:
        return _stores[owner]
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
                if isinstance(target, (ast.Subscript, ast.Attribute)):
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
            elif isinstance(callee, type):
                continue
            elif not isinstance(callee, wp.Function) or callee.key.startswith(("atomic", "tile_s")):
                found.update(base(value) for value in node.args)
    if not seen:
        _stores[owner] = found - {None}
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
    options: dict = None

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
    """Record the launches this thread makes inside the context and run them as few."""

    def __init__(self, count, skip=(), constants=(), warps=1, replace=None, apart=(), beside=None):
        self.count, self.skip, self.warps = count, frozenset(skip), warps
        self.constants, self.replace, self.apart = constants, replace or {}, frozenset(apart)
        self.beside = beside
        self._nodes, self._kept, self._plain, self._made = [], [], False, {}

    def __enter__(self):
        _recording.acquire()
        self._saved = wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if
        self._memory = wp.array.zero_, wp.array.fill_
        mine = self._launch, self._launch_tiled, self._copy, self._while, self._if
        wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if = (
            _here(*pair) for pair in zip(mine, self._saved, strict=True)
        )
        zero, fill = self._memory
        wp.array.zero_ = _here(lambda array: self._fill(array, None), zero)
        wp.array.fill_ = _here(lambda array, value: self._fill(array, value), fill)
        return self

    def __exit__(self, kind, *_):
        try:
            wp.launch, wp.launch_tiled, wp.copy, wp.capture_while, wp.capture_if = self._saved
            wp.array.zero_, wp.array.fill_ = self._memory
            if kind is None:
                for nodes in self._spans():
                    self._play(nodes, self._aside(nodes))
        finally:
            self._nodes, self._kept = [], []
            _recording.release()

    def _own(self, name, run, reads=(), writes=()):
        """Record something that keeps its own launch."""
        self._nodes.append(_Stage(name, 1, "own", (run,), [*reads, *writes], list(writes)))

    def _launch(self, kernel, dim, inputs=(), outputs=(), block_dim=None, tiled=False, **_):
        name = kernel.func.__qualname__.split(".")[0]
        dim = tuple(dim) if hasattr(dim, "__len__") else (dim,)
        if 0 in dim or (name in self.skip and not self._plain):
            return
        args = [*inputs, *outputs]
        same = dim[0] == self.count
        change = self.replace.get(name) if same and not self._plain else None
        other = change(args) if change else None
        if other == ():
            return
        block = block_dim or 256
        wide = tiled and not other and (block > WARP or len(dim) > 1)
        apart = self._plain or name in self.apart or not same or wide
        if other:
            (kernel, args), dim, tiled = other, (self.count,), True
        self._kept.append(args)
        if kernel.is_generic:
            kernel = kernel.add_overload(kernel.infer_argument_types(args))
        written = _written(kernel, kernel.func)
        reads, writes = [], []
        for (label, _), value in zip(kernel.adj.arg_types.items(), args, strict=True):
            spans = [_span(array) for array in _arrays(value)]
            (writes if label in written else reads).extend(spans)
        if apart:
            run = partial(self._saved[tiled], kernel, dim=dim, inputs=args, block_dim=block)
            self._own(name, run, reads, writes)
            return
        merged = {**kernel.module.options, **kernel.options}
        options = {k: merged[k] for k in _OPTIONS if merged.get(k) is not None}
        size = WARP if tiled else _size(dim[1:])
        parts = kernel, dim[1:], args, tiled
        self._nodes.append(_Stage(name, size, "call", parts, [*reads, *writes], writes, options))

    def _launch_tiled(self, kernel, dim, inputs=(), outputs=(), block_dim=None, **_):
        self._launch(kernel, dim, inputs, outputs, block_dim, tiled=True)

    def _flat(self, array):
        self._kept.append(array)
        if not array.is_contiguous or array.shape[0] != self.count:
            raise ValueError("Expected a contiguous array with one row a world")
        return array.reshape((self.count, array.size // self.count))

    def _copy(self, dest, src, **_):
        if src.size and self._plain:
            self._own("copy", partial(self._saved[2], dest, src), [_span(src)], [_span(dest)])
        elif src.size:
            a, b = self._flat(dest), self._flat(src)
            self._nodes.append(_Stage("copy", a.shape[1], "copy", (a, b), [_span(b)], [_span(a)]))

    def _fill(self, array, value):
        if array.size and (self._plain or array.shape[0] != self.count):
            memory = self._memory[value is not None]
            run = partial(memory, array, *(() if value is None else (value,)))
            self._own("fill", run, (), [_span(array)])
        elif array.size:
            flat = self._flat(array)
            self._nodes.append(
                _Stage("fill", flat.shape[1], "fill", (flat, value), [], [_span(flat)])
            )
        return array

    def _body(self, body, plain, **arguments):
        """Record what a body launches without running it."""
        outer = self._nodes, self._plain
        self._nodes, self._plain = [], self._plain or plain
        try:
            body(**arguments)
            return self._nodes
        finally:
            self._nodes, self._plain = outer

    def _inside(self, name, call, condition, bodies):
        """Record a condition and its bodies as one."""
        nodes = [node for body in bodies.values() for node in body]
        reads = [_span(condition), *(span for node in nodes for span in node.reads)]
        writes = [span for node in nodes for span in node.writes]
        play = {key: partial(self._play, body) for key, body in bodies.items()}
        self._own(name, partial(call, condition, **play), reads, writes)

    def _if(self, condition, on_true=None, on_false=None, **arguments):
        """Leave a condition and what depends on it as they are."""
        branches = {"on_true": on_true, "on_false": on_false}
        bodies = {k: self._body(v, True, **arguments) for k, v in branches.items() if v}
        self._inside("branch", self._saved[4], condition, bodies)

    def _while(self, condition, while_body, **arguments):
        """Run the first pass with the rest, then leave the number of further ones to the card.

        The engine starts every solve with all sites unsolved, so the first pass always runs.
        """
        if not self._plain:
            while_body(**arguments)
        body = self._body(while_body, False, **arguments)
        self._inside("loop", self._saved[3], condition, {"while_body": body})

    def _spans(self):
        """Cut what is recorded after every solve, as each one waits for all that came before."""
        if self.beside is None:
            return [self._nodes]
        cuts = [k + 1 for k, node in enumerate(self._nodes) if node.name == "loop"]
        edges = zip([0, *cuts], [*cuts, len(self._nodes)], strict=True)
        return [self._nodes[a:b] for a, b in edges if a < b]

    def _aside(self, nodes):
        """The stages that neither feed the launches kept apart nor wait for them."""
        own = [node.kind == "own" for node in nodes]
        if self.beside is None or not any(own):
            return []
        kinds = [node.name if a else None for a, node in zip(own, nodes, strict=True)]
        feeds = [kind not in (None, "loop") for kind in kinds]
        waits = [kind not in (None, "loop", "fill") for kind in kinds]
        for k, node in enumerate(nodes):
            waits[k] |= any(waits[j] and node.after(nodes[j]) for j in range(k))
        for k in reversed(range(len(nodes))):
            later = range(k + 1, len(nodes))
            feeds[k] |= any(feeds[j] and nodes[j].after(nodes[k]) for j in later)
        chosen = [not (a or b or c) for a, b, c in zip(feeds, waits, own, strict=True)]
        return [node for node, aside in zip(nodes, chosen, strict=True) if aside]

    def _play(self, nodes, aside=()):
        """Launch what is recorded in order, joined where it can be, with some on the side."""
        side = {id(node) for node in aside}
        late, early = set(side), []
        for k, node in enumerate(nodes):
            if id(node) not in side and any(
                id(other) in late and node.after(other) for other in nodes[:k]
            ):
                late.add(id(node))
        for k, node in enumerate(nodes):
            if id(node) in side:
                early += [o for o in nodes[:k] if id(o) not in side and node.after(o)]
        early = {id(node) for node in early}
        if early & late:
            return self._play(nodes)
        main, pending = wp.get_stream(), []
        held, apart = list(aside), bool(aside)

        def emit(stages):
            self._emit(stages)
            early.difference_update(id(stage) for stage in stages)

        def branch():
            if held and not early:
                self.beside.wait_event(main.record_event())
                self._emit(held, self.beside)
                held.clear()

        def meet():
            nonlocal apart
            branch()
            if apart:
                main.wait_event(self.beside.record_event())
            apart = False

        def run():
            stages = list(pending)
            pending.clear()
            if apart and any(id(stage) in late for stage in stages):
                if early:
                    emit([stage for stage in stages if id(stage) not in late])
                    stages = [stage for stage in stages if id(stage) in late]
                meet()
            emit(stages)
            branch()

        for node in nodes:
            if id(node) in side:
                continue
            if node.kind != "own":
                pending.append(node)
                continue
            if node.name != "fill" or any(node.after(other) for other in pending):
                run()
            if apart and id(node) in late:
                meet()
            node.parts[0]()
            early.discard(id(node))
        run()
        meet()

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

    def _emit(self, stages, stream=None):
        """Launch stages that no launch of its own parts as one kernel for each set of options."""
        batch, options = [], None
        for stage in stages:
            if stage.options is not None:
                if options not in (None, stage.options):
                    self._join(batch, options, stream)
                    batch = []
                options = stage.options
            batch.append(stage)
        if batch:
            self._join(batch, options, stream)

    def _join(self, stages, options, stream):
        module = wp.Module("fused", None)
        names, values, kinds, functions, tables = {}, [], [], {}, {}
        lines = ["w, lane = wp.tid()"]

        def bind(value, kind):
            if isinstance(value, wp.array):
                key = value.ptr, value.shape, value.strides, value.dtype
            elif isinstance(value, (int, float, bool)):
                key = str(kind), type(value), repr(value)
            else:
                key = id(value), str(kind)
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

        for group in self._groups(stages):
            for stage, first, warps in group:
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
        body = textwrap.indent("\n".join(lines), "    ")
        source = f"def fused({', '.join(names.values())}):\n{body}"
        key = source, tuple(functions), str(options)
        if key not in self._made:
            self._made[key] = self._build(module, source, functions, names, kinds, options)
        wp.launch_tiled(
            self._made[key],
            dim=self.count,
            inputs=values,
            block_dim=self.warps * WARP,
            stream=stream,
        )

    @staticmethod
    def _build(module, source, functions, names, kinds, options):
        scope = {"wp": wp, "_wait": _wait, **{f.key: f for f, _, _ in functions.values()}}
        exec(source, scope)
        scope["fused"].__annotations__ = dict(zip(names.values(), kinds, strict=True))
        module.options.update(options or {}, enable_backward=False, max_unroll=1)
        return wp.Kernel(
            scope["fused"],
            key="fused",
            module=module,
            source=source,
            options={"enable_backward": False, "grid_stride": False},
        )


def _size(dim):
    size = 1
    for extent in dim:
        size *= extent
    return size
