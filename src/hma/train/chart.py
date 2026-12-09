"""The held-out results chart: one SVG of the baseline's and the trained controller's pass rates
per held-out score table, each with its Wilson 95% interval, drawn with the standard library only
so it can be opened on a projector or shown in docs/results.md."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import NormalDist
from xml.sax.saxutils import escape

from hma.train.task import HELD_OUT_BASE

Z = NormalDist().inv_cdf(0.975)
CONTROLLERS = {"baseline": "Baseline", "policy": "Trained", "calibrated base": "Calibrated base"}
TASK_NAMES = {"prop": "Prop", "turn": "Turn"}
RUNG_NAMES = {"machines": "drawn machines, level ground", "ground": "drawn machines, rough ground",
              "nominal": "standard machine"}
COLOURS = {"baseline": "#f47230", "policy": "#1b64be", "calibrated base": "#1d8a6e"}
INK, SECONDARY, GRID, AXIS, SURFACE = "#191919", "#555555", "#e2e2e2", "#9a9a9a", "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
WIDTH, HEIGHT = 1920, 1080
LEFT, BAR_X, BAR_W = 80, 330, 1360
TOP, ROW_H, LABEL_H, BAR_H, BAR_GAP = 196, 162, 56, 38, 10


def wilson(passed: int, total: int, z: float = Z) -> tuple[float, float]:
    p, n = passed / total, total
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Rate:
    passed: int
    total: int

    @property
    def value(self) -> float:
        return self.passed / self.total

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.passed, self.total)


@dataclass(frozen=True)
class Row:
    task: str
    rung: str
    rates: dict[str, Rate]
    seeds: tuple[int, ...]
    name: str | None = None

    @property
    def label(self) -> str:
        if self.name is not None:
            return self.name
        return f"{TASK_NAMES[self.task]}, {RUNG_NAMES[self.rung]}"


def read_table(path: Path) -> Row:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows, fields = list(reader), set(reader.fieldnames or ())
    if not rows or not {"controller", "rung", "seed", "passed"} <= fields:
        raise ValueError(f"{path} is not a score table written by score")
    if any(int(r["seed"]) < HELD_OUT_BASE for r in rows):
        raise ValueError(f"{path} holds development seeds; only a held-out table "
                         "(score --held-out) is drawn")
    held = {r["controller"] for r in rows}
    if "baseline" not in held or len(held) != 2 or not held <= set(CONTROLLERS):
        raise ValueError(f"{path} must hold the baseline and one trained controller or the "
                         "calibrated base, both")
    shown = ("baseline", (held - {"baseline"}).pop())
    rungs = {r["rung"] for r in rows}
    if len(rungs) != 1 or not rungs <= set(RUNG_NAMES):
        raise ValueError(f"{path} must hold one rung of {sorted(RUNG_NAMES)}, not {sorted(rungs)}")
    if any(r["passed"] not in ("True", "False") for r in rows):
        raise ValueError(f"{path} has a passed value other than True or False")
    seeds = {c: [int(r["seed"]) for r in rows if r["controller"] == c] for c in shown}
    if any(len(set(s)) != len(s) for s in seeds.values()):
        raise ValueError(f"{path} scores a seed twice for one controller")
    if set(seeds["baseline"]) != set(seeds[shown[1]]):
        raise ValueError(f"{path}: the baseline and {shown[1]} rows are not over the same seeds")
    held = tuple(sorted(seeds["baseline"]))
    if held[-1] - held[0] != len(held) - 1:
        raise ValueError(f"{path} does not cover one run of consecutive held-out seeds")
    rates = {c: Rate(sum(r["passed"] == "True" for r in rows if r["controller"] == c),
                     len(seeds[c])) for c in shown}
    return Row("turn" if "heading_error" in fields else "prop", rungs.pop(), rates, held)


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _text(x: float, y: float, body: str, size: int, fill: str = INK, weight: int = 400,
          anchor: str = "start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(body)}</text>')


def _bar(controller: str, rate: Rate, y: float) -> list[str]:
    end = BAR_X + BAR_W * rate.value
    low, high = (BAR_X + BAR_W * v for v in rate.interval)
    mid = y + BAR_H / 2
    radius = min(6.0, end - BAR_X)
    shape = (f"M{BAR_X},{y} H{end - radius:.1f} Q{end:.1f},{y} {end:.1f},{y + radius:.1f} "
             f"V{y + BAR_H - radius:.1f} Q{end:.1f},{y + BAR_H} {end - radius:.1f},{y + BAR_H} "
             f"H{BAR_X} Z")
    name = CONTROLLERS[controller]
    low_value, high_value = rate.interval
    whisker = (f"M{low:.1f},{mid:.1f} H{high:.1f} M{low:.1f},{mid - 10:.1f} V{mid + 10:.1f} "
               f"M{high:.1f},{mid - 10:.1f} V{mid + 10:.1f}")
    return [f"<g><title>{escape(name)}: {rate.passed} of {rate.total} passed, "
            f"{percent(rate.value)} (95% interval {percent(low_value)} to "
            f"{percent(high_value)})</title>",
            _text(BAR_X - 20, mid + 11, name, 34, SECONDARY, anchor="end"),
            f'<path d="{shape}" fill="{COLOURS[controller]}"/>',
            f'<path d="{whisker}" stroke="{SURFACE}" stroke-width="9" fill="none"/>',
            f'<path d="{whisker}" stroke="{INK}" stroke-width="3" fill="none"/>',
            _text(max(end, high) + 16, mid + 13, percent(rate.value), 38, weight=600), "</g>"]


def svg(rows: list[Row]) -> str:
    totals = {rate.total for row in rows for rate in row.rates.values()}
    if len(totals) != 1:
        raise ValueError(f"the tables hold different numbers of seeds ({sorted(totals)}); "
                         "one chart is drawn over one held-out set")
    total = totals.pop()
    if len({row.seeds for row in rows}) != 1:
        raise ValueError("the tables cover different held-out seeds; one chart is drawn over "
                         "one held-out set")
    first, last = rows[0].seeds[0], rows[0].seeds[-1]
    span = (f"Held-out seeds {first:,} to {last:,}, after the first {first - HELD_OUT_BASE:,}."
            if first != HELD_OUT_BASE else "")
    top = TOP + 48 if span else TOP
    bottom = top + ROW_H * len(rows) - 20
    height = max(HEIGHT, bottom + 70)
    title = f"Pass rate over {total} held-out runs"
    caption = ("Each controller scored once on each run. The baseline has no stability aid. "
               "Black lines: 95% interval.")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
             f'width="{WIDTH}" height="{height}" role="img" font-family="{FONT}">',
             f"<title>{escape(title)}</title>",
             f"<desc>{escape(f'{caption} {span}'.rstrip())}</desc>",
             f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
             _text(LEFT, 96, title, 60, weight=700), _text(LEFT, 152, caption, 32, SECONDARY)]
    if span:
        parts.append(_text(LEFT, 200, span, 32, SECONDARY))
    for tick in range(0, 101, 25):
        x = BAR_X + BAR_W * tick / 100
        parts += [f'<line x1="{x:.1f}" y1="{top + ROW_H * k + LABEL_H - 8}" x2="{x:.1f}" '
                  f'y2="{top + ROW_H * k + LABEL_H + 2 * BAR_H + BAR_GAP + 8}" '
                  f'stroke="{AXIS if tick == 0 else GRID}" stroke-width="2"/>'
                  for k in range(len(rows))]
        parts.append(_text(x, bottom + 40, f"{tick}%", 30, SECONDARY, anchor="middle"))
    for k, row in enumerate(rows):
        y = top + ROW_H * k
        parts.append(_text(LEFT, y + 36, row.label, 38, weight=600))
        for j, controller in enumerate(row.rates):
            parts += _bar(controller, row.rates[controller],
                          y + LABEL_H + j * (BAR_H + BAR_GAP))
    return "\n".join(parts + ["</svg>", ""])


def write_chart(tables: list[Path], out: Path, labels: list[str] | None = None) -> list[Row]:
    if labels is not None and len(labels) != len(tables):
        raise ValueError(f"{len(labels)} labels given for {len(tables)} tables; give --label once "
                         "per table, in table order, or not at all")
    rows = [read_table(path) for path in tables]
    if labels is not None:
        rows = [replace(row, name=label) for row, label in zip(rows, labels, strict=True)]
    drawing = svg(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(drawing, encoding="utf-8")
    return rows
