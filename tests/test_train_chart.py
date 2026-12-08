import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from hma.train import chart
from hma.train.__main__ import main
from hma.train.task import DEV_BASE, HELD_OUT_BASE

SVG = "{http://www.w3.org/2000/svg}"
PUBLISHED = Path(__file__).resolve().parents[1] / "docs" / "held-out-results.svg"


def table(path, passes, seeds=None, controllers=("baseline", "policy"), rung="machines",
          turning=False):
    seeds = seeds or {c: [HELD_OUT_BASE + k for k in range(10)] for c in controllers}
    fields = ["controller", "rung", "seed", "passed"] + (["heading_error"] if turning else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for c in controllers:
            for k, seed in enumerate(seeds[c]):
                writer.writerow({"controller": c, "rung": rung, "seed": seed,
                                 "passed": str(k < passes[c]),
                                 **({"heading_error": 0.0} if turning else {})})
    return path


def test_wilson_matches_hand_computed_bounds():
    assert chart.wilson(3, 10) == pytest.approx((0.10779, 0.60322), abs=1e-5)
    assert chart.wilson(0, 10) == pytest.approx((0.0, 0.27753), abs=1e-5)
    assert chart.wilson(10, 10) == pytest.approx((0.72247, 1.0), abs=1e-5)


def test_a_table_gives_each_controller_its_pass_rate_task_and_rung(tmp_path):
    row = chart.read_table(table(tmp_path / "t.csv", {"baseline": 3, "policy": 7},
                                 rung="nominal", turning=True))
    assert (row.task, row.rung, row.label) == ("turn", "nominal", "Turn, standard machine")
    assert row.rates["baseline"] == chart.Rate(3, 10)
    assert row.rates["policy"].value == 0.7
    assert row.rates["policy"].interval == pytest.approx((0.39678, 0.89221), abs=1e-5)
    prop = chart.read_table(table(tmp_path / "p.csv", {"baseline": 1, "policy": 2}, rung="ground"))
    assert prop.label == "Prop, drawn machines, rough ground"


@pytest.mark.parametrize("kwargs, message", [
    ({"seeds": {c: [DEV_BASE + k for k in range(10)] for c in ("baseline", "policy")}},
     "development seeds"),
    ({"controllers": ("baseline",)}, "both"),
    ({"seeds": {"baseline": [HELD_OUT_BASE + k for k in range(10)],
                "policy": [HELD_OUT_BASE + k for k in range(1, 11)]}}, "same seeds"),
    ({"seeds": {"baseline": [HELD_OUT_BASE] * 10,
                "policy": [HELD_OUT_BASE + k for k in range(10)]}}, "twice"),
    ({"seeds": {c: [HELD_OUT_BASE + 2 * k for k in range(10)] for c in ("baseline", "policy")}},
     "consecutive"),
])
def test_tables_that_are_not_one_held_out_comparison_are_refused(tmp_path, kwargs, message):
    path = table(tmp_path / "t.csv", {"baseline": 1, "policy": 1}, **kwargs)
    with pytest.raises(ValueError, match=message):
        chart.read_table(path)
    with pytest.raises(SystemExit, match=message):
        main(["chart", str(path), "--out", str(tmp_path / "chart.svg")])
    assert not (tmp_path / "chart.svg").exists()


def test_the_svg_is_well_formed_and_shows_every_label_and_percentage(tmp_path):
    first = table(tmp_path / "a.csv", {"baseline": 1, "policy": 6})
    second = table(tmp_path / "b.csv", {"baseline": 8, "policy": 4}, rung="nominal",
                   turning=True)
    out = tmp_path / "chart.svg"
    main(["chart", str(first), str(second), "--out", str(out)])
    texts = [t.text for t in ET.parse(out).getroot().iter(f"{SVG}text")]
    for expected in ("Prop, drawn machines, level ground", "Turn, standard machine",
                     "10.0%", "60.0%", "80.0%", "40.0%", "Pass rate over 10 held-out runs"):
        assert expected in texts


def test_labels_replace_the_row_names_and_a_wrong_count_writes_nothing(tmp_path, capsys):
    first = table(tmp_path / "a.csv", {"baseline": 1, "policy": 6})
    second = table(tmp_path / "b.csv", {"baseline": 1, "policy": 4})
    out = tmp_path / "chart.svg"
    with pytest.raises(SystemExit, match="1 labels given for 2 tables"):
        main(["chart", str(first), str(second), "--label", "Prop, after", "--out", str(out)])
    assert not out.exists()
    main(["chart", str(first), str(second), "--label", "Prop, after", "--label", "Prop, before",
          "--out", str(out)])
    texts = [t.text for t in ET.parse(out).getroot().iter(f"{SVG}text")]
    assert "Prop, after" in texts and "Prop, before" in texts
    assert "Prop, drawn machines, level ground" not in texts
    printed = capsys.readouterr().out
    assert "Prop, after: baseline 1 of 10" in printed and "Prop, before: baseline" in printed


def test_a_table_of_the_calibrated_base_draws_it_in_place_of_a_trained_controller(tmp_path, capsys):
    passes = {"baseline": 2, "calibrated base": 9}
    path = table(tmp_path / "c.csv", passes, controllers=tuple(passes), turning=True)
    row = chart.read_table(path)
    assert list(row.rates) == ["baseline", "calibrated base"]
    assert row.rates["calibrated base"] == chart.Rate(9, 10)
    out = tmp_path / "chart.svg"
    main(["chart", str(path), "--out", str(out)])
    texts = [t.text for t in ET.parse(out).getroot().iter(f"{SVG}text")]
    assert "Calibrated base" in texts and "90.0%" in texts and "Trained" not in texts
    printed = capsys.readouterr().out
    assert "calibrated base 9 of 10" in printed and "trained" not in printed
    three = {"baseline": 1, "policy": 2, "calibrated base": 3}
    with pytest.raises(ValueError, match="both"):
        chart.read_table(table(tmp_path / "x.csv", three, controllers=tuple(three)))


def test_tables_over_different_numbers_of_seeds_share_no_chart(tmp_path):
    small = table(tmp_path / "a.csv", {"baseline": 1, "policy": 1},
                  seeds={c: [HELD_OUT_BASE + k for k in range(5)] for c in ("baseline", "policy")})
    large = table(tmp_path / "b.csv", {"baseline": 1, "policy": 1})
    with pytest.raises(SystemExit, match="different numbers"):
        main(["chart", str(small), str(large), "--out", str(tmp_path / "chart.svg")])


def offset(start, size=10):
    return {c: [HELD_OUT_BASE + start + k for k in range(size)] for c in ("baseline", "policy")}


def test_tables_after_the_first_held_out_seeds_name_their_range(tmp_path):
    first = table(tmp_path / "a.csv", {"baseline": 1, "policy": 6}, seeds=offset(500))
    second = table(tmp_path / "b.csv", {"baseline": 8, "policy": 4}, seeds=offset(500),
                   rung="nominal", turning=True)
    out = tmp_path / "chart.svg"
    main(["chart", str(first), str(second), "--out", str(out)])
    root = ET.parse(out).getroot()
    span = "Held-out seeds 20,000,500 to 20,000,509, after the first 500."
    assert span in [t.text for t in root.iter(f"{SVG}text")]
    assert root.find(f"{SVG}desc").text.endswith(span)
    plain = tmp_path / "plain.svg"
    main(["chart", str(table(tmp_path / "c.csv", {"baseline": 1, "policy": 6})), "--out",
          str(plain)])
    assert "Held-out seeds" not in plain.read_text(encoding="utf-8")


def test_the_range_line_moves_the_rows_down_clear_of_it(tmp_path):
    def heights(name, seeds):
        out = tmp_path / f"{name}.svg"
        main(["chart", str(table(tmp_path / f"{name}.csv", {"baseline": 1, "policy": 6},
                                 seeds=seeds)), "--out", str(out)])
        return {t.text: float(t.get("y")) for t in ET.parse(out).getroot().iter(f"{SVG}text")}

    plain, moved = heights("plain", None), heights("moved", offset(500))
    label, axis = "Prop, drawn machines, level ground", "100%"
    span = "Held-out seeds 20,000,500 to 20,000,509, after the first 500."
    assert moved[label] - plain[label] == moved[axis] - plain[axis] == 48
    assert moved[label] - 38 > moved[span] > plain["Each controller scored once on each run. "
                                                   "The baseline has no stability aid. "
                                                   "Black lines: 95% interval."]


def test_tables_over_different_held_out_ranges_share_no_chart(tmp_path):
    early = table(tmp_path / "a.csv", {"baseline": 1, "policy": 1})
    late = table(tmp_path / "b.csv", {"baseline": 1, "policy": 1}, seeds=offset(500))
    with pytest.raises(SystemExit, match="different held-out seeds"):
        main(["chart", str(early), str(late), "--out", str(tmp_path / "chart.svg")])
    assert not (tmp_path / "chart.svg").exists()


def test_tables_from_the_first_held_out_seed_still_draw_the_published_chart(tmp_path):
    root = ET.parse(PUBLISHED).getroot()
    names = {f"{t}, {r}": (task, rung) for task, t in chart.TASK_NAMES.items()
             for rung, r in chart.RUNG_NAMES.items()}
    labels = [t.text for t in root.iter(f"{SVG}text") if t.text in names]
    counts = [tuple(map(int, re.match(r"\w+: (\d+) of (\d+) passed", g.find(f"{SVG}title").text)
                        .groups())) for g in root.iter(f"{SVG}g")]
    tables = []
    for k, label in enumerate(labels):
        (b, total), (p, _) = counts[2 * k], counts[2 * k + 1]
        task, rung = names[label]
        tables.append(table(tmp_path / f"{k}.csv", {"baseline": b, "policy": p},
                            seeds=offset(0, total), rung=rung, turning=task == "turn"))
    out = tmp_path / "chart.svg"
    main(["chart", *map(str, tables), "--out", str(out)])
    assert len(tables) == 5
    assert out.read_text(encoding="utf-8") == PUBLISHED.read_text(encoding="utf-8")
