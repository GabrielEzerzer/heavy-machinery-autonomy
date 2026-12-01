import csv
import xml.etree.ElementTree as ET

import pytest

from hma.train import chart
from hma.train.__main__ import main
from hma.train.task import DEV_BASE, HELD_OUT_BASE

SVG = "{http://www.w3.org/2000/svg}"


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
                     "10.0%", "60.0%", "80.0%", "40.0%", "Pass rate on 10 held-out machines"):
        assert expected in texts


def test_tables_over_different_numbers_of_seeds_share_no_chart(tmp_path):
    small = table(tmp_path / "a.csv", {"baseline": 1, "policy": 1},
                  seeds={c: [HELD_OUT_BASE + k for k in range(5)] for c in ("baseline", "policy")})
    large = table(tmp_path / "b.csv", {"baseline": 1, "policy": 1})
    with pytest.raises(SystemExit, match="different numbers"):
        main(["chart", str(small), str(large), "--out", str(tmp_path / "chart.svg")])
