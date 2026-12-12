"""The results figure is drawn only from the saved analysis output, and is reproducible."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "docs" / "img" / "make_results_figure.py"
SOURCE = ROOT / "eval" / "results" / "analysis_output.txt"
SVG = ROOT / "docs" / "img" / "results.svg"


def _load():
    spec = importlib.util.spec_from_file_location("make_results_figure", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up here
    spec.loader.exec_module(mod)
    return mod


fig = _load()


def _source_text() -> str:
    return SOURCE.read_text(encoding="utf-8")


def test_saved_lines_are_the_ones_the_figure_draws():
    # Literal lines read from analysis_output.txt (the file is CRLF; compare without the CR).
    lines = [line.rstrip("\r") for line in _source_text().splitlines()]
    for expected in (
        "  b0 17 / 48",
        "  b2 12 / 48",
        "  b3 13 / 48",
        "  b3 vs b2 (1, 0, 1.0)",
        "  b3 vs b0 (2, 6, 0.2890625)",
        "  b2 vs b0 (1, 6, 0.125)",
        "  b0 {'shipped': '17/48'}",
        "  b2 {'reject': '0/15', 'shipped': '4/17', 'unverified': '8/16'}",
        "  b3 {'reject': '0/13', 'shipped': '6/21', 'unverified': '7/14'}",
    ):
        assert expected in lines


def test_parse_gives_the_saved_numbers():
    r = fig.parse(_source_text())
    assert r.total == 48
    assert r.solved == {"b0": 17, "b2": 12, "b3": 13}
    assert r.verdict == {
        "b0": {"shipped": (17, 48)},
        "b2": {"reject": (0, 15), "shipped": (4, 17), "unverified": (8, 16)},
        "b3": {"reject": (0, 13), "shipped": (6, 21), "unverified": (7, 14)},
    }
    assert [(p.first, p.second, p.only_first, p.only_second, p.p) for p in r.paired] == [
        ("b3", "b2", 1, 0, "1.0"),
        ("b3", "b0", 2, 6, "0.2890625"),
        ("b2", "b0", 1, 6, "0.125"),
    ]


def test_svg_carries_the_saved_labels_and_nothing_else_drifts():
    svg = SVG.read_text(encoding="utf-8")
    for label in (
        "17 of 48",
        "12 of 48",
        "13 of 48",
        "4 of 17",
        "8 of 16",
        "0 of 15",
        "6 of 21",
        "7 of 14",
        "0 of 13",
        "p = 1.0",
        "p = 0.2890625",
        "p = 0.125",
        "B0 has no gate",  # b0's only verdict is 'shipped' (analysis_output.txt lines 15, 19)
    ):
        assert label in svg


def test_regenerating_gives_identical_bytes():
    data = SVG.read_bytes()
    assert fig.build(SOURCE) == data
    assert fig.build(SOURCE) == fig.build(SOURCE)
    assert b"\r" not in data
    assert data.endswith(b"</svg>\n") and not data.endswith(b"\n\n")
    assert fig.main(["--check"]) == 0


def test_check_fails_on_a_stale_file(tmp_path):
    stale = tmp_path / "results.svg"
    stale.write_bytes(SVG.read_bytes().replace(b"17 of 48", b"18 of 48"))
    assert fig.main(["--check", "--out", str(stale)]) == 1
    assert fig.main(["--check", "--out", str(tmp_path / "missing.svg")]) == 1


def test_lf_and_crlf_input_parse_the_same():
    text = _source_text()
    assert fig.parse(text.replace("\r\n", "\n")) == fig.parse(
        text.replace("\r\n", "\n").replace("\n", "\r\n")
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("  b2 12 / 48", "  b2 twelve / 48"),  # unreadable count
        ("  b2 12 / 48", "  b2 11 / 48"),  # verdicts no longer add up
        ("  b3 13 / 48", "  b3 13 / 47"),  # task counts differ
        ("solved per rung", "solved per config"),  # header missing
        ("'unverified': '8/16'", "'unsure': '8/16'"),  # unknown verdict
        ("'shipped': '6/21'", "'shipped': '6 of 21'"),  # malformed item
        ("  b3 vs b2 (1, 0, 1.0)", "  b3 vs b2 (1, 0)"),  # malformed McNemar line
    ],
)
def test_bad_input_raises_instead_of_drawing(old, new):
    text = _source_text()
    assert old in text
    with pytest.raises(fig.FigureDataError):
        fig.parse(text.replace(old, new, 1))
