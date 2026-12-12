"""Draw docs/img/results.svg from the saved analysis output of the final run.

Reads eval/results/analysis_output.txt and nothing else, so every
number in the figure is a number in that file. Standard library only. The output is the same
bytes on every run and every operating system: fixed number formatting, a fixed element
order, LF line endings, no timestamps.

    python docs/img/make_results_figure.py           # write docs/img/results.svg
    python docs/img/make_results_figure.py --check   # exit 1 if the committed SVG is stale
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_REL = "eval/results/analysis_output.txt"
SOURCE = ROOT / SOURCE_REL
OUT = ROOT / "docs" / "img" / "results.svg"

# Section headers, matched as whole lines.
H_SOLVED = "solved per rung"
H_PAIRED = "paired (only first, only second, exact two-sided McNemar p)"
H_VERDICT = "P(solved | verdict)"

RE_SOLVED = re.compile(r"^  (b[0-3]) (\d+) / (\d+)$")
RE_PAIRED = re.compile(r"^  (b[0-3]) vs (b[0-3]) \((\d+), (\d+), ([0-9]+(?:\.[0-9]+)?)\)$")
RE_VERDICT = re.compile(r"^  (b[0-3]) \{(.*)\}$")
RE_VERDICT_ITEM = re.compile(r"'([a-z]+)': '(\d+)/(\d+)'")

# Fixed orders, never taken from the file.
CONFIG_ORDER = ("b0", "b2", "b3")
REQUIRED_CONFIGS = ("b0", "b2", "b3")
VERDICT_ORDER = ("shipped", "unverified", "reject")

CONFIG_NAME = {"b0": "B0", "b2": "B2", "b3": "B3"}
CONFIG_DESC = {
    "b0": "one model call",
    "b2": "five nodes, no loops",
    "b3": "Ostracon, both loops",
}
VERDICT_NAME = {"shipped": "shipped", "unverified": "unverified", "reject": "rejected"}

# Colours: each has at least 4.5:1 contrast on white.
INK = "#1F2328"
MUTED = "#57606A"
GRID = "#D0D7DE"
BAR = "#4D5B6A"
VERDICT_COLOUR = {"shipped": "#2E6DA4", "unverified": "#9A6A00", "reject": "#B0413E"}


class FigureDataError(ValueError):
    """The analysis output does not have the shape the figure expects."""


@dataclass(frozen=True)
class Paired:
    first: str
    second: str
    only_first: int
    only_second: int
    p: str  # kept as the exact text saved in the file


@dataclass(frozen=True)
class Results:
    total: int
    solved: dict[str, int]
    verdict: dict[str, dict[str, tuple[int, int]]]
    paired: tuple[Paired, ...]


def _section(lines: list[str], header: str) -> list[str]:
    """Return the indented lines that follow an exact header line."""
    hits = [i for i, line in enumerate(lines) if line == header]
    if len(hits) != 1:
        raise FigureDataError(f"expected exactly one line {header!r}, found {len(hits)}")
    body = []
    for line in lines[hits[0] + 1 :]:
        if not line.startswith("  "):
            break
        body.append(line)
    if not body:
        raise FigureDataError(f"section {header!r} has no lines")
    return body


def _match_all(body: list[str], pattern: re.Pattern[str], header: str) -> list[re.Match[str]]:
    out = []
    for line in body:
        m = pattern.match(line)
        if m is None:
            raise FigureDataError(f"unexpected line in section {header!r}: {line!r}")
        out.append(m)
    return out


def parse(text: str) -> Results:
    """Parse the saved analysis output. Raise FigureDataError on anything unexpected."""
    lines = [line.rstrip("\r") for line in text.splitlines()]

    solved: dict[str, int] = {}
    totals: set[int] = set()
    for m in _match_all(_section(lines, H_SOLVED), RE_SOLVED, H_SOLVED):
        cfg = m.group(1)
        if cfg in solved:
            raise FigureDataError(f"{cfg} listed twice under {H_SOLVED!r}")
        solved[cfg] = int(m.group(2))
        totals.add(int(m.group(3)))
    missing = [c for c in REQUIRED_CONFIGS if c not in solved]
    if missing:
        raise FigureDataError(f"missing configurations under {H_SOLVED!r}: {missing}")
    if len(totals) != 1:
        raise FigureDataError(f"configurations have different task counts: {sorted(totals)}")
    total = totals.pop()
    for cfg, n in solved.items():
        if not 0 <= n <= total:
            raise FigureDataError(f"{cfg} solved {n} of {total}")

    paired = []
    for m in _match_all(_section(lines, H_PAIRED), RE_PAIRED, H_PAIRED):
        paired.append(Paired(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)))

    verdict: dict[str, dict[str, tuple[int, int]]] = {}
    for m in _match_all(_section(lines, H_VERDICT), RE_VERDICT, H_VERDICT):
        cfg, inner = m.group(1), m.group(2)
        items = RE_VERDICT_ITEM.findall(inner)
        rebuilt = ", ".join(f"'{k}': '{a}/{b}'" for k, a, b in items)
        if not items or rebuilt != inner:
            raise FigureDataError(f"cannot read verdict counts for {cfg}: {inner!r}")
        counts: dict[str, tuple[int, int]] = {}
        for key, a, b in items:
            if key not in VERDICT_ORDER:
                raise FigureDataError(f"unknown verdict {key!r} for {cfg}")
            n, d = int(a), int(b)
            if d <= 0 or not 0 <= n <= d:
                raise FigureDataError(f"bad count {n}/{d} for {cfg} {key}")
            counts[key] = (n, d)
        if cfg not in solved:
            raise FigureDataError(f"{cfg} has verdicts but no solved count")
        if sum(n for n, _ in counts.values()) != solved[cfg]:
            raise FigureDataError(f"{cfg}: solved by verdict does not add up to {solved[cfg]}")
        if sum(d for _, d in counts.values()) != total:
            raise FigureDataError(f"{cfg}: runs by verdict do not add up to {total}")
        verdict[cfg] = counts
    missing = [c for c in solved if c not in verdict]
    if missing:
        raise FigureDataError(f"missing configurations under {H_VERDICT!r}: {missing}")

    return Results(total=total, solved=solved, verdict=verdict, paired=tuple(paired))


# ---------------------------------------------------------------- drawing

W, H = 1040, 520
TOP, BASE = 110.0, 350.0  # plot area, top and baseline, in both panels
PLOT_H = BASE - TOP
FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""


def _f(x: float) -> str:
    return f"{x:.1f}"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _text(
    x: float,
    y: float,
    s: str,
    size: int = 13,
    fill: str = INK,
    anchor: str = "middle",
    weight: str = "normal",
) -> str:
    w = "" if weight == "normal" else f' font-weight="{weight}"'
    return (
        f'<text x="{_f(x)}" y="{_f(y)}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}"{w}>{_esc(s)}</text>'
    )


def _rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" fill="{fill}"/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str) -> str:
    return (
        f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" '
        f'stroke="{stroke}" stroke-width="1"/>'
    )


def _grid(x0: float, x1: float, ticks: list[tuple[float, str]]) -> list[str]:
    out = []
    for frac, label in ticks:
        y = BASE - frac * PLOT_H
        out.append(_line(x0, y, x1, y, INK if frac == 0 else GRID))
        out.append(_text(x0 - 8, y + 4, label, size=12, fill=MUTED, anchor="end"))
    return out


def render(r: Results) -> str:
    configs = [c for c in CONFIG_ORDER if c in r.solved]
    p = {(x.first, x.second): x for x in r.paired}
    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc" {FONT}>',
        '<title id="title">Ostracon final run: tasks solved, and solved rate by the run'
        "'s own verdict</title>",
        '<desc id="desc">'
        + _esc("; ".join(f"{CONFIG_NAME[c]} solved {r.solved[c]} of {r.total}" for c in configs))
        + ". "
        + _esc(
            "; ".join(
                f"{CONFIG_NAME[c]} {VERDICT_NAME[v]} {n} of {d} solved"
                for c in configs
                for v in VERDICT_ORDER
                if v in r.verdict[c]
                for n, d in [r.verdict[c][v]]
            )
        )
        + ".</desc>",
        _rect(0, 0, W, H, "#FFFFFF"),
        _text(
            30,
            36,
            f"Final run on the fresh {r.total}-task held-out set",
            size=17,
            anchor="start",
            weight="bold",
        ),
        _text(
            30,
            58,
            "Solved means every sealed reference test passes. "
            "The verdict is the run's own label at the B2 and B3 gate.",
            size=13,
            fill=MUTED,
            anchor="start",
        ),
    ]

    # Left panel: solved of total per configuration.
    lx0, lx1 = 80.0, 460.0
    els.append(
        _text(lx0, 92, f"Tasks solved, of {r.total}", size=14, anchor="start", weight="bold")
    )
    if r.total % 4 == 0:
        left_ticks = [(k / 4, str(k * r.total // 4)) for k in range(5)]
    else:
        left_ticks = [(0.0, "0"), (1.0, str(r.total))]
    els += _grid(lx0, lx1, left_ticks)
    bw = 64.0
    step = (lx1 - lx0) / len(configs)
    for i, c in enumerate(configs):
        cx = lx0 + step * (i + 0.5)
        n = r.solved[c]
        h = PLOT_H * n / r.total
        if h > 0:
            els.append(_rect(cx - bw / 2, BASE - h, bw, h, BAR))
        els.append(_text(cx, BASE - h - 7, f"{n} of {r.total}", size=13, weight="bold"))
        els.append(_text(cx, BASE + 20, CONFIG_NAME[c], size=13, weight="bold"))
        els.append(_text(cx, BASE + 37, CONFIG_DESC[c], size=11, fill=MUTED))

    # Right panel: share solved, grouped by configuration, one bar per verdict.
    rx0, rx1 = 580.0, 1010.0
    els.append(
        _text(
            rx0,
            92,
            "Share solved, by the run's own verdict",
            size=14,
            anchor="start",
            weight="bold",
        )
    )
    els += _grid(rx0, rx1, [(0.0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")])
    vbw, vgap = 48.0, 10.0
    groups = [[v for v in VERDICT_ORDER if v in r.verdict[c]] for c in configs]
    widths = [len(g) * vbw + (len(g) - 1) * vgap for g in groups]
    gap = (rx1 - rx0 - sum(widths)) / (len(groups) + 1)
    x = rx0 + gap
    for c, g, gw in zip(configs, groups, widths, strict=True):
        for j, v in enumerate(g):
            n, d = r.verdict[c][v]
            bx = x + j * (vbw + vgap)
            h = PLOT_H * n / d
            if h > 0:
                els.append(_rect(bx, BASE - h, vbw, h, VERDICT_COLOUR[v]))
            els.append(_text(bx + vbw / 2, BASE - h - 7, f"{n} of {d}", size=12))
            els.append(
                _text(bx + vbw / 2, BASE + 16, VERDICT_NAME[v], size=11, fill=VERDICT_COLOUR[v])
            )
        els.append(_text(x + gw / 2, BASE + 36, CONFIG_NAME[c], size=13, weight="bold"))
        els.append(_text(x + gw / 2, BASE + 53, CONFIG_DESC[c], size=11, fill=MUTED))
        x += gw + gap

    # Caption: the saved McNemar p-values, as saved.
    def pv(a: str, b: str) -> str:
        if (a, b) not in p:
            raise FigureDataError(f"no paired result for {a} vs {b}")
        return f"{CONFIG_NAME[a]} vs {CONFIG_NAME[b]}, p = {p[(a, b)].p}"

    cap_y = 440.0
    els.append(
        _text(
            30,
            cap_y,
            "Exact two-sided McNemar p, paired by task: "
            + pv("b3", "b2")
            + " (the planned primary comparison); "
            + pv("b3", "b0")
            + "; "
            + pv("b2", "b0")
            + ".",
            size=12,
            anchor="start",
        )
    )
    els.append(
        _text(
            30,
            cap_y + 20,
            "B0 has no gate: every B0 run is labelled shipped, so its right-hand bar is its "
            "overall solved rate.",
            size=12,
            fill=MUTED,
            anchor="start",
        )
    )
    els.append(
        _text(
            30,
            cap_y + 40,
            "One run per configuration. Labels give solved of runs; no intervals are drawn.",
            size=12,
            fill=MUTED,
            anchor="start",
        )
    )
    els.append(
        _text(
            30,
            cap_y + 60,
            f"Source: {SOURCE_REL}, drawn by docs/img/make_results_figure.py.",
            size=12,
            fill=MUTED,
            anchor="start",
        )
    )
    els.append("</svg>")
    return "\n".join(els) + "\n"


def build(source: Path = SOURCE) -> bytes:
    text = source.read_text(encoding="utf-8")
    return render(parse(text)).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check", action="store_true", help="exit 1 if the SVG on disk differs from a fresh build"
    )
    ap.add_argument("--source", type=Path, default=SOURCE, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=OUT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    data = build(args.source)
    if args.check:
        if not args.out.is_file() or args.out.read_bytes() != data:
            print(
                f"{args.out} is stale: run python docs/img/make_results_figure.py", file=sys.stderr
            )
            return 1
        print(f"{args.out} is up to date")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
