"""Reproduce the opening example from the measured FP32 products alone."""
import argparse
import hashlib
from pathlib import Path
import struct
import sys

DATA = Path(__file__).resolve().parents[1] / "data/b14u639.f32"
SHA256 = "7706c08c53734729b1ec5fcc32680ad92bf455dd0a9b4201980e68d20538d6cd"


def load(path):
    if not path.is_file():
        sys.exit(f"Missing input: {path}")
    raw = path.read_bytes()
    if len(raw) != 20160 or hashlib.sha256(raw).hexdigest() != SHA256:
        sys.exit("B14U639 input failed its length or SHA-256 check.")
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available() and sys.byteorder == "little":
        print("Using CUDA", file=sys.stderr)
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).cuda().view(21, 240)
    return list(struct.iter_unpack("<240f", raw))


def measure(rows):
    # As in under17.py, ties share a rank. The first maximum wins.
    result = []
    for step, row in enumerate(rows, 40):
        magnitudes = [abs(v) for v in row]
        rank = 1 + sum(v > magnitudes[29] for v in magnitudes)
        winner = max(range(240), key=magnitudes.__getitem__)
        changed = step > 40 and rows[step - 41][29] * row[29] < 0
        result.append((step, float(row[29]), int(rank), winner, bool(changed)))
    return result


def figure(trace, path):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 470" width="760" height="470">',
           '<title>B14U639, site 29, updates 40 to 60</title>',
           '<rect width="760" height="470" fill="#fffdf8"/>',
           '<g font-family="system-ui,sans-serif" font-size="13" fill="#212e38">']
    def text(x, y, label, align="start", size=13):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}">{label}</text>')
    def line(x1, y1, x2, y2, color="#deded8"):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}"/>')

    text(74, 32, "B14U639   /   Site 29", size=21)
    text(714, 31, "240 fixed positions", "end")
    for i, row in enumerate(trace):
        if row[4]:
            left = 74 + 32 * (i - 1)
            svg.append(f'<rect x="{left}" y="65" width="32" height="333" fill="#f7e5d4"/>')
            text(left + 16, 54, "Sign change", "middle")
    for column, title, top, low, high, ticks, color in [
        (1, "Signed activation", 68, -.02, .10, [0, .04, .08], "#146965"),
        (2, "Absolute rank", 268, 240, 1, [1, 60, 120, 180, 240], "#95452b"),
    ]:
        def y(value):
            return round(top + 130 * (high - value) / (high - low), 2)
        text(74, top - 12, title, size=14)
        for tick in ticks:
            line(74, y(tick), 714, y(tick), "#81898c" if tick == 0 else "#deded8")
            text(63, y(tick) + 4, tick, "end")
        points = [(74 + 32*i, y(row[column])) for i, row in enumerate(trace)]
        coords = " ".join(f"{x},{v}" for x, v in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for (x, v), row in zip(points, trace):
            r = 5 if row[3] == 29 else 2.8
            svg.append(f'<circle cx="{x}" cy="{v}" r="{r}" fill="{color}"><title>W{row[0]} · {row[column]}</title></circle>')
        if column == 2:
            j = max(range(len(trace)), key=lambda i: trace[i][2])
            x, v = points[j]
            text(x + 10, v + 3, f"{trace[j][2]} at W{trace[j][0]}")
    for i in range(0, 21, 2):
        text(74 + 32*i, 420, trace[i][0], "middle")
    text(394, 449, "Optimizer update", "middle")
    path.write_text("\n".join(svg + ["</g></svg>"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="between-checkpoints.sh", description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Verified b14u639.f32 file")
    parser.add_argument("--svg", type=Path, help="Write a two-panel SVG to a new file")
    args = parser.parse_args()
    if args.svg and (args.svg.exists() or args.svg.is_symlink() or not args.svg.parent.is_dir()):
        parser.error("Choose a new SVG filename in an existing directory.")
    trace = measure(load(args.data))
    print("B14U639 · site 29\n  W   Activation   Rank   Winner")
    for step, value, rank, winner, changed in trace:
        print(f"{step:3d}   {value:+.5f}    {rank:3d}    {winner:4d}" + ("   sign change" if changed else ""))
    print("Endpoints only  " + " → ".join(
        f"W{k} {v:+.5f}, rank {r}, winner {w}" for k, v, r, w, _ in trace[::20]))
    if args.svg:
        figure(trace, args.svg)
