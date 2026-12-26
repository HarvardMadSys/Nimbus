"""Render the aggregate figure without a plotting dependency."""

import csv
from pathlib import Path

out = Path(__file__).resolve().parents[1] / "results"
with (out / "summary.csv").open() as f:
    arms = {r["arm"]: r for r in csv.DictReader(f)}
with (out / "offload_sequences.csv").open() as f:
    seq = {r["arm"]: r for r in csv.DictReader(f)}
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="310" viewBox="0 0 920 310" role="img" aria-labelledby="title">',
    '<title id="title">Mock costs and consecutive offloads in the four Nimbus runs</title>',
    '<rect width="920" height="310" fill="white"/>',
    '<g font-family="Arial, sans-serif" font-size="15" fill="#152b43">',
]


def label(x, y, s, bold=False):
    weight = 700 if bold else 400
    svg.append(f'<text x="{x}" y="{y}" font-weight="{weight}">{s}</text>')


def bar(x, y, length, color):
    svg.append(
        f'<rect x="{x}" y="{y}" width="{length:.2f}" height="17" fill="{color}"/>'
    )


for x, s in [(22, "Run"), (210, "Mock cost (USD)"), (580, "Offloaded turns")]:
    label(x, 32, s, True)
for i, (g, title) in enumerate(
    zip(
        "CDEF",
        ["HiCache off", "HiCache on", "HiCache on", "Tiered mirror"],
        strict=True,
    )
):
    y = 72 + 45 * i + 18 * (i > 1)
    r = arms[g]
    label(22, y, g, True)
    label(52, y, title)
    usd = float(r["mock_usd"])
    bar(210, y - 14, usd * 90, "#326090")
    label(220 + usd * 90, y, f"${usd:.3f}")
    n = int(seq[g]["starts"])
    m = int(seq[g]["continuations"])
    bar(580, y - 14, 2 * n, "#15766b")
    bar(580 + 2 * n, y - 14, 2 * m, "#a9d7cd")
    label(590 + 2 * (n + m), y, n + m)
svg.append('<path d="M22 140H898" stroke="#d8dfe5"/>')
label(22, 274, "Compare C with D and E with F. D and E repeat the stock policy.")
bar(580, 260, 17, "#15766b")
label(604, 274, "Sequence start")
bar(735, 260, 17, "#a9d7cd")
label(759, 274, "Continuation")
svg.extend(["</g>", "</svg>"])
(out / "comparison.svg").write_text("\n".join(svg) + "\n")
