"""Render the recorded occupancy sequence in a rotated, planar Lattice projection."""

import json
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.visualization.report_html import lattice_projection
from PIL import Image, ImageDraw, ImageFont

INK = "#142f37"
PAPER = "#f5f6ef"
LIGHT = "#f9fbf8"
TEAL = "#00785f"
BURNT = "#b14a28"
lat = Lattice(5, 4)
xy, bonds = lattice_projection(lat)
target = [22, 23, 37, 38, 39, 40]
coords = (
    (xy - xy[target].mean(0))
    @ np.array([[3**0.5 / 2, -0.5], [0.5, 3**0.5 / 2]])
    / lat.bond
)
with ZipFile("fabrication.zip") as archive:
    data = json.loads(archive.read("report.json"))
series = {n: data["runs"][n][78]["frames"] for n in ["policy", "joint_dp"]}


@lru_cache(maxsize=96)
def font(size, style="Regular"):
    return ImageFont.truetype("Lato-" + style + ".ttf", size)


def text(d, at, string, size, fill=LIGHT, style="Regular", anchor="lm"):
    f = font(size, style)
    d.text(at, string, font=f, fill=fill, anchor=anchor)


def dot(d, x, y, r, color, stroke=None, w=1):
    d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=stroke, width=w)


def line(d, xy, color, w):
    d.line(xy, fill=color, width=w, joint="curve")


def arrow(d, a, b, color, w):
    a = np.array(a)
    b = np.array(b)
    unit = (b - a) / np.linalg.norm(b - a)
    wing = np.array([-unit[1], unit[0]])
    line(d, [tuple(a), tuple(b - unit * w)], color, w)
    d.polygon(
        [
            tuple(b),
            tuple(b - unit * 2.6 * w + wing * 1.55 * w),
            tuple(b - unit * 2.6 * w - wing * 1.55 * w),
        ],
        fill=color,
    )


@lru_cache(maxsize=32)
def base(W, H, scale):
    bg, bond, carbon, goal = PAPER, "#d3deda", "#a8bdba", TEAL
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    pts = coords * scale + [W / 2 - 0.65 * scale, H / 2 - 0.43 * scale]
    for a, b in bonds:
        line(d, [tuple(pts[a]), tuple(pts[b])], bond, max(2, round(0.024 * scale)))
    for x, y in pts:
        dot(d, x, y, round(0.055 * scale), carbon)
    for j in range(6):
        ring = [37, 38, 39, 40, 23, 22]
        line(
            d,
            [tuple(pts[ring[j - 1]]), tuple(pts[ring[j]])],
            goal,
            round(0.045 * scale),
        )
    for j in target:
        dot(d, *pts[j], 0.248 * scale, bg, goal, max(3, round(0.027 * scale)))
    return im, pts


def board(W, H, scale, key, step):
    static, pts = base(W, H, scale)
    im = static.copy()
    d = ImageDraw.Draw(im)
    atom, mark, shade = "#ffb14b", BURNT, INK
    fr = series[key][step]
    sites = list(fr["sites"])
    origin = fr.get("origin")
    dest = fr.get("landing")
    for j in sites:
        dot(d, *pts[j], 0.193 * scale, atom, shade, max(2, round(0.012 * scale)))
    if origin is not None and dest is not None:
        a, b = pts[origin], pts[dest]
        v = b - a
        arrow(d, a + 0.25 * v, b - 0.27 * v, mark, max(3, int(0.047 * scale)))
    return im


def strip():
    im = Image.new("RGB", (1860, 850), PAPER)
    d = ImageDraw.Draw(im)
    for i, (key, name) in enumerate(
        [("policy", "PPO policy"), ("joint_dp", "Joint planner")]
    ):
        y = 80 + i * 375
        final = series[key][-1]
        occupied = len(set(final["sites"]).intersection(target))
        text(d, (8, y + 113), name, 36, INK, "Heavy")
        text(
            d,
            (8, y + 168),
            f"{occupied} of 6 sites",
            32,
            BURNT if i == 0 else TEAL,
            "Bold",
        )
        text(d, (8, y + 214), f"{final['exposure']} exposure", 28, INK)
        for j, step in enumerate([1, 2, 3, len(series[key]) - 1]):
            x = 290 + j * 395
            if i == 0:
                text(
                    d,
                    (x + 187, 39),
                    ["First shot", "Second shot", "Third shot", "Last shot"][j],
                    32,
                    INK,
                    "Bold",
                    "mm",
                )
            im.paste(board(376, 290, 79, key, step), (x, y))
            f = series[key][step]
            text(
                d,
                (x + 187, y + 325),
                f"{f['origin']}  →  {f['landing']}",
                35,
                INK,
                "Bold",
                "mm",
            )
    line(d, [(0, 452), (1860, 452)], "#c5d7cf", 2)
    return im


if __name__ == "__main__":
    strip().save("figures/trial79.png")
