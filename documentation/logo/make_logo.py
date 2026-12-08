"""Draw the StringJAX logo (wordmark and icon) in the style of the JAXVacua logo.

The emblem is a vibrating closed string: snapshots of a standing wave on a loop, viewed at an angle. The wordmark is
"String" in slate and "JAX" in the blue-to-purple gradient of the JAXVacua logo, over the project's motto. Text is
drawn as glyph outlines (Roboto, Apache License 2.0), so the files need no font to display.

Writes, next to the documentation sources:
    source/_static/stringjax_logo.png   the wordmark with the emblem (transparent background)
    source/_static/stringjax_logo.svg   the same as vector graphics
    source/_static/stringjax_icon.png   the emblem alone, square (favicon)

Usage: python make_logo.py [FONT_DIR]   (FONT_DIR holds Roboto-Bold.ttf and Roboto-Regular.ttf; default /Library/Fonts)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

FONTS = Path(sys.argv[1] if len(sys.argv) > 1 else "/Library/Fonts")
BOLD = FontProperties(fname=str(FONTS / "Roboto-Bold.ttf"))
REGULAR = FontProperties(fname=str(FONTS / "Roboto-Regular.ttf"))
OUT = Path(__file__).resolve().parent.parent / "source" / "_static"

SLATE, MIST = "#3d4a5c", "#8b95a7"
BLUE, PURPLE, PINK, ORANGE = "#2f66f2", "#8b3cf0", "#e9a6d8", "#f08a3c"
matplotlib.rcParams["svg.fonttype"] = "path"


def mix(c1, c2, t):
    a, b = np.array(matplotlib.colors.to_rgb(c1)), np.array(matplotlib.colors.to_rgb(c2))
    return tuple((1 - t) * a + t * b)


def emblem(ax, cx, cy, size):
    """Snapshots of a standing wave r = R (1 + a cos(phi) cos(n theta)) on a closed string, tilted towards the viewer."""
    theta = np.linspace(0.0, 2.0 * np.pi, 1600)
    n, amp, tilt = 5, 0.13, 0.66
    k_snap = 13
    for k in range(k_snap):
        phi = np.pi * k / (k_snap - 1)
        r = 1.0 + amp * np.cos(phi) * np.cos(n * theta)
        X, Y = cx + 0.5 * size * r * np.cos(theta), cy + 0.5 * size * tilt * r * np.sin(theta)
        t = k / (k_snap - 1)
        color = ORANGE if k in (0, k_snap - 1) else mix(BLUE, PURPLE, t)
        ax.plot(
            X, Y, color=color, lw=1.1 if color == ORANGE else 0.9, alpha=0.9, solid_capstyle="round"
        )
    r = 1.0 + 0.6 * amp * np.cos(n * theta + 0.35)  # one snapshot drawn strong, as the string
    X, Y = cx + 0.5 * size * r * np.cos(theta), cy + 0.5 * size * tilt * r * np.sin(theta)
    ax.plot(X, Y, color=SLATE, lw=2.6, solid_capstyle="round")


def word(ax, text, x, y, size, prop, color=None, gradient=None, spacing=0.0):
    """Draw text as outlines at (x, y), baseline left, height in data units of size; return the right edge."""
    if spacing:
        cursor = x
        for ch in text:
            cursor = (
                word(ax, ch, cursor, y, size, prop, color=color) + spacing
                if ch != " "
                else cursor + 0.32 * size
            )
        return cursor - spacing
    path = TextPath((0, 0), text, size=1.0, prop=prop)
    path = Affine2D().scale(size).translate(x, y).transform_path(path)
    if gradient is None:
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))
    else:
        (x0, y0), (x1, y1) = path.get_extents().get_points()
        grad = np.linspace(0.0, 1.0, 256)[None, :]
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("g", gradient)
        im = ax.imshow(
            grad,
            extent=(x0, x1, y0, y1),
            cmap=cmap,
            aspect="auto",
            interpolation="bicubic",
            zorder=3,
        )
        patch = PathPatch(path, facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        im.set_clip_path(patch)
    return path.get_extents().x1


def rule(ax, x0, x1, y, lw):
    """A thin line fading from blue through purple to transparent pink."""
    xs = np.linspace(x0, x1, 400)
    for i in range(len(xs) - 1):
        t = i / (len(xs) - 2)
        c = mix(BLUE, PURPLE, min(1.0, 2 * t)) if t < 0.5 else mix(PURPLE, PINK, 2 * t - 1)
        ax.plot(xs[i : i + 2], [y, y], color=c, lw=lw, alpha=1.0 - 0.85 * t, solid_capstyle="butt")


def logo():
    fig = plt.figure(figsize=(6.4, 1.55))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.18, 1.73)
    ax.axis("off")
    emblem(ax, 0.98, 0.98, 1.62)
    x = word(ax, "String", 2.05, 0.86, 0.80, REGULAR, color=SLATE)
    word(ax, "JAX", x + 0.04, 0.86, 0.80, BOLD, gradient=[BLUE, PURPLE])
    word(ax, "COMPILING STRING THEORY", 2.09, 0.40, 0.205, REGULAR, color=MIST, spacing=0.045)
    rule(ax, 2.09, 6.05, 0.27, 1.6)
    for ext, kw in (("png", {"dpi": 300}), ("svg", {})):
        fig.savefig(OUT / f"stringjax_logo.{ext}", transparent=True, **kw)
    plt.close(fig)


def icon():
    fig = plt.figure(figsize=(2.0, 2.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 2.0)
    ax.axis("off")
    emblem(ax, 1.0, 1.0, 1.70)
    fig.savefig(OUT / "stringjax_icon.png", transparent=True, dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    logo()
    icon()
    print(
        "wrote",
        ", ".join(
            str(OUT / f) for f in ("stringjax_logo.png", "stringjax_logo.svg", "stringjax_icon.png")
        ),
    )
