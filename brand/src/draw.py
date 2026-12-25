"""Shared drawing code for GraftLab's artwork: colors, text as outlines, the neuron, the tile and the wordmark.

Needs fontTools, brotli, uharfbuzz, resvg-py and Pillow, plus Inter 4 (rsms.me/inter). Set GRAFTLAB_BRAND_FONTS to the
folder with its .ttf, .otf or .woff2 files if they are not installed. GraftLab itself needs none of this."""

import io
import math
import os
from functools import cache
from pathlib import Path

import resvg_py
import uharfbuzz as hb
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image

INK, PAPER, ACCENT = "#000000", "#FFFFFF", "#FF6A13"   # orange marks the graft, never text
MIST, STONE, GREY = "#F2F2F0", "#D9D9D6", "#555555"
BRAND = Path(__file__).resolve().parent.parent
REGULAR, BOLD, HEAD, DISPLAY = "Inter-Regular", "Inter-Bold", "InterDisplay-SemiBold", "InterDisplay-Bold"
WORD = "graftlab"
# Shares of the word's height. Letters overlap a little where a curve or bar meets the next one. Where two straight stems
# would merge into one thick stem (gr, ab), a thin gap keeps them readable.
FUSE, GAP = 0.012, 0.035


# -- text as outlines, so the files look the same with no font installed ---------------------------------------------

@cache
def face(name: str) -> tuple:
    places = [os.environ.get("GRAFTLAB_BRAND_FONTS"), "/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts",
              "~/Library/Fonts", "/Library/Fonts", r"C:\Windows\Fonts"]
    for place in (Path(p).expanduser() for p in places if p):
        for end in ("ttf", "otf", "woff2"):
            for path in sorted(place.rglob(f"{name}.{end}")):
                font = TTFont(path)
                font.flavor = None   # HarfBuzz reads plain OpenType, not woff2
                raw = io.BytesIO()
                font.save(raw)
                return font, font.getGlyphSet(), hb.Font(hb.Face(raw.getvalue()))
    raise SystemExit(f"{name} not found: install Inter (rsms.me/inter) or set GRAFTLAB_BRAND_FONTS")


def number(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def text(x, y, s, size=16, font=REGULAR, fill=INK, anchor="start", track=0.0, tabular=False) -> str:
    ttf, glyphs, shaper = face(font)
    buf = hb.Buffer()
    buf.add_str(s)
    buf.guess_segment_properties()
    hb.shape(shaper, buf, {"tnum": tabular, "liga": not track, "calt": not track})
    k = size / ttf["head"].unitsPerEm
    step = track / k
    width = sum(p.x_advance + step for p in buf.glyph_positions) - step
    left = x - width * k * {"start": 0, "middle": 0.5, "end": 1}[anchor]
    pen, at = SVGPathPen(glyphs, number), 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        glyphs[ttf.getGlyphName(info.codepoint)].draw(
            TransformPen(pen, (k, 0, 0, -k, left + (at + pos.x_offset) * k, y - pos.y_offset * k)))
        at += pos.x_advance + step
    return f'<path d="{pen.getCommands()}" fill="{fill}"/>'


# -- shapes ----------------------------------------------------------------------------------------------------------

def rect(x, y, w, h, fill=INK, rx=0.0, stroke=None, sw=2.0) -> str:
    if stroke:   # keep the outline inside the stated box
        x, y, w, h = x + sw / 2, y + sw / 2, max(w - sw, 0.5), h - sw
    line = f' stroke="{stroke}" stroke-width="{sw:g}"' if stroke else ""
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{min(rx, w / 2):.2f}" fill="{fill}"{line}/>'


def dot(x, y, r, fill=INK) -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}"/>'


def turned(body, x, y, angle) -> str:
    return f'<g transform="rotate({angle:g} {x:g} {y:g})">{body}</g>'


def clipped(name, x, y, w, h, body) -> str:
    return (f'<clipPath id="{name}"><rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}"/></clipPath>'
            f'<g clip-path="url(#{name})">{body}</g>')


# -- the neuron ------------------------------------------------------------------------------------------------------

def limb(x0, y0, x1, y1, w0, w1, fill, flare=0.35) -> str:
    """A process that leaves the cell body wide and narrows fast, like a dendrite's root."""
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length

    def at(along, off):
        return f"{x0 + ux * along - uy * off:.2f},{y0 + uy * along + ux * off:.2f}"
    m = length * flare
    return (f'<path d="M{at(0, w0 / 2)} Q{at(m, w1 / 2)} {at(length, w1 / 2)} L{at(length, -w1 / 2)} '
            f'Q{at(m, -w1 / 2)} {at(0, -w0 / 2)} Z" fill="{fill}"/>')


def branch(x, y, angle, length, w0, w1, fill, forks=1, spread=34.0, knob=0.0) -> str:
    a = math.radians(angle)
    x1, y1 = x + length * math.cos(a), y + length * math.sin(a)
    out = limb(x, y, x1, y1, w0, w1, fill) + dot(x1, y1, max(knob, w1 / 2), fill)
    if forks:
        out += "".join(branch(x1, y1, angle + side * spread, length * 0.62, w1, w1 * 0.8, fill, forks - 1, spread * 0.8, knob)
                       for side in (-1, 1))
    return out


def soma(x, y, r, dendrites=5, fill=INK, nucleus=PAPER, forks=1, reach=1.45, tip=0.24) -> str:
    """A cell body. Its dendrites fan out on the left, because the axon leaves to the right."""
    out = ""
    for i in range(dendrites):
        angle = 180 + (i / (dendrites - 1) - 0.5) * 230
        out += branch(x, y, angle, r * reach * (1.12 if i % 2 else 1.0), r * 1.35, r * tip, fill, forks)
    return out + dot(x, y, r, fill) + dot(x, y, r * 0.4, nucleus)


def neuron(x, y, r, sheaths=2, graft: int | None = 1, angle=-45.0, fill=PAPER, ground=INK, simple=False, accent=ACCENT) -> str:
    """The GraftLab mark, with its cell body at (x, y): one sheath on the axon, number `graft`, is orange."""
    pitch, thick, twig = 1.75 * r, 0.95 * r, (0.42 if simple else 0.3) * r
    start = x + r * 1.65
    end = start + sheaths * pitch
    out = limb(x, y, end + r * 0.5, y, r * 1.5, r * 0.26, fill, 0.12)
    for i in range(sheaths):
        out += rect(start + i * pitch, y - thick / 2, pitch - r * 0.3, thick, accent if i == graft else fill, r * 0.3)
    for a in ((-38, 38) if simple else (-46, 0, 46)):
        out += branch(end + r * 0.3, y, a, r * 1.25, twig, twig * 0.8, fill, 0, knob=twig)
    out += soma(x, y, r, 3, fill, ground, 0, 1.9, 0.34) if simple else soma(x, y, r, 5, fill, ground)
    return turned(out, x, y, angle)


def tile(x, y, s, style="solid", accent=ACCENT) -> str:
    """The square icon. Below 65 pixels it has fewer, heavier parts; below 25, only a cell body and its graft."""
    ground, fill = {"solid": (INK, PAPER), "outline": (PAPER, INK), "dark": (PAPER, INK), "graft": (ACCENT, INK)}[style]
    out = rect(x, y, s, s, ground, stroke=INK if style == "outline" else None, sw=max(1.0, s * 0.055))
    if s <= 24:
        cx, cy, r = x + s * 0.32, y + s * 0.68, s * 0.2
        mark = (limb(cx, cy, cx + s * 0.72, cy, r * 1.2, r * 0.7, fill, 0.1)
                + rect(cx + r * 1.55, cy - r * 0.8, r * 1.7, r * 1.6, accent, r * 0.4) + dot(cx, cy, r, fill) + dot(cx, cy, r * 0.42, ground))
        return out + turned(mark, cx, cy, -45)
    k = 0.86 if style == "outline" else 1.0   # the frame takes some of the room
    at, r, simple = (0.17, 0.108, True) if s <= 64 else (0.155, 0.096, False)
    return out + neuron(x + s * (0.5 - at * k), y + s * (0.5 + at * k), s * r * k, fill=fill, ground=ground, simple=simple, accent=accent)


# -- the wordmark ----------------------------------------------------------------------------------------------------

@cache
def letters() -> tuple[str, float, float, float]:
    """The word in font units, y down, each letter moved left until it meets the one before."""
    ttf, glyphs, _ = face(DISPLAY)
    names, scale = [ttf.getBestCmap()[ord(c)] for c in WORD], 0.25
    box = BoundsPen(glyphs)
    glyphs[ttf.getBestCmap()[ord("l")]].draw(box)
    top, pad, high = box.bounds[3], 200, int(box.bounds[3] * 1.5 * scale)
    out, x, before = "", 0.0, None
    for name in names:
        pen = SVGPathPen(glyphs, number)
        glyphs[name].draw(TransformPen(pen, (1, 0, 0, -1, 0, top)))
        wide = int((ttf["hmtx"][name][0] + 2 * pad) * scale)
        png = resvg_py.svg_to_bytes(svg_string=f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide}" height="{high}">'
                                    f'<path transform="scale({scale}) translate({pad} 0)" d="{pen.getCommands()}"/></svg>')
        ink = Image.open(io.BytesIO(png)).getchannel("A").point(lambda v: 255 * (v > 127))
        edges = {row: (b[0] / scale - pad, b[2] / scale - pad) for row in range(high) if (b := ink.crop((0, row, wide, row + 1)).getbbox())}
        if before:
            reach = [before[row][1] - edges[row][0] for row in before.keys() & edges.keys()]
            stems = sum(max(reach) - r < 0.02 * top for r in reach) / scale > 0.4 * top   # they would touch along a line
            x += max(reach) + (GAP if stems else -FUSE) * top
        else:
            left = min(e[0] for e in edges.values())
        out += f'<path transform="translate({number(x)} 0)" d="{pen.getCommands()}"/>'
        before = edges
    return out, top, left, x + max(e[1] for e in before.values())


def word_width(height: float) -> float:
    _, top, left, right = letters()
    return (right - left) * height / top


def wordmark(x, y, height, fill=INK) -> str:
    """The word with its left edge at x and the top of the l at y. The g hangs about 0.3 of `height` below."""
    shapes, top, left, _ = letters()
    k = height / top
    return f'<g transform="translate({number(x - left * k)} {number(y)}) scale({k:.5f})" fill="{fill}">{shapes}</g>'


# -- files -----------------------------------------------------------------------------------------------------------

def svg(w, h, body, ground: str | None = PAPER, title="GraftLab") -> str:
    back = f'<rect width="{w:g}" height="{h:g}" fill="{ground}"/>' if ground else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}" height="{h:g}" viewBox="0 0 {w:g} {h:g}" role="img">'
            f"<title>{title}</title>{back}{body}</svg>\n")


def png(doc: str, width: int) -> bytes:
    return bytes(resvg_py.svg_to_bytes(svg_string=doc, width=width))


def save(name: str, doc: str, width: int, keep_svg=True) -> None:
    """Write brand/<name>.png, and the SVG it came from."""
    path = BRAND / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if keep_svg:
        path.with_suffix(".svg").write_text(doc, encoding="utf-8", newline="\n")
    path.with_suffix(".png").write_bytes(png(doc, width))


def header(title, note, w=1600) -> str:
    """The top of a board: tile, title, wordmark and the section rule, whose orange part is a sheath."""
    return (tile(80, 60, 56) + text(160, 92, title, 34, HEAD) + text(160, 122, note, 17)
            + wordmark(w - 80 - word_width(34), 64, 34) + rect(80, 150, w - 160, 2) + rect(80, 145, 90, 12, ACCENT, 4))


def footer(left, w=1600, h=1000) -> str:
    return text(80, h - 32, left, 13) + text(w - 80, h - 32, "black, white, one orange graft", 13, anchor="end")
