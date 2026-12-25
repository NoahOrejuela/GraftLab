"""Draw GraftLab's logos, icons, favicons, social preview and brand sheet into brand/.

    python brand/src/make_brand.py        (draw.py lists what to install)"""

import io

from PIL import Image

from draw import (ACCENT, BOLD, BRAND, HEAD, INK, PAPER, STONE, neuron, png, rect, save, svg, text, tile, wordmark,
                  word_width)

TAGLINE = "Small model neurosurgery, kept only when the evidence holds"


def logo(style="solid", size=1000) -> str:
    """The tile above the word. `dark` is for dark pages: a white tile and a white word."""
    side, wide = size * 0.56, size * 0.72
    high = wide / word_width(1)
    top = (size - side - size * 0.07 - high * 1.3) / 2
    return svg(size, size, tile((size - side) / 2, top, side, style)
               + wordmark((size - wide) / 2, top + side + size * 0.07, high, PAPER if style == "dark" else INK), None)


def mark(fill, ground) -> str:
    return svg(512, 512, neuron(172, 340, 54, fill=fill, ground=ground), None)


def word(fill, high=100) -> str:
    return svg(round(word_width(high) + 40), 170, wordmark(20, 20, high, fill), None)


def social() -> str:
    w, h, side, high = 1280, 640, 216, 74
    back = (neuron(70, 560, 58, 3, None, -52, STONE, PAPER) + neuron(1200, 84, 58, 2, None, 118, STONE, PAPER))
    return svg(w, h, back + tile((w - side) / 2, 84, side) + wordmark((w - word_width(high)) / 2, 336, high)
               + rect(w / 2 - 34, 462, 68, 10, ACCENT, 4) + text(w / 2, 528, TAGLINE, 28, anchor="middle"))


def sheet() -> str:
    out = (text(80, 110, "GraftLab brand", 44, HEAD) + text(80, 152, "A neuron with one new part: black on white, orange graft.", 22)
           + rect(80, 190, 1440, 2) + rect(80, 185, 120, 12, ACCENT, 4))
    out += tile(150, 280, 340) + wordmark(320 - word_width(100) / 2, 670, 100)
    for i, (style, name) in enumerate((("solid", "Primary"), ("outline", "Outline"))):
        out += tile(720 + i * 270, 270, 230, style) + text(835 + i * 270, 532, name, 18, anchor="middle")
    out += rect(1260, 270, 260, 230) + tile(1330, 306, 120, "dark") + wordmark(1390 - word_width(26) / 2, 446, 26, PAPER)
    out += text(1390, 532, "On dark", 18, anchor="middle")
    x = 720
    for size in (128, 64, 48, 32, 16):
        out += tile(x, 700 - size / 2, size) + text(x + size / 2, 808, f"{size}px", 18, anchor="middle")
        x += size + 48
    for i, (fill, name) in enumerate(((INK, "Ink"), (PAPER, "Paper"), (ACCENT, "Graft"))):
        x = 1260 + i * 92
        out += rect(x, 636, 76, 76, fill, stroke=INK if fill == PAPER else None)
        out += text(x, 738, name, 15, BOLD) + text(x, 758, fill, 13)
    return svg(1600, 920, out)


def main() -> None:
    for name, doc, width in (
            ("graftlab-logo", logo(), 1024), ("graftlab-logo-dark", logo("dark"), 1024),
            ("graftlab-icon", svg(512, 512, tile(0, 0, 512), None), 1024),
            ("graftlab-icon-outline", svg(512, 512, tile(0, 0, 512, "outline"), None), 1024),
            ("graftlab-mark", mark(INK, PAPER), 1024), ("graftlab-mark-dark", mark(PAPER, INK), 1024),
            ("graftlab-wordmark", word(INK), 1200), ("graftlab-wordmark-dark", word(PAPER), 1200),
            ("social-preview", social(), 1280), ("brand-sheet", sheet(), 1600)):
        save(name, doc, width)
    icons = {}
    for size in (16, 32, 48, 180, 512):   # each is drawn at its own size, not scaled down from one
        icons[size] = png(svg(size, size, tile(0, 0, size), None), size)
        (BRAND / ("apple-touch-icon.png" if size == 180 else f"favicon-{size}.png")).write_bytes(icons[size])
    small = [Image.open(io.BytesIO(icons[s])).convert("RGBA") for s in (16, 32, 48)]
    small[2].save(BRAND / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)], append_images=small[:2])


if __name__ == "__main__":
    main()
