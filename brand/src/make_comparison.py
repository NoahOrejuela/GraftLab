"""Draw the arithmetic comparison into brand/graphs/.

    python brand/src/make_comparison.py   (draw.py lists what to install)

How to read a row: the cell body is a model and its axon is the 200 questions. Each sheath is ten right answers, and the
last one is cut to the exact count. Orange sheaths are the net gain over the original 0.8B."""

from draw import (ACCENT, BOLD, DISPLAY, GREY, INK, PAPER, STONE, branch, clipped, footer, header, limb, neuron, rect, save,
                  soma, svg, text)

# Right answers out of 200 each. One run on 2026-12-25, 600 fixed problems, answered with the number only.
EACH = 200
MODELS = [("Original 0.8B", "original"), ("Two neurons off", "edited"), ("Then taught", "edited"), ("Original 9B", "big")]
SCORES = {"Addition": (158, 164, 200, 198), "Subtraction": (94, 115, 200, 198), "Multiplication": (86, 89, 188, 190)}
TOTALS = [sum(s[i] for s in SCORES.values()) for i in range(4)]
LEFT, UNIT, SHEATH, GAP, THICK = 316.0, 3.2, 10, 4.0, 18.0   # where 0 is, pixels per answer, answers per sheath


def axon(y, score, base, kind) -> str:
    """The bar: it ends at exactly `score`, and the gaps between sheaths sit on the multiples of ten."""
    end = LEFT + EACH * UNIT
    out = rect(LEFT - 14, y - 1.5, end - LEFT + 22, 3, STONE)
    out += "".join(branch(end + 6, y, a, 15, 3, 3, STONE, 0, knob=3.6) for a in (-42, 0, 42))
    cuts = sorted({*range(0, score, SHEATH), score} | ({base} if kind == "edited" else set()))
    for low, high in zip(cuts, cuts[1:]):
        x0 = LEFT + low * UNIT + (GAP / 2 if low and low % SHEATH == 0 else 0)
        x1 = LEFT + high * UNIT - (GAP / 2 if high != score and high % SHEATH == 0 else 0)
        fill = PAPER if kind == "big" else ACCENT if kind == "edited" and low >= base else INK
        out += rect(x0, y - THICK / 2, x1 - x0, THICK, fill, 4, INK if kind == "big" else None, 2.5)
    return out


def rows() -> str:
    out, pitch, top = "", 42, 232
    for name, scores in SCORES.items():
        out += text(80, top - 18, name, 20, BOLD)
        out += "".join(rect(LEFT + t * UNIT - 0.5, top - 2, 1, pitch * 4, STONE) for t in range(0, EACH + 1, 50))
        for i, ((label, kind), score) in enumerate(zip(MODELS, scores)):
            y, font = top + 20 + i * pitch, BOLD if i == 2 else "Inter-Regular"
            out += text(80, y + 5.5, label, 16, font) + axon(y, score, scores[0], kind) + limb(268, y, 304, y, 13, 3, INK)
            out += soma(268, y, 9.5 if kind == "big" else 8, 7 if kind == "big" else 5, INK, ACCENT if kind == "edited" else PAPER, 0, 2.0, 0.26)
            out += text(1056, y + 7, str(score), 20, font, anchor="end", tabular=True)
        top += 220
    return out + "".join(text(LEFT + t * UNIT, top - 34, str(t), 13, fill=GREY, anchor="middle", tabular=True) for t in range(0, EACH + 1, 50))


def key(y) -> str:
    out = ""
    for x, fill, line, label in ((80, INK, None, "ten right answers"), (276, ACCENT, None, "net gain over the original 0.8B"),
                                 (564, PAPER, INK, "9B, for reference")):
        out += rect(x, y - 14, 28, 18, fill, 4, line, 2.5) + text(x + 38, y + 0.5, label, 14)
    return out


def panel() -> str:
    x, y, w, h = 1120, 190, 400, 710
    out = clipped("panel", x, y, w, h, rect(x, y, w, h) + neuron(x + 134, y + 274, 41, angle=-44))
    x += 32
    out += text(x, y + 478, str(TOTALS[2]), 104, DISPLAY, PAPER, track=-3)
    out += text(x, y + 512, f"of {EACH * 3} right, 0.8B after GraftLab", 17, fill=PAPER) + rect(x, y + 536, 56, 8, ACCENT, 3)
    for i, model in enumerate((3, 1, 0)):
        at = y + 582 + i * 38
        out += text(x, at, MODELS[model][0], 17, fill=PAPER) + text(x + w - 64, at, str(TOTALS[model]), 22, BOLD, PAPER, "end", tabular=True)
        out += rect(x, at + 13, w - 64, 1, GREY) if i < 2 else ""
    return out


def comparison() -> str:
    out = header("A 0.8B model, edited to do arithmetic like a 9B",
                 f"Right answers out of {EACH} per operation. Every model got the same questions and answered with no working shown.")
    out += rows() + key(890) + panel()
    out += text(80, 928, "Qwen3.5 models, one run. Sums up to 5 digits, products up to 2 by 3 digits. “Then taught” keeps the two neurons "
                         "off. In-Dev: no alignment benchmark yet.", 13, fill=GREY)
    return svg(1600, 1000, out + footer("graftlab / arithmetic comparison"), title="GraftLab arithmetic comparison")


if __name__ == "__main__":
    save("graphs/arithmetic", comparison(), 3200)
