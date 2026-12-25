"""Draw the pattern and visual system boards into brand/boards/.

    python brand/src/make_boards.py       (draw.py lists what to install)"""

from draw import (ACCENT, BOLD, DISPLAY, GREY, INK, MIST, PAPER, STONE, branch, clipped, dot, footer, header, limb, neuron,
                  rect, save, soma, svg, text, tile, turned, wordmark)


def axon(x, y, sheaths, graft, wide=52, thick=16, fill=INK) -> str:
    """A length of axon: the section divider, and a scale when the sheaths are counted."""
    return rect(x, y - 1.5, sheaths * wide, 3, STONE) + "".join(
        rect(x + i * wide, y - thick / 2, wide - 6, thick, ACCENT if i == graft else fill, 4) for i in range(sheaths))


def patterns() -> str:
    w, h, top = 460, 330, 190
    out = rect(80, top, w, h, PAPER, stroke=INK)
    for row in range(5):
        for col in range(7):
            out += neuron(80 + 41 + col * 61, top + 50 + row * 62, 5.6, 2, 1 if (row, col) == (2, 4) else None, fill=INK, ground=PAPER, simple=True)
    out += text(80, top + h + 28, "A  The culture: many neurons, one edited", 14)

    lines = rect(570, top, w, h)
    for i in range(-9, 18):
        shift = (i % 3) * 34
        lines += turned("".join(rect(570 - 300 + shift + j * 96, top + 165 + i * 26, 86, 16, ACCENT if (i, j) == (1, 5) else PAPER, 5)
                                for j in range(11)), 800, top + 165, -45)
    out += clipped("b", 570, top, w, h, lines) + text(570, top + h + 28, "B  Myelin: covers, dividers, slides", 14)

    out += clipped("c", 1060, top, w, h, rect(1060, top, w, h) + neuron(1130, top + 330, 112, angle=-38))
    out += text(1060, top + h + 28, "C  Crop: the mark as a backdrop", 14)

    top = 580
    for row in range(4):
        for col in range(13):
            hot = (row, col) == (1, 9)
            out += tile(80 + col * 72, top + row * 74, 62, "graft" if hot else "solid", PAPER if hot else ACCENT)
    out += text(80, top + 318, "D  Tiles: avatars and status walls", 14)

    out += rect(1060, top, w, 290, MIST)
    for i, dendrites in enumerate((3, 5, 7, 9)):
        y = top + 46 + i * 66
        body = limb(1140, y, 1190, y, 18, 4, INK) + soma(1140, y, 12, dendrites, INK, ACCENT if i == 2 else MIST, 0, 2.0, 0.26)
        out += body + axon(1190, y, 2 + i, None, 34, 14) + text(1420, y + 5, f"{dendrites} dendrites", 14)
    out += text(1060, top + 318, "E  Dendrites as a scale: model size, depth", 14)
    return svg(1600, 1000, header("Patterns", "The neuron, the sheath and the tile, repeated") + out + footer("graftlab / patterns"))


def icon(kind, x, y, s) -> str:
    """Command icons, from the same parts as the logo."""
    out, cx, cy = rect(x, y, s, s, PAPER, stroke=INK, sw=s * 0.07), x + s / 2, y + s / 2
    if kind == "demo":
        return out + soma(cx, cy, s * 0.13, 9, INK, ACCENT, 0, 2.0, 0.3)
    if kind == "trial":    # a damaged stretch of axon, repaired
        return out + rect(x + s * 0.16, cy - s * 0.025, s * 0.68, s * 0.05) + "".join(
            rect(x + s * (0.18 + i * 0.23), cy - s * 0.12, s * 0.18, s * 0.24, ACCENT if i == 1 else INK, s * 0.05) for i in range(3))
    if kind == "remove":   # one branch taken out
        return (out + limb(x + s * 0.2, cy, cx, cy, s * 0.12, s * 0.07, INK) + branch(cx, cy, -40, s * 0.32, s * 0.08, s * 0.06, INK, 0, knob=s * 0.07)
                + dot(cx + s * 0.245, cy + s * 0.206, s * 0.07, ACCENT) + dot(x + s * 0.24, cy, s * 0.1))
    return out + "".join(   # verify: records in a chain
        rect(x + s * (0.17 + i * 0.22), cy - s * 0.11, s * 0.22, s * 0.22, "none", s * 0.05, ACCENT if i == 2 else INK, s * 0.06) for i in range(3))


def system() -> str:
    y = 206
    out = text(80, y, "Results", 20, BOLD) + text(80, y + 26, "Orange marks what still needs a person", 14)
    for i, (label, fill, ink, line, note) in enumerate((
            ("Verified", INK, PAPER, None, "every required benchmark met, scored by rule"),
            ("Confirmed", PAPER, INK, INK, "the edit passed the gate"),
            ("In-Dev", PAPER, INK, ACCENT, "exported, but not verified"),
            ("Reverted", MIST, GREY, STONE, "the edit failed and was undone"))):
        top = y + 54 + i * 54
        out += rect(80, top, 150, 38, fill, 19, line, 2.5) + text(155, top + 25, label, 15, BOLD, ink, "middle") + text(250, top + 24, note, 15)

    out += text(660, y, "Commands", 20, BOLD) + text(660, y + 26, "One frame, one orange part", 14)
    for i, kind in enumerate(("demo", "trial", "remove", "verify")):
        x, top = 660 + (i % 2) * 150, y + 54 + (i // 2) * 126
        out += icon(kind, x, top, 84) + text(x + 42, top + 106, kind, 14, BOLD, anchor="middle")

    out += text(1060, y, "Reading a neuron bar", 20, BOLD) + text(1060, y + 26, "Each sheath is ten; the last is cut to the count", 14)
    for i, (label, sheaths, gained) in enumerate((("Base", 5, 0), ("Edited", 5, 3), ("Reference", 9, 0))):
        yy = y + 80 + i * 56
        out += text(1060, yy + 5, label, 15) + limb(1166, yy, 1196, yy, 13, 3, INK)
        out += soma(1166, yy, 8, 7 if i == 2 else 5, INK, ACCENT if gained else PAPER, 0, 2.0, 0.26) + rect(1196, yy - 1.5, 312, 3, STONE)
        for j in range(sheaths + gained):
            out += rect(1206 + j * 32, yy - 9, 28, 18, PAPER if i == 2 else ACCENT if j >= sheaths else INK, 4, INK if i == 2 else None, 2.5)
    out += text(1060, y + 252, "Black is what the base could do. Orange is what the", 15) + text(1060, y + 274, "edit added. An outline is a model GraftLab did not touch.", 15)

    out += rect(80, 540, 1440, 2, STONE) + text(80, 590, "Type", 20, BOLD) + wordmark(80, 622, 84)
    out += text(80, 770, "Wordmark: Inter Display Bold, letters fused", 13)
    out += text(660, 676, "Evidence before weights.", 46, DISPLAY, track=-1.2)
    out += text(660, 716, "Headings: Inter Display, tight. Body: Inter, 16 to 18 px.", 17)
    out += text(660, 742, "Numbers sit in black or grey text, never in orange.", 17)

    out += text(80, 840, "Markers", 20, BOLD) + rect(80, 873, 470, 2) + rect(80, 868, 90, 12, ACCENT, 4) + text(660, 880, "Section rule", 15)
    out += axon(80, 914, 9, 6) + text(660, 919, "Axon divider", 15)
    return svg(1600, 1000, header("Visual system", "Results, commands, charts, type and markers") + out + footer("graftlab / visual system"))


if __name__ == "__main__":
    save("boards/patterns", patterns(), 1600, keep_svg=False)
    save("boards/system", system(), 1600, keep_svg=False)
