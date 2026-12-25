# GraftLab brand

<p align="center"><img src="brand-sheet.png" alt="The GraftLab brand sheet: logo, icon versions, small sizes and colors"></p>

Black on white, with one orange accent. It is a sibling of [Fletch's brand](https://github.com/NoahOrejuela/Fletch/tree/main/brand):
the same square tile, colors and type, with a neuron in place of the arrow.

| File | Use |
|---|---|
| `graftlab-logo.svg`, `graftlab-logo-dark.svg` | Primary logo: the tile above the name. The dark one is for dark pages |
| `graftlab-icon.svg` | The tile alone: avatars, app icons |
| `graftlab-icon-outline.svg` | Lighter version, with a black frame |
| `graftlab-mark.svg`, `graftlab-mark-dark.svg` | The bare neuron, for places that already have a frame |
| `graftlab-wordmark.svg`, `graftlab-wordmark-dark.svg` | The name alone, where the icon already appears |
| `favicon.ico`, `favicon-*.png`, `apple-touch-icon.png` | Browsers and shortcuts, each drawn for its size |
| `social-preview.png` | GitHub's social preview (Settings > General > Social preview), 1280x640 |
| `graphs/` | Results drawn as neurons |
| `boards/` | [Patterns](boards/patterns.png) and the [visual system](boards/system.png) |

**The icon.** A neuron at 45 degrees. Its axon has two sheaths and the second is orange: the graft, the one part that was
changed. Below 65 pixels it has fewer, heavier parts. Below 25 only the cell body and the graft are left.

**The wordmark.** "graftlab" in lowercase Inter Display Bold, set so tight that most letters join. It is stored as
outlines, so it looks the same with no font installed.

**The accent.** Orange `#FF6A13` marks what an edit changed, or what still needs a person. It is never used for text.

**Graphs.** A row is a neuron: the cell body is a model, and each sheath on the axon is a fixed number of right answers,
with the last one cut to the exact count. Black is what the base model could do, orange is what the edit added, and an
outline is a model GraftLab did not touch. Say how many runs a graph rests on.

**Rules.** Keep clear space around the logo of at least a quarter of the tile's width. Do not rotate, recolor, stretch or
add effects. Smallest sizes: 16 pixels for the icon (use the favicon files), 96 pixels for the logo.

## Regenerating

Everything here is computed by the scripts in `src/`; edit those, not the images. Install Inter 4
([rsms.me/inter](https://rsms.me/inter), SIL Open Font License), or point `GRAFTLAB_BRAND_FONTS` at a folder with its files.
GraftLab itself needs none of this.

```bash
pip install fonttools brotli uharfbuzz resvg-py pillow
python brand/src/make_brand.py         # logos, favicons, social preview, brand sheet
python brand/src/make_boards.py        # patterns, visual system
python brand/src/make_comparison.py    # the arithmetic graph
```
