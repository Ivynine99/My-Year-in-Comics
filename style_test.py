"""Style test (Dec 6): 4 candidate style prompts x 2 seeds on DreamShaper 8, no identity conditioning.
Reconstructed from the heredoc that created it on the cluster; output: outputs/style_test.png.
Style A ("comic") was chosen and became config.STYLE (later prefixed with "2d").
"""
import config
from PIL import Image, ImageDraw
from generate import load_pipeline, fit_prompt, _gen

config.NEGATIVE = ("worst quality, low quality, lowres, blurry, watermark, logo, text, letters, "
                   "signature, ugly, deformed, bad anatomy, bad hands, extra fingers, photo, 3d render")
STYLES = {
    "A comic":     "comic book illustration, clean ink lines, flat colors, cel shading, high quality",
    "B anime":     "anime style illustration, soft lighting, detailed background, high quality",
    "C graphic":   "graphic novel illustration, ink and watercolor, warm colors, detailed, high quality",
    "D handdrawn": "hand-drawn animation style, soft pastel colors, detailed background, beautiful lighting",
}
scene = "the woman reading a book in a cozy cafe"
pipe = load_pipeline()
S = 384
grid = Image.new("RGB", (2 * S, len(STYLES) * S), "white")
d = ImageDraw.Draw(grid)
for r, (name, style) in enumerate(STYLES.items()):
    config.STYLE = style
    for c, seed in enumerate((42, 7)):
        img = _gen(pipe, fit_prompt(pipe, scene), seed).resize((S, S))
        grid.paste(img, (c * S, r * S))
    d.rectangle([0, r * S, 150, r * S + 30], fill="white")
    d.text((6, r * S + 8), name, fill="black")
    print("done", name)
grid.save(config.OUT_DIR / "style_test.png")
print("saved", config.OUT_DIR / "style_test.png")
