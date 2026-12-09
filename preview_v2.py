"""Preview fixes on January's 3 panels before the full run.

Rows (same prompts and seeds):
  photo_clip_0.6   FaceID 0.6, CLIP branch from the real photo
  comic_clip_0.6   FaceID 0.6, CLIP branch from the comic reference portrait
  comic_clip_0.5   FaceID 0.5, CLIP branch from the comic reference portrait
All rows use the new negative prompt (photorealism and hand-on-cheek first) and only me.jpg.

  python preview_v2.py     -> outputs/preview_v2/grid.png
"""
from PIL import Image, ImageDraw, ImageFont

import config
from generate import enable_faceid, generate_panels, load_pipeline, set_faceid_photos
from storyboard import Storyboard

OUT = config.OUT_DIR / "preview_v2"
sb = Storyboard.model_validate_json((config.OUT_DIR / "storyboard.json").read_text())
sb.months = sb.months[:1]

pipe = load_pipeline()
rows = {}
ids = enable_faceid(pipe, config.PHOTOS, scale=0.6, clip_image=config.PHOTOS[0])
rows["photo_clip_0.6"] = generate_panels(pipe, sb, OUT / "photo_clip_0.6", id_embeds=ids)
ids = set_faceid_photos(pipe, config.PHOTOS, clip_image=config.FACEID_CLIP_IMAGE)
rows["comic_clip_0.6"] = generate_panels(pipe, sb, OUT / "comic_clip_0.6", id_embeds=ids)
pipe.set_ip_adapter_scale(0.5)
rows["comic_clip_0.5"] = generate_panels(pipe, sb, OUT / "comic_clip_0.5", id_embeds=ids)

S, BAR = 384, 36
grid = Image.new("RGB", (3 * S, len(rows) * (S + BAR)), "white")
d = ImageDraw.Draw(grid)
fp = config.FONT_DIR / "ComicNeue-Bold.ttf"
font = ImageFont.truetype(str(fp), 24) if fp.exists() else ImageFont.load_default(24)
for r, (name, recs) in enumerate(rows.items()):
    y = r * (S + BAR)
    d.text((8, y + 6), name, font=font, fill="black")
    for c, rec in enumerate(recs):
        grid.paste(Image.open(rec["path"]).resize((S, S)), (c * S, y + BAR))
grid.save(OUT / "grid.png")
print("saved", OUT / "grid.png")
