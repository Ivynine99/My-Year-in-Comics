"""Reference portrait sweep: crop the face from a real photo, then try several IP-Adapter scales.

  python reference_sweep.py photos/me.jpg

Outputs in outputs/reference_sweep/ (nothing else is overwritten):
  photo_face_crop.png       the face crop actually fed to IP-Adapter
  scale0.3_seed2234.png ... raw candidates
  sweep_grid.png            rows = IP-Adapter scale, columns = seed
"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import config
from generate import _gen, enable_ip_adapter, load_pipeline

SCALES = [0.3, 0.45, 0.6]
SEEDS = [config.BASE_SEED + 1000 + i for i in range(4)]
OUT = config.OUT_DIR / "reference_sweep"


def square_face_crop(img: Image.Image) -> tuple[Image.Image, bool]:
    """Square crop around the largest face, wide enough to include hair. Falls back to a center crop."""
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        return img.crop((left, top, left + side, top + side)).resize((512, 512)), False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2, y + h / 2.2           # shift up a little to keep the hair
    side = min(int(2.0 * max(w, h)), img.width, img.height)
    left = int(min(max(cx - side / 2, 0), img.width - side))
    top = int(min(max(cy - side / 2, 0), img.height - side))
    return img.crop((left, top, left + side, top + side)).resize((512, 512)), True


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python reference_sweep.py photos/me.jpg")
    OUT.mkdir(parents=True, exist_ok=True)
    photo = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")   # fix phone rotation
    face, found = square_face_crop(photo)
    face.save(OUT / "photo_face_crop.png")
    print("face detected" if found else "NO face detected, used a center crop")

    prompt = (f"portrait of {config.CHARACTER}, front view, looking at the viewer, "
              f"face centered, head and shoulders, plain background, {config.STYLE}")
    pipe = load_pipeline()
    enable_ip_adapter(pipe)

    S, BAR = 256, 30
    grid = Image.new("RGB", (len(SEEDS) * S, len(SCALES) * (S + BAR)), "white")
    d = ImageDraw.Draw(grid)
    fp = config.FONT_DIR / "ComicNeue-Bold.ttf"
    font = ImageFont.truetype(str(fp), 20) if fp.exists() else ImageFont.load_default(20)
    for r, scale in enumerate(SCALES):
        pipe.set_ip_adapter_scale(scale)
        y = r * (S + BAR)
        d.text((8, y + 4), f"IP-Adapter scale {scale}   (columns: seed {SEEDS[0]}..{SEEDS[-1]})",
               font=font, fill="black")
        for c, seed in enumerate(SEEDS):
            img = _gen(pipe, prompt, seed, face)
            img.save(OUT / f"scale{scale}_seed{seed}.png")
            grid.paste(img.resize((S, S)), (c * S, y + BAR))
        print("done scale", scale)
    grid.save(OUT / "sweep_grid.png")
    print("saved", OUT / "sweep_grid.png")


if __name__ == "__main__":
    main()
