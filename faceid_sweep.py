"""Comic reference portrait with IP-Adapter FaceID Plus v2 (identity from InsightFace face recognition).

  python faceid_sweep.py photos/me2.JPG photos/me.jpg     # one or more photos of the same person

Outputs in outputs/faceid_sweep/ (nothing else is overwritten):
  aligned_face.png              aligned face crop used for the CLIP branch
  scale0.5_seed2234.png ...     raw candidates
  faceid_grid.png               rows = FaceID scale, columns = seed
"""
import sys

import cv2
import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import CLIPVisionModelWithProjection

import config

SCALES = [0.5, 0.7, 0.9]
SEEDS = [config.BASE_SEED + 1000 + i for i in range(4)]
OUT = config.OUT_DIR / "faceid_sweep"


def face_embeddings(paths):
    """ArcFace identity embedding averaged over all photos, plus one aligned face crop."""
    app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    embs, aligned = [], None
    for p in paths:
        rgb = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        faces = app.get(bgr)
        if not faces:
            print(f"no face found in {p}, skipped")
            continue
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        embs.append(f.normed_embedding)
        if aligned is None:
            crop = face_align.norm_crop(bgr, landmark=f.kps, image_size=224)
            aligned = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        print(f"face found in {p}")
    if not embs:
        raise SystemExit("No face found in any photo.")
    e = np.mean(embs, axis=0)
    e = e / np.linalg.norm(e)
    return torch.from_numpy(e).float(), aligned


def main():
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("usage: python faceid_sweep.py photos/me2.JPG [more photos]")
    OUT.mkdir(parents=True, exist_ok=True)

    emb, aligned = face_embeddings(paths)
    aligned.save(OUT / "aligned_face.png")

    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        config.IP_REPO, subfolder="models/image_encoder", torch_dtype=torch.float16)
    pipe = StableDiffusionPipeline.from_pretrained(
        config.SD_MODEL, image_encoder=image_encoder, torch_dtype=torch.float16,
        safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_type="midpoint", use_karras_sigmas=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.load_ip_adapter("h94/IP-Adapter-FaceID", subfolder=None,
                         weight_name="ip-adapter-faceid-plusv2_sd15.bin", image_encoder_folder=None)

    # identity embeddings: [negative, positive], shape (2, 1, 1, 512)
    ref = emb.view(1, 1, 512)
    id_embeds = torch.stack([torch.zeros_like(ref), ref]).to("cuda", torch.float16)

    # CLIP embeddings of the aligned face (Plus v2 branch)
    clip_embeds = pipe.prepare_ip_adapter_image_embeds(
        [[aligned]], None, torch.device("cuda"), 1, True)[0]
    proj = pipe.unet.encoder_hid_proj.image_projection_layers[0]
    proj.clip_embeds = clip_embeds.to(torch.float16)
    proj.shortcut = True

    prompt = (f"{config.STYLE}, portrait of {config.CHARACTER}, large double-lidded eyes, straight eyebrows, "
              f"full lips, warm skin tone, front view, head and shoulders, plain background")

    S, BAR = 256, 30
    grid = Image.new("RGB", (len(SEEDS) * S, len(SCALES) * (S + BAR)), "white")
    d = ImageDraw.Draw(grid)
    fp = config.FONT_DIR / "ComicNeue-Bold.ttf"
    font = ImageFont.truetype(str(fp), 20) if fp.exists() else ImageFont.load_default(20)
    for r, scale in enumerate(SCALES):
        pipe.set_ip_adapter_scale(scale)
        y = r * (S + BAR)
        d.text((8, y + 4), f"FaceID scale {scale}", font=font, fill="black")
        for c, seed in enumerate(SEEDS):
            img = pipe(prompt=prompt, negative_prompt=config.NEGATIVE,
                       ip_adapter_image_embeds=[id_embeds],
                       num_inference_steps=config.STEPS, guidance_scale=config.GUIDANCE,
                       width=config.WIDTH, height=config.HEIGHT,
                       generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            img.save(OUT / f"scale{scale}_seed{seed}.png")
            grid.paste(img.resize((S, S)), (c * S, y + BAR))
        print("done scale", scale)
    grid.save(OUT / "faceid_grid.png")
    print("saved", OUT / "faceid_grid.png")


if __name__ == "__main__":
    main()
