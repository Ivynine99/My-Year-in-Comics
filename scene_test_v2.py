"""Scene test v2: revised prompts (fewer described side characters, one cat per panel),
compared under two identity methods with the same prompts and seeds.

  python scene_test_v2.py plusface      # IP-Adapter Plus Face, comic reference portrait
  python scene_test_v2.py faceid        # IP-Adapter FaceID Plus v2, real photos

Outputs in outputs/scene_test_v2_<mode>/ (nothing else is overwritten).
"""
import json
import sys
import time

import torch
from PIL import Image, ImageDraw, ImageFont

import config
from generate import _gen, enable_ip_adapter, load_pipeline

SEEDS = [42, 7]
PHOTOS = ["photos/me.jpg", "photos/me2.jpg"]
FACEID_SCALE = 0.7

# Lessons from v1: SD 1.5 leaks attributes between people (glasses, ponytail moved to the heroine),
# and the identity adapter turns animals into human faces. So: describe side characters minimally,
# keep them in the background, and show one cat per panel.
SCENES = [
    ("01_January_Seafood_Dinner", "January - Seafood Dinner with a Friend",
     "the woman in a red winter sweater smiling at a dinner table with crab, shrimp and fish, "
     "a friend seen from behind across the table, cozy home, warm light"),
    ("02_July_Goodbye_Cats", "July - Saying Goodbye to My Cats",
     "the woman in a summer t-shirt sitting on the floor, sad, hugging an orange tabby cat, "
     "a black and white cat sitting nearby, moving boxes, evening light"),
    ("03_October_BBQ_Park", "October - Chinese-Style BBQ in a Park",
     "the woman in a denim jacket grilling meat skewers on a charcoal grill in a park, "
     "friends chatting in the background, autumn trees, cheerful"),
]


def load_faceid_pipe():
    from faceid_sweep import face_embeddings
    emb, aligned = face_embeddings(PHOTOS)
    pipe = load_pipeline()
    pipe.load_ip_adapter("h94/IP-Adapter-FaceID", subfolder=None,
                         weight_name="ip-adapter-faceid-plusv2_sd15.bin", image_encoder_folder=None)
    pipe.set_ip_adapter_scale(FACEID_SCALE)
    ref = emb.view(1, 1, 512)
    id_embeds = torch.stack([torch.zeros_like(ref), ref]).to("cuda", torch.float16)
    clip_embeds = pipe.prepare_ip_adapter_image_embeds([[aligned]], None, torch.device("cuda"), 1, True)[0]
    proj = pipe.unet.encoder_hid_proj.image_projection_layers[0]
    proj.clip_embeds = clip_embeds.to(torch.float16)
    proj.shortcut = True
    return pipe, id_embeds


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "plusface"
    out = config.OUT_DIR / f"scene_test_v2_{mode}"
    out.mkdir(parents=True, exist_ok=True)

    if mode == "faceid":
        pipe, id_embeds = load_faceid_pipe()
        scale = FACEID_SCALE

        def gen(prompt, seed):
            return pipe(prompt=prompt, negative_prompt=config.NEGATIVE,
                        ip_adapter_image_embeds=[id_embeds],
                        num_inference_steps=config.STEPS, guidance_scale=config.GUIDANCE,
                        width=config.WIDTH, height=config.HEIGHT,
                        generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    else:
        ref = Image.open(config.OUT_DIR / "reference.png").convert("RGB")
        pipe = load_pipeline()
        enable_ip_adapter(pipe, config.IP_SCALE)
        scale = config.IP_SCALE

        def gen(prompt, seed):
            return _gen(pipe, prompt, seed, ip_image=ref)

    records = []
    for key, title, scene in SCENES:
        prompt = f"{config.STYLE}, {config.CHARACTER}, {scene}"
        n = len(pipe.tokenizer(prompt).input_ids)
        if n > 77:
            print(f"WARNING {key}: {n} tokens > 77")
        for seed in SEEDS:
            img = gen(prompt, seed)
            img.save(out / f"{key}_seed{seed}.png")
            records.append({"scene_key": key, "seed": seed, "prompt": prompt, "tokens": n})
            print(f"done {key} seed {seed} ({n} tokens)")

    S, BAR = 512, 44
    grid = Image.new("RGB", (2 * S, len(SCENES) * (S + BAR)), "white")
    d = ImageDraw.Draw(grid)
    fp = config.FONT_DIR / "ComicNeue-Bold.ttf"
    font = ImageFont.truetype(str(fp), 22) if fp.exists() else ImageFont.load_default(22)
    for r, (key, title, _) in enumerate(SCENES):
        y = r * (S + BAR)
        for c, seed in enumerate(SEEDS):
            grid.paste(Image.open(out / f"{key}_seed{seed}.png"), (c * S, y + BAR))
            d.text((c * S + 10, y + 10), f"{title} | seed {seed} | {mode}", font=font, fill="black")
    grid.save(out / "grid.png")

    (out / "params.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "adapter_scale": scale,
        "base_model": config.SD_MODEL, "steps": config.STEPS, "guidance": config.GUIDANCE,
        "size": [config.WIDTH, config.HEIGHT], "negative_prompt": config.NEGATIVE,
        "photos": PHOTOS if mode == "faceid" else None,
        "reference": None if mode == "faceid" else str(config.OUT_DIR / "reference.png"),
        "images": records}, indent=2))
    print("saved", out / "grid.png")


if __name__ == "__main__":
    main()
