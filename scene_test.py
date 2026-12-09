"""Scene test: 3 scenes x 2 seeds with IP-Adapter Plus Face and the fixed reference portrait.

Outputs (nothing else is overwritten):
  outputs/scene_test/<scene>_seed<seed>.png   raw images
  outputs/scene_test/scene_test_grid.png      3 rows x 2 columns, labeled
  outputs/scene_test/params.json              full prompts and generation parameters
"""
import hashlib
import json
import time

from PIL import Image, ImageDraw, ImageFont

import config
from generate import _gen, enable_ip_adapter, load_pipeline

SEEDS = [42, 7]
SCENES = [
    ("01_January_Seafood_Dinner", "January - Seafood Dinner with a Friend",
     "the woman in a cozy red winter sweater with her friend who has a short brown bob haircut and glasses, "
     "both smiling, eating a seafood dinner at home, crab, shrimp and fish on the table, warm light"),
    ("02_July_Goodbye_Cats", "July - Saying Goodbye to My Cats",
     "the woman in a light summer t-shirt, sad and teary, hugging two cats goodbye, "
     "a black and white tuxedo cat and an orange tabby cat, moving boxes, soft evening light"),
    ("03_October_BBQ_Park", "October - Chinese-Style BBQ in a Park",
     "the woman in a denim jacket grilling meat skewers around a charcoal grill in a park with friends, "
     "a man with curly hair, a woman with a ponytail, autumn trees, cheerful"),
]

OUT = config.OUT_DIR / "scene_test"
REF = config.OUT_DIR / "reference.png"


def build_prompt(pipe, scene: str) -> dict:
    """Full prompt and its CLIP token count. Reports truncation instead of hiding it."""
    prompt = f"{config.STYLE}, {config.CHARACTER}, {scene}"
    n = len(pipe.tokenizer(prompt).input_ids)
    kept = pipe.tokenizer.decode(pipe.tokenizer(prompt, truncation=True, max_length=77).input_ids,
                                 skip_special_tokens=True)
    return {"prompt": prompt, "tokens": n, "truncated": n > 77, "text_seen_by_model": kept}


def label_font(size=22):
    p = config.FONT_DIR / "ComicNeue-Bold.ttf"
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default(size)


def main():
    if not REF.exists():
        raise SystemExit(f"Missing {REF}. Pick a reference portrait first.")
    OUT.mkdir(parents=True, exist_ok=True)
    ref = Image.open(REF).convert("RGB")

    pipe = load_pipeline()
    enable_ip_adapter(pipe, config.IP_SCALE)

    records = []
    for key, title, scene in SCENES:
        info = build_prompt(pipe, scene)
        if info["truncated"]:
            print(f"WARNING {key}: {info['tokens']} tokens > 77, the end of the scene is cut off")
        for seed in SEEDS:
            img = _gen(pipe, info["prompt"], seed, ip_image=ref)
            path = OUT / f"{key}_seed{seed}.png"
            img.save(path)
            records.append({"scene_key": key, "title": title, "seed": seed, "file": path.name,
                            "scene": scene, **info})
            print(f"done {key} seed {seed} ({info['tokens']} tokens)")

    # 3 rows x 2 columns grid with labels
    S, BAR = 512, 44
    grid = Image.new("RGB", (2 * S, len(SCENES) * (S + BAR)), "white")
    d = ImageDraw.Draw(grid)
    f = label_font()
    for r, (key, title, _) in enumerate(SCENES):
        y = r * (S + BAR)
        for c, seed in enumerate(SEEDS):
            grid.paste(Image.open(OUT / f"{key}_seed{seed}.png"), (c * S, y + BAR))
            d.text((c * S + 10, y + 10), f"{title}  |  seed {seed}", font=f, fill="black")
    grid.save(OUT / "scene_test_grid.png")

    params = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_model": config.SD_MODEL,
        "scheduler": {"type": type(pipe.scheduler).__name__,
                      "algorithm_type": pipe.scheduler.config.algorithm_type,
                      "solver_type": pipe.scheduler.config.solver_type,
                      "use_karras_sigmas": pipe.scheduler.config.use_karras_sigmas},
        "width": config.WIDTH, "height": config.HEIGHT,
        "num_inference_steps": config.STEPS, "guidance_scale": config.GUIDANCE,
        "dtype": "float16",
        "ip_adapter": {"repo": config.IP_REPO, "weight": config.IP_WEIGHT, "scale": config.IP_SCALE},
        "reference_image": str(REF),
        "reference_md5": hashlib.md5(REF.read_bytes()).hexdigest(),
        "style_prompt": config.STYLE,
        "character_prompt": config.CHARACTER,
        "negative_prompt": config.NEGATIVE,
        "seeds": SEEDS,
        "images": records,
    }
    (OUT / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False))
    print("saved", OUT / "scene_test_grid.png")
    print("saved", OUT / "params.json")


if __name__ == "__main__":
    main()
