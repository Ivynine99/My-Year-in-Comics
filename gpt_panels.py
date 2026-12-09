"""Extra mode "gpt_image": generate panels with OpenAI's image model, using the GPT comic portrait
(outputs/reference_gpt.png) as the character reference. Same storyboard as the SD modes.

  python gpt_panels.py --months 1      # preview: first month only
  python gpt_panels.py                 # all months (skips panels that already exist, so it can resume)

Then: python run_all.py layout  and  python run_all.py evaluate
"""
import argparse
import base64
import json
import time

from openai import OpenAI

import config
from storyboard import Storyboard

IMAGE_MODEL = "gpt-image-2"
REF = config.OUT_DIR / "reference_gpt.png"
OUT = config.OUT_DIR / "panels_gpt_image"
STYLE = ("2D comic book illustration in exactly the same style as the reference image: "
         "clean black ink outlines, flat soft colors, simple cel shading.")


def panel_prompt(scene: str, caption: str = "", dialogue: str = "") -> str:
    """Identity comes from the reference; the expression must come from the story, not from the reference smile."""
    story = f' Story moment: "{caption}"' if caption else ""
    if dialogue:
        story += f' She says: "{dialogue}"'
    return (f"The main character is the woman in the reference image. Keep her identity: face shape, eyes, nose, "
            f"hairstyle and hair color. Do NOT copy the smile or the head pose from the reference. "
            f"Give her a facial expression, gaze and body language that clearly show the emotion of this moment "
            f"(for example tired, focused, sad, surprised, laughing, thoughtful), and change her clothes to fit the scene. "
            f"Scene: {scene}{story} {STYLE} No text, no letters, no speech bubbles, no panel borders.")


def generate(client, prompt: str, path, retries: int = 2, ref_path=None) -> bool:
    ref_path = ref_path or REF
    for attempt in range(retries + 1):
        try:
            with open(ref_path, "rb") as ref:
                r = client.images.edit(model=IMAGE_MODEL, image=[ref], prompt=prompt,
                                       size="1024x1024", quality="medium")
            path.write_bytes(base64.b64decode(r.data[0].b64_json))
            return True
        except Exception as e:                      # rate limit, moderation, network
            print(f"  attempt {attempt + 1} failed: {str(e)[:200]}")
            time.sleep(5)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=None, help="only the first N months")
    args = ap.parse_args()
    if not REF.exists():
        raise SystemExit(f"Missing {REF}")

    sb = Storyboard.model_validate_json((config.OUT_DIR / "storyboard.json").read_text())
    months = sb.months[: args.months] if args.months else sb.months
    OUT.mkdir(parents=True, exist_ok=True)
    client = OpenAI()

    records, failed = [], []
    total = sum(len(m.panels) for m in months)
    k = 0
    for mi, month in enumerate(months):
        for pi, panel in enumerate(month.panels):
            k += 1
            path = OUT / f"{mi:02d}_{pi}.png"
            prompt = panel_prompt(panel.scene, panel.caption, panel.dialogue)
            if not path.exists():
                t = time.time()
                ok = generate(client, prompt, path)
                print(f"[gpt_image] {k}/{total} {month.month} {pi} {'ok' if ok else 'FAILED'} ({time.time() - t:.0f}s)")
                if not ok:
                    failed.append(f"{month.month} panel {pi}")
                    continue
            else:
                print(f"[gpt_image] {k}/{total} exists, skipped")
            # the SD prompt is kept for CLIPScore so all modes are scored against the same text
            records.append({"month": month.month, "month_idx": mi, "panel_idx": pi,
                            "prompt": f"{config.STYLE}, {config.CHARACTER}, {panel.scene}",
                            "gpt_prompt": prompt, "seed": None, "path": str(path)})

    if args.months is None:
        rec_path = config.OUT_DIR / "records.json"
        recs = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        recs["gpt_image"] = records
        rec_path.write_text(json.dumps(recs, indent=2))
        print("records.json updated with gpt_image")
    if failed:
        print("FAILED panels (rerun the same command to retry):", failed)


if __name__ == "__main__":
    main()
