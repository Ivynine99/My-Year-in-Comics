"""Batch pipeline.

  python run_all.py storyboard   # only call the LLM and save outputs/storyboard.json (check it before generating)
  python run_all.py all          # storyboard -> panels in 3 modes -> comic books -> evaluation
  python run_all.py evaluate     # re-run evaluation on every mode in records.json
  python run_all.py layout       # rebuild comic pages only (after editing captions), no regeneration
  python run_all.py ablation     # FaceID scale ablation (0.5 / 0.7 / 0.9) on the same storyboard

Modes (same prompts and seeds):
  text_only   no identity conditioning
  plusface    IP-Adapter Plus Face + comic reference portrait (outputs/reference.png)
  faceid      IP-Adapter FaceID Plus v2 + real photos (config.PHOTOS)   <- main method
"""
import gc
import json
import sys

import torch

import config
from storyboard import load_or_make

OUT = config.OUT_DIR
REF = OUT / "reference.png"


def free(pipe):
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def get_storyboard():
    events = json.loads((config.ROOT / "events.json").read_text())
    sb = load_or_make(events, OUT / "storyboard.json")
    print(f"[storyboard] {len(sb.months)} months, saved in {OUT / 'storyboard.json'}")
    return sb


def stage_storyboard():
    sb = get_storyboard()
    for m in sb.months:
        print(f"\n== {m.month}: {m.title}")
        for i, p in enumerate(m.panels):
            print(f"  [{i}] scene:    {p.scene}\n      caption:  {p.caption}\n      dialogue: {p.dialogue}")


def stage_all():
    from PIL import Image
    from evaluate import comparison_grid, evaluate
    from generate import enable_faceid, enable_ip_adapter, generate_panels, load_pipeline
    from layout import build_book

    sb = get_storyboard()
    recs = {}

    pipe = load_pipeline()
    recs["text_only"] = generate_panels(pipe, sb, OUT / "panels_text_only")
    if REF.exists():
        enable_ip_adapter(pipe)
        recs["plusface"] = generate_panels(pipe, sb, OUT / "panels_plusface",
                                           ip_image=Image.open(REF).convert("RGB"))
    else:
        print("[skip] plusface: no outputs/reference.png")
    free(pipe)

    pipe = load_pipeline()                       # fresh pipeline for FaceID
    id_embeds = enable_faceid(pipe, config.PHOTOS)
    recs["faceid"] = generate_panels(pipe, sb, OUT / "panels_faceid", id_embeds=id_embeds)
    free(pipe)
    (OUT / "records.json").write_text(json.dumps(recs, indent=2))

    for mode, r in recs.items():
        pdf = build_book(sb, r, OUT / f"book_{mode}", reference_path=REF if REF.exists() else None)
        print("[layout]", pdf)

    summary = evaluate(recs, REF, OUT / "results")
    comparison_grid(recs, OUT / "results" / "comparison_grid.png")
    print(json.dumps(summary, indent=2))


def stage_layout():
    """Rebuild the comic books from existing panels, e.g. after editing captions in storyboard.json."""
    from layout import build_book
    sb = get_storyboard()
    recs = json.loads((OUT / "records.json").read_text())
    gpt_ref = OUT / "reference_gpt.png"
    for mode, r in recs.items():
        cover = gpt_ref if gpt_ref.exists() else (REF if REF.exists() else None)
        print("[layout]", build_book(sb, r, OUT / f"book_{mode}", reference_path=cover))


def stage_evaluate():
    """Evaluate every mode in records.json (e.g. after adding gpt_image)."""
    from evaluate import comparison_grid, evaluate
    recs = json.loads((OUT / "records.json").read_text())
    summary = evaluate(recs, REF, OUT / "results")
    comparison_grid(recs, OUT / "results" / "comparison_grid.png")
    print(json.dumps(summary, indent=2))


def stage_ablation():
    from evaluate import evaluate
    from generate import enable_faceid, generate_panels, load_pipeline

    sb = get_storyboard()
    recs = {}
    pipe = load_pipeline()
    id_embeds = enable_faceid(pipe, config.PHOTOS)
    for s in (0.5, 0.7, 0.9):
        pipe.set_ip_adapter_scale(s)
        recs[f"faceid_{s}"] = generate_panels(pipe, sb, OUT / "ablation" / f"faceid_{s}", id_embeds=id_embeds)
    free(pipe)
    (OUT / "ablation" / "records.json").write_text(json.dumps(recs, indent=2))
    summary = evaluate(recs, REF, OUT / "ablation" / "results")
    print(json.dumps(summary, indent=2))


def stage_reference(photo_path: str | None = None):
    from PIL import Image
    from generate import enable_ip_adapter, load_pipeline, make_reference
    pipe = load_pipeline()
    photo = None
    if photo_path:
        enable_ip_adapter(pipe)
        photo = Image.open(photo_path).convert("RGB")
    make_reference(pipe, OUT / "reference_candidates", photo=photo)
    print("Candidates saved in", OUT / "reference_candidates")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "reference":
        stage_reference(sys.argv[2] if len(sys.argv) > 2 else None)
    elif stage == "storyboard":
        stage_storyboard()
    elif stage == "layout":
        stage_layout()
    elif stage == "evaluate":
        stage_evaluate()
    elif stage == "ablation":
        stage_ablation()
    elif stage == "all":
        stage_all()
    else:
        sys.exit(f"unknown stage: {stage}")
