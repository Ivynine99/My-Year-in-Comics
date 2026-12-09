"""Step 7: evaluation.

Per panel:
  clip_score     text-image alignment, CLIPScore = 100 * max(cos(image, prompt), 0), CLIP ViT-L/14
  clip_sim_ref   CLIP image similarity between the panel and the comic reference portrait
  face_found     whether InsightFace detected a face in the panel
  id_sim_photo   ArcFace cosine similarity between the panel's face and the user's photos (identity)
Per mode:
  id_consistency mean pairwise ArcFace similarity between all detected panel faces (same person across panels?)
"""
import csv
import itertools
import statistics
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import config
from generate import face_identity, largest_face


def _as_tensor(out):
    """transformers 5 may return an output object instead of a tensor."""
    if isinstance(out, torch.Tensor):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, key, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected CLIP output: {type(out)}")


class Evaluator:
    def __init__(self):
        self.model = CLIPModel.from_pretrained(config.CLIP_MODEL, torch_dtype=torch.float16).to("cuda").eval()
        self.proc = CLIPProcessor.from_pretrained(config.CLIP_MODEL)

    @torch.no_grad()
    def image_emb(self, img: Image.Image) -> torch.Tensor:
        x = self.proc(images=img, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
        e = _as_tensor(self.model.get_image_features(pixel_values=x))
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def text_emb(self, text: str) -> torch.Tensor:
        t = self.proc(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77)
        e = _as_tensor(self.model.get_text_features(input_ids=t["input_ids"].to("cuda"),
                                                    attention_mask=t["attention_mask"].to("cuda")))
        return e / e.norm(dim=-1, keepdim=True)

    def clip_score(self, img: Image.Image, text: str) -> float:
        cos = (self.image_emb(img) @ self.text_emb(text).T).item()
        return 100 * max(cos, 0.0)

    def similarity(self, a: Image.Image, b: Image.Image) -> float:
        return (self.image_emb(a) @ self.image_emb(b).T).item()


def _ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None)
    return round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0


def evaluate(records_by_mode: dict[str, list[dict]], reference_path: Path, out_dir: Path,
             photos=None) -> dict:
    """records_by_mode: {"text_only": [...], "plusface": [...], "faceid": [...]}"""
    ev = Evaluator()
    ref = Image.open(reference_path).convert("RGB") if reference_path and Path(reference_path).exists() else None
    photo_emb = face_identity(photos or config.PHOTOS)[0].numpy()

    rows, face_embs = [], {m: [] for m in records_by_mode}
    for mode, records in records_by_mode.items():
        for r in records:
            img = Image.open(r["path"]).convert("RGB")
            f, _ = largest_face(img)
            id_sim = None
            if f is not None:
                face_embs[mode].append(f.normed_embedding)
                id_sim = round(float(np.dot(f.normed_embedding, photo_emb)), 4)
            rows.append({
                "mode": mode, "month": r["month"], "panel": r["panel_idx"], "seed": r["seed"],
                "clip_score": round(ev.clip_score(img, r["prompt"]), 3),
                "clip_sim_ref": round(ev.similarity(img, ref), 4) if ref is not None else None,
                "face_found": f is not None,
                "id_sim_photo": id_sim,
            })
        print(f"[evaluate] {mode} done")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_panel.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for mode in records_by_mode:
        sub = [r for r in rows if r["mode"] == mode]
        embs = face_embs[mode]
        pairs = [float(np.dot(a, b)) for a, b in itertools.combinations(embs, 2)]
        summary[mode] = {
            "n_panels": len(sub),
            "clip_score": _ms([r["clip_score"] for r in sub]),
            "clip_sim_ref": _ms([r["clip_sim_ref"] for r in sub]),
            "face_detect_rate": round(sum(r["face_found"] for r in sub) / len(sub), 3),
            "id_sim_photo": _ms([r["id_sim_photo"] for r in sub]),
            "id_consistency": _ms(pairs),
        }
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "n_panels", "clip_score_mean", "clip_score_std", "clip_sim_ref_mean", "clip_sim_ref_std",
                    "face_detect_rate", "id_sim_photo_mean", "id_sim_photo_std",
                    "id_consistency_mean", "id_consistency_std"])
        for mode, s in summary.items():
            w.writerow([mode, s["n_panels"], *s["clip_score"], *s["clip_sim_ref"], s["face_detect_rate"],
                        *s["id_sim_photo"], *s["id_consistency"]])
    return summary


def comparison_grid(records_by_mode: dict[str, list[dict]], out_path: Path, n: int = 6) -> None:
    """One row per mode, same prompts and seeds in each column. For the report."""
    from PIL import ImageDraw
    modes = list(records_by_mode)
    size, bar = 256, 28
    grid = Image.new("RGB", (n * size, len(modes) * (size + bar)), "white")
    d = ImageDraw.Draw(grid)
    for row, mode in enumerate(modes):
        y = row * (size + bar)
        d.text((6, y + 8), mode, fill="black")
        for col, r in enumerate(records_by_mode[mode][:n]):
            img = Image.open(r["path"]).convert("RGB").resize((size, size))
            grid.paste(img, (col * size, y + bar))
    grid.save(out_path)
