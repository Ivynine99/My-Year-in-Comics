"""Steps 2-3: DreamShaper 8 (SD 1.5) panels under three identity settings:
  text_only   no identity conditioning
  plusface    IP-Adapter Plus Face, conditioned on the comic reference portrait
  faceid      IP-Adapter FaceID Plus v2, conditioned on the user's real photos (InsightFace ArcFace)
"""
from pathlib import Path

import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from PIL import Image, ImageOps
from transformers import CLIPVisionModelWithProjection

import config


def load_pipeline() -> StableDiffusionPipeline:
    """Plain pipeline. Identity adapters are added with enable_ip_adapter() or enable_faceid()."""
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        config.IP_REPO, subfolder="models/image_encoder", torch_dtype=torch.float16
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        config.SD_MODEL,
        image_encoder=image_encoder,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_type="midpoint", use_karras_sigmas=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def enable_ip_adapter(pipe: StableDiffusionPipeline, scale: float = config.IP_SCALE) -> None:
    pipe.load_ip_adapter(config.IP_REPO, subfolder="models", weight_name=config.IP_WEIGHT)
    pipe.set_ip_adapter_scale(scale)


# ---------------- FaceID ----------------
_FACE_APP = None


def face_app():
    """InsightFace detector + ArcFace recognizer (buffalo_l). Loaded once."""
    global _FACE_APP
    if _FACE_APP is None:
        from insightface.app import FaceAnalysis
        _FACE_APP = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        _FACE_APP.prepare(ctx_id=0, det_size=(640, 640))
    return _FACE_APP


def largest_face(img: Image.Image):
    """Largest detected face in a PIL image, or None."""
    import cv2
    bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    faces = face_app().get(bgr)
    if not faces:
        return None, bgr
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])), bgr


def face_identity(photos) -> tuple[torch.Tensor, Image.Image]:
    """Mean ArcFace embedding over all photos, plus the aligned face crop of the FIRST photo
    (used by the CLIP branch of FaceID Plus v2, so put the cleanest photo first)."""
    import cv2
    from insightface.utils import face_align
    embs, aligned = [], None
    for p in photos:
        img = p if isinstance(p, Image.Image) else ImageOps.exif_transpose(Image.open(p))
        f, bgr = largest_face(img)
        if f is None:
            print(f"[faceid] no face found in {p if not isinstance(p, Image.Image) else 'uploaded photo'}")
            continue
        embs.append(f.normed_embedding)
        if aligned is None:
            crop = face_align.norm_crop(bgr, landmark=f.kps, image_size=224)
            aligned = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not embs:
        raise ValueError("No face found in the photos.")
    e = np.mean(embs, axis=0)
    e = e / np.linalg.norm(e)
    return torch.from_numpy(e).float(), aligned


def enable_faceid(pipe: StableDiffusionPipeline, photos, scale: float = config.FACEID_SCALE,
                  clip_image=None) -> torch.Tensor:
    """Load FaceID Plus v2 (and its LoRA, needs peft) and return the identity embeddings for generation."""
    pipe.load_ip_adapter("h94/IP-Adapter-FaceID", subfolder=None,
                         weight_name="ip-adapter-faceid-plusv2_sd15.bin", image_encoder_folder=None)
    pipe.set_ip_adapter_scale(scale)
    return set_faceid_photos(pipe, photos, clip_image)


def set_faceid_photos(pipe: StableDiffusionPipeline, photos, clip_image=None) -> torch.Tensor:
    """Switch the identity to new photos without reloading the adapter.
    Identity (ArcFace) always comes from the photos. The CLIP branch uses clip_image's aligned face
    if given and a face is found in it (default: config.FACEID_CLIP_IMAGE), otherwise the first photo."""
    emb, aligned = face_identity(photos)
    clip_image = clip_image if clip_image is not None else getattr(config, "FACEID_CLIP_IMAGE", None)
    if clip_image:
        path = config.ROOT / clip_image if isinstance(clip_image, str) else clip_image
        if isinstance(path, Image.Image) or Path(path).exists():
            try:
                _, comic_aligned = face_identity([path])
                aligned = comic_aligned
                print("[faceid] CLIP branch uses", clip_image if isinstance(clip_image, str) else "given image")
            except ValueError:
                print("[faceid] no face found in clip image, using the photo")
    ref = emb.view(1, 1, 512)
    id_embeds = torch.stack([torch.zeros_like(ref), ref]).to("cuda", torch.float16)
    clip_embeds = pipe.prepare_ip_adapter_image_embeds([[aligned]], None, torch.device("cuda"), 1, True)[0]
    proj = pipe.unet.encoder_hid_proj.image_projection_layers[0]
    proj.clip_embeds = clip_embeds.to(torch.float16)
    proj.shortcut = True
    return id_embeds


# ---------------- generation ----------------
def fit_prompt(pipe: StableDiffusionPipeline, scene: str) -> str:
    """Build the full prompt and cut scene words until it fits the 77-token CLIP limit."""
    words = scene.split()
    while True:
        prompt = f"{config.STYLE}, {config.CHARACTER}, {' '.join(words)}"
        n = len(pipe.tokenizer(prompt).input_ids)
        if n <= 77 or not words:
            if len(words) < len(scene.split()):
                print(f"[prompt] scene cut to fit 77 tokens: ...{' '.join(scene.split()[len(words):])}")
            return prompt
        words = words[:-1]


def _gen(pipe, prompt: str, seed: int, ip_image: Image.Image | None = None,
         id_embeds: torch.Tensor | None = None) -> Image.Image:
    kwargs = dict(
        prompt=prompt,
        negative_prompt=config.NEGATIVE,
        num_inference_steps=config.STEPS,
        guidance_scale=config.GUIDANCE,
        width=config.WIDTH,
        height=config.HEIGHT,
        generator=torch.Generator("cuda").manual_seed(seed),
    )
    if id_embeds is not None:
        kwargs["ip_adapter_image_embeds"] = [id_embeds]
    elif ip_image is not None:
        kwargs["ip_adapter_image"] = ip_image
    return pipe(**kwargs).images[0]


def make_reference(pipe, out_dir: Path, n: int = 4, photo: Image.Image | None = None) -> list[Path]:
    """Generate candidate comic portraits (Plus Face route). Pick one and copy it to outputs/reference.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = (
        f"{config.STYLE}, portrait of {config.CHARACTER}, front view, looking at the viewer, "
        f"face centered, head and shoulders, plain background"
    )
    paths = []
    for i in range(n):
        img = _gen(pipe, prompt, config.BASE_SEED + 1000 + i, photo)
        p = out_dir / f"reference_candidate_{i}.png"
        img.save(p)
        paths.append(p)
    return paths


def generate_panels(pipe, storyboard, out_dir: Path, ip_image: Image.Image | None = None,
                    id_embeds: torch.Tensor | None = None, progress=None) -> list[dict]:
    """Generate every panel. Same seed per panel in every mode so the comparison is fair."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    total = sum(len(m.panels) for m in storyboard.months)
    k = 0
    for mi, month in enumerate(storyboard.months):
        for pi, panel in enumerate(month.panels):
            prompt = fit_prompt(pipe, panel.scene)
            seed = config.BASE_SEED + mi * 10 + pi
            img = _gen(pipe, prompt, seed, ip_image, id_embeds)
            path = out_dir / f"{mi:02d}_{pi}.png"
            img.save(path)
            records.append({"month": month.month, "month_idx": mi, "panel_idx": pi,
                            "prompt": prompt, "seed": seed, "path": str(path)})
            k += 1
            print(f"[generate] {out_dir.name}: {k}/{total}")
            if progress is not None:
                progress(k / total, desc=f"Panel {k}/{total}")
    return records


if __name__ == "__main__":
    # Quick smoke test: one image without identity conditioning.
    pipe = load_pipeline()
    config.OUT_DIR.mkdir(exist_ok=True)
    img = _gen(pipe, fit_prompt(pipe, "the woman reading a book in a cozy cafe"), 42)
    img.save(config.OUT_DIR / "test.png")
    print("saved", config.OUT_DIR / "test.png")
