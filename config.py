"""Shared settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"
FONT_DIR = ROOT / "fonts"

# ---- Models ----
# DreamShaper 8: community fine-tune of SD 1.5 (same architecture, IP-Adapter compatible)
SD_MODEL = "Lykon/dreamshaper-8"
IP_REPO = "h94/IP-Adapter"
IP_WEIGHT = "ip-adapter-plus-face_sd15.bin"
CLIP_MODEL = "openai/clip-vit-large-patch14"

# Check the exact model id in your OpenAI account. Override with: export LLM_MODEL=...
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-6.1-terra")

# ---- Character and style (fixed across every panel) ----
CHARACTER = "a woman in her late twenties with wavy black side-parted hair"
STYLE = "2d comic book illustration, clean ink lines, flat colors, cel shading, high quality"   # style A
# Order matters: CLIP reads only the first 77 tokens, so the most important negatives go first.
NEGATIVE = (
    "photo, photorealistic, realistic, 3d render, hand on face, hand on cheek, "
    "child, teenager, cleavage, nsfw, heavy makeup, "
    "worst quality, low quality, blurry, watermark, text, letters, deformed, bad anatomy, bad hands, extra fingers"
)

# ---- Generation ----
WIDTH = HEIGHT = 512
STEPS = 30
GUIDANCE = 7.5
IP_SCALE = 0.6          # Plus Face scale (baseline comparison)
FACEID_SCALE = 0.6      # FaceID Plus v2 scale (main method)
# Real photos for FaceID. The FIRST photo also gives the aligned face crop for the CLIP branch,
# so put a photo without hands near the face first.
PHOTOS = ["photos/me.jpg"]   # me2.jpg dropped: its hand-on-cheek pose leaked into panels
# Face image for the CLIP branch of FaceID Plus v2. Using the comic reference portrait instead of a real
# photo keeps the identity from ArcFace (real photo) but pulls the look toward comic style.
FACEID_CLIP_IMAGE = "outputs/reference.png"
BASE_SEED = 1234
PANELS_PER_MONTH = 3
